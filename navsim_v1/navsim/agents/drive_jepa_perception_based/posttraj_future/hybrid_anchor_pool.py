"""Hybrid anchor pool for mixed local + global inference (§2.6).

Implements:
  - load_anchor_bank
  - greedy_fps_indices
  - HybridPoolOutput (NamedTuple)
  - HybridAnchorPool (nn.Module)
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .manifold_geometry import pairwise_trajectory_distance, wrap_angle


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def load_anchor_bank(path: str, num_poses: int = 8) -> np.ndarray:
    """Load anchor bank from *path*, sub-sample to *num_poses* poses.

    Sub-sampling: ``[:, 4::5]`` (1-indexed offset-5 stride from col 4).
    Returns ``[8192, num_poses, 3]`` float32 array.
    """
    raw = np.load(path)                          # [8192, 40, 3] typically
    anchors = raw[:, 4::5].astype(np.float32)   # [A, num_poses, 3]
    if anchors.ndim != 3 or anchors.shape[1] != num_poses or anchors.shape[2] != 3:
        raise ValueError(
            f"load_anchor_bank: expected shape [A,{num_poses},3] after slicing, "
            f"got {anchors.shape} (raw {raw.shape})"
        )
    return anchors


def _numpy_wrap_angle(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def _numpy_traj_dist(a: np.ndarray, b: np.ndarray, yaw_weight: float = 0.5) -> np.ndarray:
    """Pairwise distance in numpy float64 for FPS initialisation.

    a: [N, T, 3]  b: [M, T, 3]  -> [N, M]
    """
    # a[N,1,T,3], b[1,M,T,3]
    a = a[:, None, :, :]
    b = b[None, :, :, :]
    xy_diff = a[..., :2] - b[..., :2]           # [N,M,T,2]
    xy_dist = np.linalg.norm(xy_diff, axis=-1).mean(axis=-1)   # [N,M]
    dyaw = _numpy_wrap_angle(a[..., 2] - b[..., 2])             # [N,M,T]
    yaw_dist = np.abs(dyaw).mean(axis=-1)                       # [N,M]
    return xy_dist + yaw_weight * yaw_dist


def greedy_fps_indices(
    anchors: np.ndarray,
    count: int,
    yaw_weight: float = 0.5,
) -> np.ndarray:
    """Greedy Farthest-Point-Sampling in numpy float64.

    Starting point: anchor closest to the mean trajectory
    (xy mean + circular-mean yaw).

    Returns ``[count] int64`` indices.
    """
    if count <= 0:
        return np.empty(0, dtype=np.int64)

    anchors64 = anchors.astype(np.float64)       # [A, T, 3]
    A = len(anchors64)

    # --- compute mean trajectory ---
    mean_xy = anchors64[:, :, :2].mean(axis=0)   # [T,2]
    # circular mean for yaw: average sin/cos
    yaws = anchors64[:, :, 2]                    # [A,T]
    mean_yaw = np.arctan2(np.sin(yaws).mean(axis=0), np.cos(yaws).mean(axis=0))  # [T]
    mean_traj = np.concatenate(
        [mean_xy, mean_yaw[:, None]], axis=-1
    )[None, :, :]                                 # [1,T,3]

    # distance from each anchor to mean traj -> [A,1] -> [A]
    dist_to_mean = _numpy_traj_dist(anchors64, mean_traj, yaw_weight).squeeze(-1)  # [A]
    start = int(np.argmin(dist_to_mean))

    if count == 1:
        return np.array([start], dtype=np.int64)

    selected = [start]
    # min_dist[i] = min distance from anchor i to any selected anchor
    min_dist = _numpy_traj_dist(anchors64, anchors64[start:start+1], yaw_weight).squeeze(-1)  # [A]

    for _ in range(count - 1):
        # mask already-selected to -inf so argmax never re-picks them
        masked = min_dist.copy()
        for idx in selected:
            masked[idx] = -np.inf
        new_idx = int(np.argmax(masked))
        selected.append(new_idx)
        # update min-dist
        d_new = _numpy_traj_dist(anchors64, anchors64[new_idx:new_idx+1], yaw_weight).squeeze(-1)
        min_dist = np.minimum(min_dist, d_new)

    return np.array(selected, dtype=np.int64)


# ---------------------------------------------------------------------------
# Output NamedTuple
# ---------------------------------------------------------------------------

class HybridPoolOutput(NamedTuple):
    anchors: Tensor            # [B,N,T,3] fp32
    bank_indices: Tensor       # [B,N] int64
    nearest_proposal_idx: Tensor  # [B,N] int64 in [0,P)
    nearest_distance: Tensor   # [B,N] fp32
    is_global: Tensor          # [B,N] bool


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------

class HybridAnchorPool(nn.Module):
    """Select N anchors per batch element: N-G local (distance-sorted) + G global (FPS order).

    No learnable parameters.  All buffers persistent=False (not saved in ckpt).
    """

    def __init__(
        self,
        anchors: np.ndarray,
        num_anchors: int,
        num_global: int,
        yaw_weight: float = 0.5,
    ) -> None:
        super().__init__()

        A = len(anchors)
        G = num_global
        N = num_anchors

        if not (0 <= G <= N):
            raise ValueError(f"HybridAnchorPool: require 0 <= G <= N, got G={G}, N={N}")
        if not (N - G <= A - G):
            raise ValueError(
                f"HybridAnchorPool: require N-G <= A-G (i.e. N <= A), "
                f"got N={N}, G={G}, A={A}"
            )

        self.num_anchors = N
        self.num_global = G
        self.num_local = N - G
        self.yaw_weight = yaw_weight
        self._chunk_size = 2048

        # Compute FPS global indices in numpy float64 (once, deterministic)
        global_indices_np = greedy_fps_indices(anchors, G, yaw_weight)  # [G] int64

        # Build global_mask: True for anchors that are global
        global_mask_np = np.zeros(A, dtype=bool)
        if G > 0:
            global_mask_np[global_indices_np] = True

        # Register buffers as persistent=False
        anchor_bank_t = torch.from_numpy(anchors.astype(np.float32))   # [A,T,3]
        global_indices_t = torch.from_numpy(global_indices_np)          # [G] int64
        global_mask_t = torch.from_numpy(global_mask_np)                # [A] bool

        self.register_buffer("anchor_bank", anchor_bank_t, persistent=False)
        self.register_buffer("global_indices", global_indices_t, persistent=False)
        self.register_buffer("global_mask", global_mask_t, persistent=False)

    @torch.no_grad()
    def forward(self, online_proposals: Tensor) -> HybridPoolOutput:
        """Select hybrid anchors for a batch of proposals.

        Args:
            online_proposals: [B, P, T, 3] fp32

        Returns:
            HybridPoolOutput with all tensors on the same device.
        """
        # Run fully in FP32 (no autocast leakage)
        device = online_proposals.device
        device_type = device.type

        with torch.autocast(device_type=device_type, enabled=False):
            proposals = online_proposals.float()   # ensure fp32
            B, P, T, _ = proposals.shape
            N = self.num_anchors
            G = self.num_global
            NL = self.num_local   # N - G
            A = self.anchor_bank.shape[0]

            # Move buffers to same device as proposals
            anchor_bank = self.anchor_bank.to(device)      # [A,T,3]
            global_indices = self.global_indices.to(device)  # [G]
            global_mask = self.global_mask.to(device)        # [A]

            # --- compute distances [B, A] by chunking over anchors ---
            # We want d_min[b,a] = min_{p} dist(proposals[b,p], anchor[a])
            # and nearest[b,a] = argmin_p

            # Expand anchor_bank to [1,A,T,3] for broadcasting
            # We will process in chunks over A

            d_min_list = []
            nearest_list = []

            # proposals: [B,P,T,3]
            # For chunk of anchors [C,T,3] -> [1,C,T,3] -> after pairwise [B,P,C]
            # min over P -> [B,C], argmin over P -> [B,C]

            chunk = self._chunk_size
            for start in range(0, A, chunk):
                end = min(start + chunk, A)
                anc_chunk = anchor_bank[start:end]              # [C,T,3]
                # pairwise_trajectory_distance: a [B,P,T,3], b [C,T,3] -> [B,P,C]
                dist_chunk = pairwise_trajectory_distance(
                    proposals, anc_chunk, self.yaw_weight
                )  # [B,P,C]
                # min over proposal dim P -> [B,C]
                chunk_d_min, chunk_nearest = dist_chunk.min(dim=1)
                d_min_list.append(chunk_d_min)
                nearest_list.append(chunk_nearest)

            d_min = torch.cat(d_min_list, dim=1)      # [B,A] fp32
            nearest = torch.cat(nearest_list, dim=1)  # [B,A] int64

            # --- select local anchors ---
            # For local: exclude global anchors by setting d_min to +inf
            if G > 0:
                # global_mask: [A] bool -> [1,A] -> [B,A]
                d_local = d_min.clone()
                d_local[:, global_mask] = float('inf')
            else:
                d_local = d_min

            # argsort stable=True, take first NL
            # sort ascending -> [B,A] order
            local_order = torch.argsort(d_local, dim=1, stable=True)  # [B,A]
            local_indices = local_order[:, :NL]                         # [B,NL]

            # --- assemble global anchor block: same G indices for every batch element
            # global_indices: [G] -> expand to [B,G]
            if G > 0:
                global_block = global_indices.unsqueeze(0).expand(B, G)  # [B,G]
            else:
                global_block = global_indices.unsqueeze(0).expand(B, 0)

            # --- concat: [B, NL+G] = [B, N]
            # output order: [local (dist ascending), global (FPS order)]
            bank_indices = torch.cat([local_indices, global_block], dim=1)  # [B,N]

            # --- gather the actual trajectories ---
            # anchor_bank: [A,T,3], bank_indices: [B,N]
            # output anchors: [B,N,T,3]
            idx_exp = bank_indices.unsqueeze(-1).unsqueeze(-1).expand(B, N, T, 3)
            selected_anchors = anchor_bank.unsqueeze(0).expand(B, A, T, 3).gather(1, idx_exp)
            # [B,N,T,3]

            # --- nearest proposal for each selected anchor ---
            # d_min: [B,A], nearest: [B,A]
            # gather at bank_indices -> [B,N]
            sel_nearest = nearest.gather(1, bank_indices)        # [B,N] int64
            sel_d_min = d_min.gather(1, bank_indices)            # [B,N] fp32

            # --- is_global flag ---
            # For the last G slots (positions [NL:N]) -> True
            is_global_flag = torch.zeros(B, N, dtype=torch.bool, device=device)
            if G > 0:
                is_global_flag[:, NL:] = True

        return HybridPoolOutput(
            anchors=selected_anchors,
            bank_indices=bank_indices,
            nearest_proposal_idx=sel_nearest,
            nearest_distance=sel_d_min,
            is_global=is_global_flag,
        )
