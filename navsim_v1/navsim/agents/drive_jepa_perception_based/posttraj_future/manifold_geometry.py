"""FP32 trajectory geometry shared by the manifold-delta world model.

Every function here is the single torch implementation of its quantity:
the hybrid anchor pool, K-Medoids, the tangent encoder and refinement all use
the same trajectory distance as the NumPy Stage-2 sampler
(``score_module.posttraj_stage2_sampler.trajectory_distance_matrix``).

All computations run with autocast disabled and in float32, regardless of
the ambient (bf16) autocast state; outputs are float32.
"""

from typing import NamedTuple

import torch

TANGENT_DIM = 8
# Channel order: dx_loc, dy_loc, sin(dpsi), cos(dpsi)-1, vx, vy, omega, dist.
# ``normalize=True`` maps each channel x -> asinh(x / scale), which is linear
# near zero, logarithmic for distant anchors and keeps zero exactly at zero.
TANGENT_FEATURE_SCALES = (1.0, 1.0, 0.1, 0.01, 0.5, 0.5, 0.05, 1.0)

# Large finite distance used to sanitize non-finite inputs in K-Medoids.
_SANITIZED_DISTANCE = 1.0e6


def fp32_region(reference: torch.Tensor):
    """Context manager that disables autocast on ``reference``'s device."""
    return torch.autocast(device_type=reference.device.type, enabled=False)


def gather_rows(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Batched row gather: ``x [B,R,...]``, ``index [B,N]`` -> ``[B,N,...]``."""
    if index.ndim != 2 or x.ndim < 2 or index.shape[0] != x.shape[0]:
        raise ValueError(
            "gather_rows expects x [B,R,...] and index [B,N], got "
            f"{tuple(x.shape)} and {tuple(index.shape)}"
        )
    batch_index = torch.arange(x.shape[0], device=x.device)[:, None]
    return x[batch_index, index.to(device=x.device, dtype=torch.long)]


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles to ``(-pi, pi]`` with ``atan2(sin, cos)`` (sampler-identical)."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def pairwise_trajectory_distance(
    a: torch.Tensor,
    b: torch.Tensor,
    yaw_weight: float = 0.5,
) -> torch.Tensor:
    """Mean XY L2 plus weighted mean wrapped-yaw distance.

    ``a [B,N,T,3]`` and ``b [B,M,T,3]`` (or ``[M,T,3]``, broadcast over B)
    -> ``[B,N,M]`` float32.  Matches the NumPy sampler definition
    ``mean_t ||xy|| + yaw_weight * mean_t |wrap(dyaw)|``.
    """
    if a.ndim != 4 or a.shape[-1] != 3:
        raise ValueError(f"a must be [B,N,T,3], got {tuple(a.shape)}")
    if b.ndim == 3:
        b = b[None]
    if b.ndim != 4 or b.shape[-1] != 3 or b.shape[-2] != a.shape[-2]:
        raise ValueError(
            f"b must be [B,M,T,3] or [M,T,3] matching a, got {tuple(b.shape)}"
        )
    with fp32_region(a):
        a32 = a.float()
        b32 = b.to(device=a.device).float()
        xy = b32[:, None, :, :, :2] - a32[:, :, None, :, :2]
        xy_distance = torch.linalg.vector_norm(xy, dim=-1).mean(dim=-1)
        yaw = wrap_angle(b32[:, None, :, :, 2] - a32[:, :, None, :, 2])
        return xy_distance + float(yaw_weight) * yaw.abs().mean(dim=-1)


def encode_relative_delta(
    traj: torch.Tensor,
    ref_traj: torch.Tensor,
    normalize: bool = True,
) -> torch.Tensor:
    """Encode ``traj`` in the per-pose heading frame of ``ref_traj``.

    ``[...,T,3] x [...,T,3]`` (broadcastable) -> ``[...,T,8]`` float32 with
    channels ``[dx_loc, dy_loc, sin(dpsi), cos(dpsi)-1, vx, vy, omega, dist]``.
    ``dp_t = p_t - p_ref,t`` (ego frame) is rotated by ``-psi_ref,t``;
    ``v_t = R(-psi_ref,t) (dp_t - dp_{t-1})`` and
    ``omega_t = wrap(dpsi_t - dpsi_{t-1})`` with ``dp_0 = 0``, ``dpsi_0 = 0``
    (all trajectories start at the ego origin).  Every channel is exactly
    zero when ``traj == ref_traj``; ``dist`` uses a safe norm whose gradient
    is finite (zero) at zero displacement.  Differentiable w.r.t. both inputs.
    """
    if traj.shape[-1] != 3 or ref_traj.shape[-1] != 3:
        raise ValueError("trajectories must end with (x, y, yaw)")
    with fp32_region(traj):
        traj32, ref32 = torch.broadcast_tensors(
            traj.float(), ref_traj.to(device=traj.device).float()
        )
        if traj32.ndim < 2:
            raise ValueError("trajectories must be [...,T,3]")
        dp = traj32[..., :2] - ref32[..., :2]
        psi_ref = ref32[..., 2]
        cos_ref = torch.cos(psi_ref)
        sin_ref = torch.sin(psi_ref)
        dx_loc = cos_ref * dp[..., 0] + sin_ref * dp[..., 1]
        dy_loc = -sin_ref * dp[..., 0] + cos_ref * dp[..., 1]

        dpsi = wrap_angle(traj32[..., 2] - psi_ref)
        sin_dpsi = torch.sin(dpsi)
        cos_dpsi = torch.cos(dpsi) - 1.0

        dp_prev = torch.cat(
            [torch.zeros_like(dp[..., :1, :]), dp[..., :-1, :]], dim=-2
        )
        dv = dp - dp_prev
        vx = cos_ref * dv[..., 0] + sin_ref * dv[..., 1]
        vy = -sin_ref * dv[..., 0] + cos_ref * dv[..., 1]
        dpsi_prev = torch.cat(
            [torch.zeros_like(dpsi[..., :1]), dpsi[..., :-1]], dim=-1
        )
        omega = wrap_angle(dpsi - dpsi_prev)

        squared = dp[..., 0] * dp[..., 0] + dp[..., 1] * dp[..., 1]
        dist = torch.where(
            squared > 0,
            squared.clamp_min(1e-12).sqrt(),
            torch.zeros_like(squared),
        )
        features = torch.stack(
            [dx_loc, dy_loc, sin_dpsi, cos_dpsi, vx, vy, omega, dist], dim=-1
        )
        if normalize:
            scales = features.new_tensor(TANGENT_FEATURE_SCALES)
            features = torch.asinh(features / scales)
        return features


class KMedoidsResult(NamedTuple):
    medoid_idx: torch.Tensor  # [B,K] int64, distinct within each row
    cluster_id: torch.Tensor  # [B,P] int64 in [0,K)
    is_medoid: torch.Tensor  # [B,P] bool
    medoid_of: torch.Tensor  # [B,P] int64 proposal index of each medoid


def _assign_clusters(
    distance: torch.Tensor, medoid_idx: torch.Tensor
) -> torch.Tensor:
    """Nearest-medoid assignment with forced medoid self-assignment."""
    batch_size, count, _ = distance.shape
    num_medoids = medoid_idx.shape[1]
    to_medoid = distance.gather(
        2, medoid_idx[:, None, :].expand(batch_size, count, num_medoids)
    )
    cluster_id = to_medoid.argmin(dim=-1)
    slots = torch.arange(num_medoids, device=distance.device).expand(
        batch_size, num_medoids
    )
    return cluster_id.scatter(1, medoid_idx, slots)


@torch.no_grad()
def kmedoids_trajectories(
    trajectories: torch.Tensor,
    num_medoids: int,
    num_iters: int = 3,
    yaw_weight: float = 0.5,
) -> KMedoidsResult:
    """Deterministic batched K-Medoids over ``[B,P,T,3]`` trajectories.

    Init: the most central trajectory (min row sum), then farthest-point
    sampling with already-selected indices masked, so medoids stay distinct
    even for duplicated proposals.  Each of ``num_iters`` Voronoi iterations
    assigns points (forcing medoid self-assignment, hence no empty cluster)
    and moves each medoid to the member minimizing the in-cluster distance
    sum.  Ties resolve to the lowest index.
    """
    if trajectories.ndim != 4 or trajectories.shape[-1] != 3:
        raise ValueError(
            f"trajectories must be [B,P,T,3], got {tuple(trajectories.shape)}"
        )
    batch_size, count = trajectories.shape[:2]
    num_medoids = int(num_medoids)
    if not 1 <= num_medoids <= count:
        raise ValueError(
            f"num_medoids must be within [1,{count}], got {num_medoids}"
        )
    if int(num_iters) < 0:
        raise ValueError("num_iters must be non-negative")
    device = trajectories.device
    with fp32_region(trajectories):
        traj32 = trajectories.detach().float()
        distance = pairwise_trajectory_distance(traj32, traj32, yaw_weight)
        distance = torch.nan_to_num(
            distance,
            nan=_SANITIZED_DISTANCE,
            posinf=_SANITIZED_DISTANCE,
            neginf=_SANITIZED_DISTANCE,
        )
        batch_index = torch.arange(batch_size, device=device)

        center = distance.sum(dim=-1).argmin(dim=-1)
        medoid_columns = [center]
        selected = torch.zeros(
            batch_size, count, dtype=torch.bool, device=device
        )
        selected[batch_index, center] = True
        min_distance = distance[batch_index, center]
        for _ in range(1, num_medoids):
            score = min_distance.masked_fill(selected, float("-inf"))
            chosen = score.argmax(dim=-1)
            medoid_columns.append(chosen)
            selected[batch_index, chosen] = True
            min_distance = torch.minimum(
                min_distance, distance[batch_index, chosen]
            )
        medoid_idx = torch.stack(medoid_columns, dim=1)

        for _ in range(int(num_iters)):
            cluster_id = _assign_clusters(distance, medoid_idx)
            membership = torch.nn.functional.one_hot(
                cluster_id, num_medoids
            ).to(distance.dtype)
            # cost[b,i,k] = sum_j D[b,i,j] * [cluster_j == k]
            cost = torch.bmm(distance, membership)
            cost = cost.masked_fill(membership == 0, float("inf"))
            medoid_idx = cost.argmin(dim=1)

        cluster_id = _assign_clusters(distance, medoid_idx)
        is_medoid = torch.zeros(
            batch_size, count, dtype=torch.bool, device=device
        )
        is_medoid.scatter_(1, medoid_idx, True)
        medoid_of = medoid_idx.gather(1, cluster_id)
    return KMedoidsResult(
        medoid_idx=medoid_idx,
        cluster_id=cluster_id,
        is_medoid=is_medoid,
        medoid_of=medoid_of,
    )
