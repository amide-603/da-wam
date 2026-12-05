"""Trajectory-first future latent prediction and candidate scoring modules."""

from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bevformer.transformer_decoder import MLP
from .manifold_geometry import (
    TANGENT_DIM,
    KMedoidsResult,
    encode_relative_delta,
    gather_rows,
    kmedoids_trajectories,
)


# Parameter-name prefixes (relative to ``DriveJEPAModel``) of every module
# introduced by the manifold-delta world model.  Single source of truth for
# Stage-2 unfreezing, the LR group and the checkpoint-loading whitelist.
MANIFOLD_PARAM_PREFIXES = (
    "_future_predictor.delta_",
    "_future_predictor.tangent_",
    "_future_predictor.lowrank_",
    "scorer.tangent_",
)


class ManifoldRollout(NamedTuple):
    kmedoids: KMedoidsResult
    z_base: torch.Tensor  # [B,K,T,D] P_base on the K medoids
    z_prop: torch.Tensor  # [B,P,T,D] z_base[cluster] + delta_prop
    delta_prop: torch.Tensor  # [B,P,T,D], exactly zero on medoid rows
    tangent_prop: torch.Tensor  # [B,P,T,8] fp32, relative to own medoid
    full_base: Optional[torch.Tensor]  # [B,K,D,H,W] in full-candidate mode


class AnchorRollout(NamedTuple):
    z_ext: torch.Tensor  # [B,A,T,D] sg(z_prop)[k(j)] + delta_ext
    delta_ext: torch.Tensor  # [B,A,T,D] increment w.r.t. nearest proposal
    tangent_ext: torch.Tensor  # [B,A,T,8] relative to nearest proposal
    cluster_id: torch.Tensor  # [B,A] cluster of the nearest proposal
    dz_base: torch.Tensor  # [B,A,T,D] z_ext - sg(z_base)[cluster]
    tangent_base: torch.Tensor  # [B,A,T,8] relative to the cluster medoid


class TangentScoreState(NamedTuple):
    base_logits: torch.Tensor  # [B,K,6]
    keys: torch.Tensor  # [B,P,D] online-proposal candidate features
    key_cluster: torch.Tensor  # [B,P]
    zero_logits: torch.Tensor  # [B,K,6] pure-residual baseline H(c_0|k)


class ManifoldState(NamedTuple):
    proposals: torch.Tensor  # [B,P,T,3] proposal inputs of the future path
    pose_tokens: torch.Tensor  # [B,P,T,D] native refiner pose tokens
    scene_map: torch.Tensor  # [B,D,H,W]
    rollout: ManifoldRollout
    tangent: Optional[TangentScoreState]


class AnchorScoreOutput(NamedTuple):
    logits: torch.Tensor  # [B,A,6]
    delta_ext: torch.Tensor  # [B,A,T,D]
    delta_norm: torch.Tensor  # [B,A] fp32 detached, mean_t ||delta_ext||
    cf_pred: Optional[torch.Tensor] = None  # [B,A,6] fp32 in (-1,1)
    cf_pred_reverse: Optional[torch.Tensor] = None  # [B,A,6]


class CandidateSpatialDecoderLayer(nn.Module):
    """Efficient spatial-to-trajectory decoder without 512x512 attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self, spatial_tokens: torch.Tensor, candidate_tokens: torch.Tensor
    ) -> torch.Tensor:
        query = self.query_norm(spatial_tokens)
        memory = self.memory_norm(candidate_tokens)
        update, _ = self.cross_attention(
            query, memory, memory, need_weights=False
        )
        spatial_tokens = spatial_tokens + update
        return spatial_tokens + self.ffn(self.ffn_norm(spatial_tokens))


class TangentDeltaBlock(nn.Module):
    """Pre-norm temporal SA + shared-KV scene cross-attention + FFN.

    Candidates are folded into the query sequence of the scene attention
    (``[B,N*T,D]`` against ``[B,S,D]``), so the 512 scene tokens are never
    replicated per candidate.  Keys and values share one projection.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.sa_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ca_norm = nn.LayerNorm(dim)
        self.ca_q = nn.Linear(dim, dim)
        self.ca_kv = nn.Linear(dim, dim)
        self.ca_out = nn.Linear(dim, dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self, hidden: torch.Tensor, scene_tokens: torch.Tensor
    ) -> torch.Tensor:
        batch_size, count, time_count, dim = hidden.shape
        heads = self.num_heads
        head_dim = dim // heads
        x = hidden.reshape(batch_size * count, time_count, dim)
        query = self.sa_norm(x)
        update, _ = self.self_attn(query, query, query, need_weights=False)
        x = (x + update).reshape(batch_size, count * time_count, dim)

        query = (
            self.ca_q(self.ca_norm(x))
            .reshape(batch_size, count * time_count, heads, head_dim)
            .transpose(1, 2)
        )
        memory = (
            self.ca_kv(scene_tokens)
            .reshape(batch_size, scene_tokens.shape[1], heads, head_dim)
            .transpose(1, 2)
        )
        attended = F.scaled_dot_product_attention(
            query,
            memory,
            memory,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(
            batch_size, count * time_count, dim
        )
        x = x + self.ca_out(attended)
        x = x + self.ffn(self.ffn_norm(x))
        return x.reshape(batch_size, count, time_count, dim)


class IntraClusterSALayer(nn.Module):
    """Candidate queries attend to same-cluster online-proposal keys."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        allowed: torch.Tensor,
    ) -> torch.Tensor:
        """``queries [B,N,D]``, ``keys [B,P,D]``, ``allowed [B,N,P]`` (True=visible)."""
        if queries.shape[1] == 0:
            return queries
        valid = allowed.any(dim=-1)
        safe_allowed = allowed.clone()
        safe_allowed[..., 0] = safe_allowed[..., 0] | ~valid
        # nn.MultiheadAttention boolean masks use True = NOT allowed.
        blocked = (~safe_allowed).repeat_interleave(self.num_heads, dim=0)
        memory = self.kv_norm(keys)
        update, _ = self.attn(
            self.q_norm(queries),
            memory,
            memory,
            attn_mask=blocked,
            need_weights=False,
        )
        update = update * valid[..., None].to(update.dtype)
        x = queries + update
        return x + self.ffn(self.ffn_norm(x))


class PostTrajectoryFutureHead(nn.Module):
    """Predict proposal-specific future tokens after trajectories exist.

    Current-scene encoding is shared.  The 32 proposal paths are folded into
    the batch dimension for a single batched Transformer call; no V-JEPA
    backbone is run independently per proposal.
    """

    def __init__(
        self,
        dim: int = 256,
        num_poses: int = 8,
        spatial_hw: Tuple[int, int] = (16, 32),
        num_heads: int = 8,
        ffn_dim: int = 1024,
        candidate_layers: int = 2,
        full_decoder_layers: int = 2,
        decode_all_candidates: bool = False,
        dropout: float = 0.0,
        manifold_enabled: bool = False,
        num_medoids: int = 8,
        delta_layers: int = 1,
        lowrank_dim: int = 8,
        kmedoids_iters: int = 3,
        yaw_weight: float = 0.5,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("future dim must be divisible by num_heads")
        if candidate_layers <= 0 or full_decoder_layers <= 0:
            raise ValueError("future decoder depths must be positive")
        if manifold_enabled:
            if int(num_medoids) < 1:
                raise ValueError("num_medoids must be positive")
            if int(delta_layers) < 0:
                raise ValueError("delta_layers must be non-negative")
            if int(lowrank_dim) < 1:
                raise ValueError("lowrank_dim must be positive")
            if int(kmedoids_iters) < 0:
                raise ValueError("kmedoids_iters must be non-negative")

        self.dim = int(dim)
        self.num_poses = int(num_poses)
        self.spatial_hw = tuple(int(v) for v in spatial_hw)
        self.num_scene_tokens = self.spatial_hw[0] * self.spatial_hw[1]
        self.decode_all_candidates = bool(decode_all_candidates)

        self.scene_norm = nn.LayerNorm(dim)
        self.scene_pos = nn.Parameter(
            torch.zeros(1, self.num_scene_tokens, dim)
        )
        self.native_query_norm = nn.LayerNorm(dim)
        self.trajectory_embed = MLP(3, ffn_dim, dim)
        self.query_fuse = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.temporal_pos = nn.Parameter(
            torch.zeros(1, 1, self.num_poses, dim)
        )

        candidate_layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.candidate_decoder = nn.TransformerDecoder(
            candidate_layer, num_layers=candidate_layers
        )
        self.candidate_norm = nn.LayerNorm(dim)

        self.full_queries = nn.Parameter(
            torch.zeros(1, self.num_scene_tokens, dim)
        )
        full_layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.full_decoder = nn.TransformerDecoder(
            full_layer, num_layers=full_decoder_layers
        )
        self.full_norm = nn.LayerNorm(dim)

        # The legacy full decoder is intentionally retained for compact-mode
        # checkpoint compatibility.  Full-candidate mode needs an efficient
        # decoder: full spatial self-attention would scale as P*(HW)^2 and is
        # prohibitively expensive for 32 generated and 128 anchor paths.
        if self.decode_all_candidates:
            self.all_candidate_decoder = nn.ModuleList(
                CandidateSpatialDecoderLayer(
                    dim=dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(full_decoder_layers)
            )
            self.all_candidate_norm = nn.LayerNorm(dim)

        nn.init.trunc_normal_(self.scene_pos, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        nn.init.trunc_normal_(self.full_queries, std=0.02)

        # Manifold-delta modules.  They are created after every legacy module
        # so that the legacy initialization order (and RNG stream) is
        # unchanged, and nothing at all is registered when disabled.
        self.manifold_enabled = bool(manifold_enabled)
        self.num_medoids = int(num_medoids)
        self.delta_layers = int(delta_layers)
        self.lowrank_dim = int(lowrank_dim)
        self.kmedoids_iters = int(kmedoids_iters)
        self.yaw_weight = float(yaw_weight)
        self.has_tangent_delta = self.manifold_enabled and self.delta_layers > 0
        self.has_lowrank = self.has_tangent_delta and self.decode_all_candidates
        if self.has_tangent_delta:
            self.delta_tangent_embed = nn.Sequential(
                nn.Linear(TANGENT_DIM, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
            self.delta_ref_norm = nn.LayerNorm(dim)
            self.delta_dq_proj = nn.Linear(dim, dim, bias=False)
            self.delta_temporal_pos = nn.Parameter(
                torch.zeros(1, 1, self.num_poses, dim)
            )
            self.delta_blocks = nn.ModuleList(
                TangentDeltaBlock(
                    dim=dim,
                    num_heads=num_heads,
                    ffn_dim=2 * dim,
                    dropout=dropout,
                )
                for _ in range(self.delta_layers)
            )
            self.delta_out_norm = nn.LayerNorm(dim)
            self.delta_zero_proj = nn.Linear(dim, dim)
            # Training-only counterfactual probe; registered with the
            # architecture (not the loss weight) for a stable state_dict.
            self.delta_cf_head = MLP(dim, dim, 6)
            nn.init.trunc_normal_(self.delta_temporal_pos, std=0.02)
            nn.init.zeros_(self.delta_zero_proj.weight)
            nn.init.zeros_(self.delta_zero_proj.bias)
        if self.has_lowrank:
            # eps=1.0: dz starts at exactly 0, where a standard LayerNorm has
            # gain 1/sqrt(1e-5) ~ 316; a unit-scale eps keeps it ~1 there.
            self.lowrank_in_norm = nn.LayerNorm(dim, eps=1.0)
            self.lowrank_u_proj = nn.Linear(dim, dim * self.lowrank_dim)
            # U and V keep the default init.  dF is still exactly 0 at
            # start because dz == 0 (zero-initialised delta_zero_proj) and dF
            # is a pure residual.  Zeroing V would deadlock training: with
            # V == 0, dF/d(dz) == 0, so a scorer that only reads F (full
            # mode) never trains delta_zero_proj, and dz == 0 gives V no
            # gradient either.
            self.lowrank_v_proj = nn.Linear(
                dim, self.lowrank_dim * self.num_scene_tokens
            )
            self.lowrank_gate = nn.Linear(dim, 1)
            nn.init.zeros_(self.lowrank_gate.weight)
            nn.init.zeros_(self.lowrank_gate.bias)

    def _horizon_query_encoding(
        self, horizon_offset: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        """Fixed relative-time query encoding; ``None`` for the legacy offset 1."""
        if horizon_offset < 1:
            raise ValueError("horizon_offset must be positive")
        if horizon_offset == 1:
            return None
        # Fixed relative time encoding: offset=1 is EXACTLY the legacy path.
        # Shared compact tokens describe the rollout; this query chooses
        # which adjacent two-frame future window to decode. No new weights.
        freq = torch.exp(torch.arange(0, self.dim, 2, device=device,
                                     dtype=torch.float32) * (-9.210340372 / self.dim))
        phase = (horizon_offset - 1) * 0.5 * freq
        encoding = torch.zeros(self.dim, device=device)
        encoding[0::2] = phase.sin()
        encoding[1::2] = phase[:encoding[1::2].numel()].cos() - 1
        return encoding

    def _scene_tokens(self, scene_map: torch.Tensor) -> torch.Tensor:
        if scene_map.ndim != 4:
            raise ValueError("scene_map must be [B,D,H,W]")
        if scene_map.shape[1] != self.dim:
            raise ValueError(
                f"expected scene dim {self.dim}, got {scene_map.shape[1]}"
            )
        if tuple(scene_map.shape[-2:]) != self.spatial_hw:
            raise ValueError(
                f"expected scene size {self.spatial_hw}, got "
                f"{tuple(scene_map.shape[-2:])}"
            )
        tokens = scene_map.flatten(2).transpose(1, 2)
        return self.scene_norm(tokens + self.scene_pos)

    def predict_candidate_tokens(
        self,
        scene_map: torch.Tensor,
        trajectories: torch.Tensor,
        native_pose_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Return candidate future tokens shaped ``[B,P,T,D]``."""
        if trajectories.ndim != 4 or trajectories.shape[-1] != 3:
            raise ValueError("trajectories must be [B,P,T,3]")
        batch_size, proposal_count, time_count = trajectories.shape[:3]
        if time_count != self.num_poses:
            raise ValueError(
                f"expected {self.num_poses} poses, got {time_count}"
            )
        if native_pose_tokens.ndim == 3:
            native_pose_tokens = native_pose_tokens.reshape(
                batch_size, proposal_count, time_count, self.dim
            )
        expected = (batch_size, proposal_count, time_count, self.dim)
        if tuple(native_pose_tokens.shape) != expected:
            raise ValueError(
                f"native pose tokens must be {expected}, got "
                f"{tuple(native_pose_tokens.shape)}"
            )

        trajectory_tokens = self.trajectory_embed(
            trajectories.to(dtype=native_pose_tokens.dtype)
        )
        queries = self.query_fuse(
            torch.cat(
                [self.native_query_norm(native_pose_tokens), trajectory_tokens],
                dim=-1,
            )
        )
        queries = queries + self.temporal_pos
        queries = queries.reshape(
            batch_size * proposal_count, time_count, self.dim
        )

        scene_tokens = self._scene_tokens(scene_map)
        memory = (
            scene_tokens[:, None]
            .expand(-1, proposal_count, -1, -1)
            .reshape(
                batch_size * proposal_count,
                self.num_scene_tokens,
                self.dim,
            )
        )
        future_tokens = self.candidate_decoder(queries, memory)
        future_tokens = self.candidate_norm(future_tokens)
        return future_tokens.reshape(
            batch_size, proposal_count, time_count, self.dim
        )

    @staticmethod
    def match_proposals(
        trajectories: torch.Tensor,
        target_trajectory: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if trajectories.ndim != 4 or target_trajectory.ndim != 3:
            raise ValueError("trajectory tensors must be [B,P,T,3]/[B,T,3]")
        distances = torch.linalg.vector_norm(
            trajectories - target_trajectory[:, None], ord=1, dim=-1
        ).mean(dim=-1)
        matched_distance, matched_index = distances.min(dim=1)
        return matched_index.detach(), matched_distance

    @staticmethod
    def _gather_candidates(
        candidate_tokens: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = candidate_tokens.shape[0]
        batch_index = torch.arange(batch_size, device=candidate_tokens.device)
        return candidate_tokens[batch_index, indices]

    def decode_full_latent(
        self,
        scene_map: torch.Tensor,
        selected_candidate_tokens: torch.Tensor,
        horizon_offset: int = 1,
    ) -> torch.Tensor:
        if selected_candidate_tokens.ndim != 3:
            raise ValueError("selected candidate tokens must be [B,T,D]")
        scene_tokens = self._scene_tokens(scene_map)
        queries = scene_tokens + self.full_queries
        encoding = self._horizon_query_encoding(horizon_offset, queries.device)
        if encoding is not None:
            queries = queries + encoding.to(queries.dtype)
        decoded = self.full_decoder(queries, selected_candidate_tokens)
        decoded = self.full_norm(decoded)
        height, width = self.spatial_hw
        return decoded.transpose(1, 2).reshape(
            scene_map.shape[0], self.dim, height, width
        )

    def decode_all_latents(
        self,
        scene_map: torch.Tensor,
        candidate_tokens: torch.Tensor,
        horizon_offset: int = 1,
    ) -> torch.Tensor:
        """Decode complete future maps for all candidates.

        Returns ``[B,P,D,H,W]``.  The candidate dimension is folded into the
        batch dimension, so all proposals are evaluated in one batched pass.
        ``horizon_offset=1`` is exactly the legacy computation; larger
        offsets add the same fixed query encoding as ``decode_full_latent``.
        """
        if not self.decode_all_candidates:
            raise RuntimeError("full-candidate latent decoder is disabled")
        if candidate_tokens.ndim != 4:
            raise ValueError("candidate tokens must be [B,P,T,D]")
        batch_size, proposal_count, _, dim = candidate_tokens.shape
        if dim != self.dim or scene_map.shape[0] != batch_size:
            raise ValueError("candidate/scene dimensions do not match")

        scene_tokens = self._scene_tokens(scene_map)
        spatial_tokens = scene_tokens + self.full_queries
        encoding = self._horizon_query_encoding(
            horizon_offset, spatial_tokens.device
        )
        if encoding is not None:
            spatial_tokens = spatial_tokens + encoding.to(spatial_tokens.dtype)
        spatial_tokens = (
            spatial_tokens[:, None]
            .expand(-1, proposal_count, -1, -1)
            .reshape(batch_size * proposal_count, self.num_scene_tokens, dim)
        )
        memory = candidate_tokens.reshape(
            batch_size * proposal_count, candidate_tokens.shape[2], dim
        )
        for layer in self.all_candidate_decoder:
            spatial_tokens = layer(spatial_tokens, memory)
        spatial_tokens = self.all_candidate_norm(spatial_tokens)
        height, width = self.spatial_hw
        return (
            spatial_tokens.reshape(
                batch_size, proposal_count, self.num_scene_tokens, dim
            )
            .permute(0, 1, 3, 2)
            .reshape(batch_size, proposal_count, dim, height, width)
        )

    def decode_matched_latent(
        self,
        scene_map: torch.Tensor,
        candidate_tokens: torch.Tensor,
        trajectories: torch.Tensor,
        target_trajectory: torch.Tensor,
        horizon_offset: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        matched_index, matched_distance = self.match_proposals(
            trajectories, target_trajectory
        )
        selected_tokens = self._gather_candidates(
            candidate_tokens, matched_index
        )
        predicted_latent = self.decode_full_latent(
            scene_map, selected_tokens, horizon_offset=horizon_offset
        )
        return predicted_latent, matched_index, matched_distance

    # ------------------------------------------------------------------
    # Manifold-delta world model (M1/M2).  Every tangent operator obeys the
    # pure-residual rule X(input) - X(base point), so it is exactly zero at
    # the zero tangent vector.
    # ------------------------------------------------------------------
    def _require_manifold(self) -> None:
        if not self.manifold_enabled:
            raise RuntimeError("manifold-delta world model is disabled")

    def scene_tokens(self, scene_map: torch.Tensor) -> torch.Tensor:
        """Public alias of the normalized scene tokens ``[B,S,D]``."""
        return self._scene_tokens(scene_map)

    def _delta_phi(
        self,
        tangent: torch.Tensor,
        ref_z: torch.Tensor,
        dq: Optional[torch.Tensor],
        scene_tokens: torch.Tensor,
    ) -> torch.Tensor:
        hidden = (
            self.delta_ref_norm(ref_z)
            + self.delta_tangent_embed(tangent.to(dtype=ref_z.dtype))
            + self.delta_temporal_pos
        )
        if dq is not None:
            hidden = hidden + self.delta_dq_proj(dq)
        for block in self.delta_blocks:
            hidden = block(hidden, scene_tokens)
        return self.delta_zero_proj(self.delta_out_norm(hidden))

    def tangent_delta(
        self,
        traj: torch.Tensor,
        ref_traj: torch.Tensor,
        ref_z: torch.Tensor,
        ref_index: torch.Tensor,
        scene_tokens: torch.Tensor,
        dq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure-residual tangent increment ``P_delta``.

        ``traj [B,N,T,3]`` is encoded relative to ``ref_traj[ref_index]``
        (``ref_traj [B,R,T,3]``, ``ref_z [B,R,T,D]``, ``ref_index [B,N]``).
        Returns ``(delta [B,N,T,D], tangent [B,N,T,8] fp32)`` with
        ``delta = Phi(T, z_ref, dq) - Phi(0, z_ref, 0)[ref_index]``; the
        baseline is evaluated once per reference.  ``delta`` is identically
        zero when ``delta_layers == 0`` (E1-NoDelta).
        """
        self._require_manifold()
        if traj.ndim != 4 or traj.shape[-1] != 3:
            raise ValueError("traj must be [B,N,T,3]")
        if ref_traj.ndim != 4 or ref_z.ndim != 4:
            raise ValueError("ref_traj/ref_z must be [B,R,T,3]/[B,R,T,D]")
        if tuple(ref_index.shape) != tuple(traj.shape[:2]):
            raise ValueError("ref_index must be [B,N]")
        ref_rows = gather_rows(ref_traj, ref_index)
        tangent = encode_relative_delta(traj, ref_rows, normalize=True)
        z_rows = gather_rows(ref_z, ref_index)
        if not self.has_tangent_delta or traj.shape[1] == 0:
            return torch.zeros_like(z_rows), tangent
        phi = self._delta_phi(tangent, z_rows, dq, scene_tokens)
        zero_tangent = tangent.new_zeros(
            ref_z.shape[0], ref_z.shape[1], ref_z.shape[2], TANGENT_DIM
        )
        phi_base = self._delta_phi(zero_tangent, ref_z, None, scene_tokens)
        return phi - gather_rows(phi_base, ref_index), tangent

    def manifold_rollout(
        self,
        scene_map: torch.Tensor,
        trajectories: torch.Tensor,
        native_pose_tokens: torch.Tensor,
        scene_tokens: Optional[torch.Tensor] = None,
    ) -> ManifoldRollout:
        """Dual-state rollout of the online proposals.

        Only the K medoids run the original candidate decoder (``z_base``);
        every other proposal is ``z_base[cluster] + P_delta(T_med(p), ...)``.
        """
        self._require_manifold()
        if trajectories.ndim != 4 or trajectories.shape[-1] != 3:
            raise ValueError("trajectories must be [B,P,T,3]")
        batch_size, proposal_count, time_count = trajectories.shape[:3]
        if native_pose_tokens.ndim == 3:
            native_pose_tokens = native_pose_tokens.reshape(
                batch_size, proposal_count, time_count, self.dim
            )
        kmedoids = kmedoids_trajectories(
            trajectories,
            self.num_medoids,
            self.kmedoids_iters,
            self.yaw_weight,
        )
        medoid_traj = gather_rows(trajectories, kmedoids.medoid_idx)
        medoid_pose = gather_rows(native_pose_tokens, kmedoids.medoid_idx)
        z_base = self.predict_candidate_tokens(
            scene_map, medoid_traj, medoid_pose
        )
        if scene_tokens is None:
            scene_tokens = self._scene_tokens(scene_map)
        normalized_pose = self.native_query_norm(native_pose_tokens)
        dq = normalized_pose - gather_rows(normalized_pose, kmedoids.medoid_of)
        delta, tangent = self.tangent_delta(
            trajectories,
            medoid_traj,
            z_base,
            kmedoids.cluster_id,
            scene_tokens,
            dq,
        )
        medoid_rows = kmedoids.is_medoid[..., None, None]
        delta = delta.masked_fill(medoid_rows, 0.0)
        tangent = tangent.masked_fill(medoid_rows, 0.0)
        z_prop = gather_rows(z_base, kmedoids.cluster_id) + delta
        full_base = None
        if self.decode_all_candidates:
            full_base = self.decode_all_latents(scene_map, z_base)
        return ManifoldRollout(
            kmedoids=kmedoids,
            z_base=z_base,
            z_prop=z_prop,
            delta_prop=delta,
            tangent_prop=tangent,
            full_base=full_base,
        )

    def manifold_anchor_rollout(
        self,
        scene_map: torch.Tensor,
        anchors: torch.Tensor,
        nearest_proposal_idx: torch.Tensor,
        proposals: torch.Tensor,
        rollout: ManifoldRollout,
    ) -> AnchorRollout:
        """Gradient-boundary rollout of external anchors / refined copies.

        Every proposal-derived input (scene, proposals, z_prop, z_base) is
        detached here; ``anchors`` is NOT detached so refinement can
        differentiate through it.
        """
        self._require_manifold()
        if anchors.ndim != 4 or anchors.shape[-1] != 3:
            raise ValueError("anchors must be [B,A,T,3]")
        nearest = nearest_proposal_idx.to(device=anchors.device, dtype=torch.long)
        if tuple(nearest.shape) != tuple(anchors.shape[:2]):
            raise ValueError("nearest_proposal_idx must be [B,A]")
        scene_detached = scene_map.detach()
        proposals_detached = proposals.detach()
        z_prop = rollout.z_prop.detach()
        z_base = rollout.z_base.detach()
        kmedoids = rollout.kmedoids
        scene_tokens = self._scene_tokens(scene_detached).detach()
        delta_ext, tangent_ext = self.tangent_delta(
            anchors, proposals_detached, z_prop, nearest, scene_tokens, None
        )
        z_ext = gather_rows(z_prop, nearest) + delta_ext
        cluster_id = kmedoids.cluster_id.gather(1, nearest)
        medoid_traj = gather_rows(proposals_detached, kmedoids.medoid_idx)
        tangent_base = encode_relative_delta(
            anchors, gather_rows(medoid_traj, cluster_id), normalize=True
        )
        dz_base = z_ext - gather_rows(z_base, cluster_id)
        return AnchorRollout(
            z_ext=z_ext,
            delta_ext=delta_ext,
            tangent_ext=tangent_ext,
            cluster_id=cluster_id,
            dz_base=dz_base,
            tangent_base=tangent_base,
        )

    def compose_full_latents(
        self,
        full_base: torch.Tensor,
        cluster_id: torch.Tensor,
        dz: torch.Tensor,
        scene_tokens: torch.Tensor,
        zero_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Low-rank spatial future residual ``F_base[cluster] + dF``.

        ``dF = gate * (U(h) V(h) - U(h0) V(h0))`` with ``h = LN(dz.amax(T))``
        and ``h0`` the zero-increment input, so ``dz == 0`` gives exactly
        ``F_base``.  Rows with ``zero_mask`` are hard-set to ``F_base``.
        Returns ``[B,N,D,H,W]``.
        """
        base = gather_rows(full_base, cluster_id)
        if not self.has_lowrank or cluster_id.shape[1] == 0:
            return base
        batch_size, count = cluster_id.shape
        dim, rank, tokens = self.dim, self.lowrank_dim, self.num_scene_tokens
        pooled = dz.amax(dim=-2)
        hidden = self.lowrank_in_norm(pooled)
        hidden_zero = self.lowrank_in_norm(dz.new_zeros(1, dim))
        u = self.lowrank_u_proj(hidden).reshape(batch_size, count, dim, rank)
        v = self.lowrank_v_proj(hidden).reshape(batch_size, count, rank, tokens)
        u_zero = self.lowrank_u_proj(hidden_zero).reshape(dim, rank)
        v_zero = self.lowrank_v_proj(hidden_zero).reshape(rank, tokens)
        gate = torch.sigmoid(self.lowrank_gate(scene_tokens)).squeeze(-1)
        residual = torch.matmul(u, v) - torch.matmul(u_zero, v_zero)
        residual = residual * gate[:, None, None, :].to(residual.dtype)
        # The two GEMMs differ in shape, so rows with dz == 0 can keep ~1e-8
        # of summation noise.  Zero those rows in value only (straight-through)
        # so dz == 0 gives exactly F_base without cutting the gradient that
        # starts the zero-initialised delta path.
        at_zero = (pooled == 0).all(dim=-1)[..., None, None]
        residual = torch.where(at_zero, residual - residual.detach(), residual)
        if zero_mask is not None:
            residual = residual.masked_fill(zero_mask[..., None, None], 0.0)
        height, width = self.spatial_hw
        return base + residual.reshape(batch_size, count, dim, height, width)

    def transport_to_target(
        self,
        scene_map: torch.Tensor,
        base_traj: torch.Tensor,
        base_pose_tokens: torch.Tensor,
        target_traj: torch.Tensor,
    ) -> torch.Tensor:
        """M2-A: ``P_base(a_m) + P_delta(T_{a_m}(a*), P_base(a_m), 0, S)``.

        ``base_traj [B,M,T,3]``, ``base_pose_tokens [B,M,T,D]``,
        ``target_traj [B,T,3]`` -> ``[B,M,T,D]``.  No detach (trains both).
        """
        self._require_manifold()
        batch_size, count, time_count = base_traj.shape[:3]
        base_tokens = self.predict_candidate_tokens(
            scene_map, base_traj, base_pose_tokens
        )
        scene_tokens = self._scene_tokens(scene_map)
        target = target_traj[:, None].expand(batch_size, count, time_count, 3)
        ref_index = torch.arange(count, device=base_traj.device).expand(
            batch_size, count
        )
        delta, _ = self.tangent_delta(
            target, base_traj, base_tokens, ref_index, scene_tokens, None
        )
        return base_tokens + delta

    def cf_delta(self, delta: torch.Tensor) -> torch.Tensor:
        """Counterfactual probe ``tanh(h(delta.amax(T)) - h(0))`` -> ``[B,A,6]`` fp32.

        ``h(pooled)`` and ``h(0)`` are GEMMs of different shapes, so at an
        exactly zero tangent their difference may keep ~1e-8 of summation
        noise.  Those rows are zeroed in value only (straight-through, the
        gradient is kept), so ``cf_delta(0) == 0`` holds bitwise.
        """
        if not self.has_tangent_delta:
            raise RuntimeError("cf probe requires delta_layers >= 1")
        pooled = delta.amax(dim=-2)
        zero = pooled.new_zeros(1, self.dim)
        logits = (
            self.delta_cf_head(pooled).float()
            - self.delta_cf_head(zero).float()
        )
        at_zero = (pooled == 0).all(dim=-1, keepdim=True)
        logits = torch.where(at_zero, logits - logits.detach(), logits)
        return torch.tanh(logits)


class PostTrajectoryScorer(nn.Module):
    """PB-G-compatible heads with explicit trajectory/future/scene fusion."""

    def __init__(self, config) -> None:
        super().__init__()
        dim = int(config.tf_d_model)
        ffn_dim = int(config.tf_d_ffn)
        num_heads = int(config.tf_num_head)
        self.b2d = bool(config.b2d)
        self.num_poses = int(config.num_poses)
        self.score_num = 6
        self.full_candidate_latent = bool(
            getattr(config, "posttraj_full_candidate_latent", False)
        )

        self.native_norm = nn.LayerNorm(dim)
        self.trajectory_embed = MLP(3, ffn_dim, dim)
        self.future_norm = nn.LayerNorm(dim)
        self.pose_fuse = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=float(config.tf_dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer,
            num_layers=int(config.posttraj_scorer_temporal_layers),
        )
        self.scene_attention = nn.MultiheadAttention(
            dim,
            num_heads,
            dropout=float(config.tf_dropout),
            batch_first=True,
        )
        if self.full_candidate_latent:
            self.future_spatial_attention = nn.MultiheadAttention(
                dim,
                num_heads,
                dropout=float(config.tf_dropout),
                batch_first=True,
            )
            self.future_spatial_norm = nn.LayerNorm(dim)
        self.score_norm = nn.LayerNorm(dim)
        self.pred_score = MLP(dim, ffn_dim, self.score_num)

        # This adapter supplies Q4-shaped tokens for future counterfactual
        # trajectories, which do not own native iterative-refiner queries.
        self.external_temporal_pos = nn.Parameter(
            torch.zeros(1, 1, self.num_poses, dim)
        )
        self.external_scene_proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.external_temporal_pos, std=0.02)

        self.agent_pred = bool(config.agent_pred)
        if self.agent_pred:
            agent_out = 2 * 6 * 9 if self.b2d else 2 * 40 * 9
            self.pred_col_agent = MLP(dim, ffn_dim, agent_out)

        self.area_pred = bool(config.area_pred)
        if self.area_pred:
            area_out = 2 if self.b2d else 5 * 2
            self.pred_area = MLP(dim, ffn_dim, area_out)

        self.bev_map = False
        self.bev_agent = False

        # M3 tangent-space pure-residual intra-cluster scorer.  Registered
        # last and only when enabled, so legacy checkpoints stay strict.
        self.tangent_diff_enabled = bool(
            getattr(config, "posttraj_tangent_diff_scorer_enabled", False)
        )
        if self.tangent_diff_enabled:
            intra_layers = int(getattr(config, "posttraj_intra_sa_layers", 1))
            if intra_layers < 1:
                raise ValueError("posttraj_intra_sa_layers must be positive")
            self.tangent_phi = MLP(self.num_poses * TANGENT_DIM, dim, dim)
            # eps=1.0: dz is O(1e-2); the default eps would act as a ~1/std
            # (~300x) gain and swamp the M2 gradients (review M1).
            self.tangent_dz_norm = nn.LayerNorm(dim, eps=1.0)
            self.tangent_in_proj = nn.Linear(2 * dim, dim)
            self.tangent_intra_sa = nn.ModuleList(
                IntraClusterSALayer(
                    dim=dim,
                    num_heads=num_heads,
                    ffn_dim=2 * dim,
                    dropout=float(config.tf_dropout),
                )
                for _ in range(intra_layers)
            )
            self.tangent_out_norm = nn.LayerNorm(dim)
            self.tangent_delta_score_head = nn.Linear(dim, self.score_num)
            nn.init.zeros_(self.tangent_delta_score_head.weight)
            nn.init.zeros_(self.tangent_delta_score_head.bias)

    @staticmethod
    def _scene_tokens(scene_map: torch.Tensor) -> torch.Tensor:
        return scene_map.flatten(2).transpose(1, 2)

    def external_pose_tokens(
        self,
        trajectories: torch.Tensor,
        scene_map: torch.Tensor,
    ) -> torch.Tensor:
        """Build Q4-shaped tokens without a nearest-proposal lookup."""
        if trajectories.ndim != 4 or trajectories.shape[-1] != 3:
            raise ValueError("external trajectories must be [B,K,T,3]")
        scene_global = self.external_scene_proj(
            scene_map.flatten(2).mean(dim=-1)
        )
        return (
            self.trajectory_embed(trajectories.to(dtype=scene_map.dtype))
            + scene_global[:, None, None]
            + self.external_temporal_pos
        )

    def _score_features(
        self,
        trajectories: torch.Tensor,
        pose_tokens: torch.Tensor,
        scene_map: torch.Tensor,
        candidate_future_tokens: torch.Tensor,
        candidate_full_latents: torch.Tensor = None,
        fold_scene_attention: bool = False,
    ) -> torch.Tensor:
        batch_size, proposal_count, time_count = trajectories.shape[:3]
        pose_tokens = pose_tokens.reshape(
            batch_size, proposal_count, time_count, -1
        )
        trajectory_tokens = self.trajectory_embed(
            trajectories.to(dtype=pose_tokens.dtype)
        )
        if candidate_full_latents is None:
            future_pose_tokens = self.future_norm(candidate_future_tokens)
        else:
            expected = (
                batch_size,
                proposal_count,
                pose_tokens.shape[-1],
                scene_map.shape[-2],
                scene_map.shape[-1],
            )
            if tuple(candidate_full_latents.shape) != expected:
                raise ValueError(
                    f"full candidate latents must be {expected}, got "
                    f"{tuple(candidate_full_latents.shape)}"
                )
            future_memory = candidate_full_latents.flatten(3).permute(
                0, 1, 3, 2
            ).reshape(batch_size * proposal_count, -1, pose_tokens.shape[-1])
            future_query = (
                self.native_norm(pose_tokens) + trajectory_tokens
            ).reshape(batch_size * proposal_count, time_count, -1)
            future_pose_tokens, _ = self.future_spatial_attention(
                future_query,
                future_memory,
                future_memory,
                need_weights=False,
            )
            future_pose_tokens = self.future_spatial_norm(
                future_pose_tokens.reshape(
                    batch_size, proposal_count, time_count, -1
                )
            )

        fused_pose = self.pose_fuse(
            torch.cat(
                [
                    self.native_norm(pose_tokens),
                    trajectory_tokens,
                    future_pose_tokens,
                ],
                dim=-1,
            )
        )
        fused_pose = self.temporal_encoder(
            fused_pose.reshape(
                batch_size * proposal_count, time_count, -1
            )
        )
        proposal_feature = fused_pose.amax(dim=1).reshape(
            batch_size, proposal_count, -1
        )

        if fold_scene_attention:
            # Mathematically identical: each candidate owns one query row,
            # so all candidates can attend to the shared memory at once
            # without replicating the 512 scene tokens per candidate.
            scene_tokens = self._scene_tokens(scene_map)
            scene_feature, _ = self.scene_attention(
                proposal_feature, scene_tokens, scene_tokens, need_weights=False
            )
            return self.score_norm(proposal_feature + scene_feature)

        query = proposal_feature.reshape(
            batch_size * proposal_count, 1, -1
        )
        scene_tokens = self._scene_tokens(scene_map)
        memory = (
            scene_tokens[:, None]
            .expand(-1, proposal_count, -1, -1)
            .reshape(batch_size * proposal_count, scene_tokens.shape[1], -1)
        )
        scene_feature, _ = self.scene_attention(
            query, memory, memory, need_weights=False
        )
        scene_feature = scene_feature.reshape(
            batch_size, proposal_count, -1
        )
        return self.score_norm(proposal_feature + scene_feature)

    def forward(
        self,
        proposals: torch.Tensor,
        bev_feature: torch.Tensor,
        scene_map: torch.Tensor,
        candidate_future_tokens: torch.Tensor,
        candidate_full_latents: torch.Tensor = None,
    ):
        batch_size, proposal_count, time_count = proposals.shape[:3]
        pose_tokens = bev_feature.reshape(
            batch_size, proposal_count, time_count, -1
        )
        fused_feature = self._score_features(
            proposals,
            pose_tokens,
            scene_map,
            candidate_future_tokens,
            candidate_full_latents,
        )
        pred_logit = self.pred_score(fused_feature)

        pred_agents_states = None
        pred_area_logit = None
        if self.training:
            # Preserve PB-G auxiliary supervision on its native Q4 features.
            native_feature = pose_tokens.amax(dim=2)
            if self.area_pred:
                pred_area_logit = self.pred_area(bev_feature)
            if self.agent_pred:
                pred_agents_states = self.pred_col_agent(native_feature).reshape(
                    batch_size,
                    proposal_count,
                    time_count,
                    -1,
                    2,
                    9,
                )

        return (
            pred_logit,
            None,
            pred_agents_states,
            pred_area_logit,
            None,
            None,
            None,
        )

    def score_external(
        self,
        trajectories: torch.Tensor,
        scene_map: torch.Tensor,
        candidate_future_tokens: torch.Tensor,
        candidate_full_latents: torch.Tensor = None,
    ) -> torch.Tensor:
        pose_tokens = self.external_pose_tokens(trajectories, scene_map)
        fused = self._score_features(
            trajectories,
            pose_tokens,
            scene_map,
            candidate_future_tokens,
            candidate_full_latents,
        )
        return self.pred_score(fused)

    # ------------------------------------------------------------------
    # M3: base-tangent decomposition.  pred_logit = base_logits[cluster]
    # + delta_logits, where delta_logits is a pure residual that vanishes at
    # the cluster base point and is computed by an intra-cluster attention
    # whose keys are the online proposals only.
    # ------------------------------------------------------------------
    def _require_tangent(self) -> None:
        if not self.tangent_diff_enabled:
            raise RuntimeError("tangent-diff scorer is disabled")

    def score_anchors_legacy(
        self,
        anchors: torch.Tensor,
        ref_pose_tokens: torch.Tensor,
        scene_map: torch.Tensor,
        z_ext: torch.Tensor,
        full_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standard scorer on manifold anchors (folded scene attention) -> ``[B,A,6]``."""
        fused = self._score_features(
            anchors,
            ref_pose_tokens,
            scene_map,
            z_ext,
            full_latents,
            fold_scene_attention=True,
        )
        return self.pred_score(fused)

    def tangent_candidate_features(
        self, dz: torch.Tensor, tangent_base: torch.Tensor
    ) -> torch.Tensor:
        """``dz [B,N,T,D]``, ``tangent_base [B,N,T,8]`` -> candidate features ``[B,N,D]``."""
        self._require_tangent()
        pooled = self.tangent_dz_norm(dz.amax(dim=-2))
        phi = self.tangent_phi(
            tangent_base.flatten(-2).to(dtype=pooled.dtype)
        )
        return self.tangent_in_proj(torch.cat([pooled, phi.to(pooled.dtype)], dim=-1))

    def _tangent_head(
        self,
        queries: torch.Tensor,
        query_cluster: torch.Tensor,
        keys: torch.Tensor,
        key_cluster: torch.Tensor,
    ) -> torch.Tensor:
        allowed = query_cluster[:, :, None] == key_cluster[:, None, :]
        hidden = queries
        for layer in self.tangent_intra_sa:
            hidden = layer(hidden, keys, allowed)
        return self.tangent_delta_score_head(self.tangent_out_norm(hidden))

    def _tangent_zero_logits(
        self,
        keys: torch.Tensor,
        key_cluster: torch.Tensor,
        num_clusters: int,
    ) -> torch.Tensor:
        """Baseline ``H(c_0 | cluster k)`` for every cluster -> ``[B,K,6]``."""
        batch_size, _, dim = keys.shape
        zero_dz = keys.new_zeros(1, 1, self.num_poses, dim)
        zero_tangent = keys.new_zeros(1, 1, self.num_poses, TANGENT_DIM)
        zero_feature = self.tangent_candidate_features(zero_dz, zero_tangent)
        queries = zero_feature.expand(batch_size, num_clusters, -1)
        query_cluster = torch.arange(num_clusters, device=keys.device).expand(
            batch_size, num_clusters
        )
        return self._tangent_head(queries, query_cluster, keys, key_cluster)

    def tangent_delta_logits(
        self,
        queries: torch.Tensor,
        query_cluster: torch.Tensor,
        keys: torch.Tensor,
        key_cluster: torch.Tensor,
        zero_logits: torch.Tensor,
        zero_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pure-residual delta logits ``H(c|k) - H(c_0|k)`` -> ``[B,N,6]``."""
        self._require_tangent()
        logits = self._tangent_head(queries, query_cluster, keys, key_cluster)
        logits = logits - gather_rows(zero_logits, query_cluster).to(logits.dtype)
        if zero_mask is not None:
            logits = logits.masked_fill(zero_mask[..., None], 0.0)
        return logits

    def forward_tangent(
        self,
        proposals: torch.Tensor,
        bev_feature: torch.Tensor,
        scene_map: torch.Tensor,
        rollout: ManifoldRollout,
    ):
        """Score online proposals with the base-tangent decomposition.

        Returns ``(seven_tuple, TangentScoreState)`` where the tuple has the
        same layout as ``forward``.  ``base_logits`` run the unchanged legacy
        scorer once per cluster on the medoids.
        """
        self._require_tangent()
        batch_size, proposal_count, time_count = proposals.shape[:3]
        pose_tokens = bev_feature.reshape(
            batch_size, proposal_count, time_count, -1
        )
        kmedoids = rollout.kmedoids
        num_clusters = kmedoids.medoid_idx.shape[1]
        medoid_traj = gather_rows(proposals, kmedoids.medoid_idx)
        medoid_pose = gather_rows(pose_tokens, kmedoids.medoid_idx)
        base_feature = self._score_features(
            medoid_traj,
            medoid_pose,
            scene_map,
            rollout.z_base,
            rollout.full_base,
        )
        base_logits = self.pred_score(base_feature)
        keys = self.tangent_candidate_features(
            rollout.delta_prop, rollout.tangent_prop
        )
        zero_logits = self._tangent_zero_logits(
            keys, kmedoids.cluster_id, num_clusters
        )
        delta_logits = self.tangent_delta_logits(
            keys,
            kmedoids.cluster_id,
            keys,
            kmedoids.cluster_id,
            zero_logits,
            zero_mask=kmedoids.is_medoid,
        )
        pred_logit = (
            gather_rows(base_logits, kmedoids.cluster_id).to(delta_logits.dtype)
            + delta_logits
        )

        pred_agents_states = None
        pred_area_logit = None
        if self.training:
            native_feature = pose_tokens.amax(dim=2)
            if self.area_pred:
                pred_area_logit = self.pred_area(bev_feature)
            if self.agent_pred:
                pred_agents_states = self.pred_col_agent(native_feature).reshape(
                    batch_size,
                    proposal_count,
                    time_count,
                    -1,
                    2,
                    9,
                )
        state = TangentScoreState(
            base_logits=base_logits,
            keys=keys,
            key_cluster=kmedoids.cluster_id,
            zero_logits=zero_logits,
        )
        return (
            pred_logit,
            None,
            pred_agents_states,
            pred_area_logit,
            None,
            None,
            None,
        ), state

    def score_anchors_tangent(
        self,
        anchor_rollout: AnchorRollout,
        state: TangentScoreState,
    ) -> torch.Tensor:
        """``sg(base_logits)[cluster] + delta_logits`` for anchors -> ``[B,A,6]``.

        Base logits and keys are detached here (anchors never train the
        proposal-side representation).  The zero baseline ``H(c_0|k)`` is
        recomputed live from the detached keys so the tangent head receives
        the exact pure-residual gradient ``dH(c|k) - dH(c_0|k)``.
        """
        self._require_tangent()
        features = self.tangent_candidate_features(
            anchor_rollout.dz_base, anchor_rollout.tangent_base
        )
        keys = state.keys.detach()
        if torch.is_grad_enabled():
            zero_logits = self._tangent_zero_logits(
                keys, state.key_cluster, state.base_logits.shape[1]
            )
        else:  # identical values; skip the recompute when no grad is needed
            zero_logits = state.zero_logits.detach()
        delta_logits = self.tangent_delta_logits(
            features,
            anchor_rollout.cluster_id,
            keys,
            state.key_cluster,
            zero_logits,
            zero_mask=None,
        )
        base = gather_rows(state.base_logits.detach(), anchor_rollout.cluster_id)
        return base.to(delta_logits.dtype) + delta_logits
