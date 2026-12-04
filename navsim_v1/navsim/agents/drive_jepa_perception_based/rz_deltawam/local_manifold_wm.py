from typing import TYPE_CHECKING, Dict

import torch
from torch import nn

from .attention import BatchFirstAttention

if TYPE_CHECKING:
    from ..drive_jepa_config import DriveJEPAConfig


class PostRolloutSA(nn.Module):
    def __init__(self, config: "DriveJEPAConfig") -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            config.tf_d_model, config.tf_num_head, config.tf_d_ffn, config.tf_dropout,
            activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, config.rz_post_sa_layers, enable_nested_tensor=False
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        first_slot = torch.arange(valid.shape[-1], device=valid.device) == 0
        safe_valid = valid | ((~valid.any(dim=-1, keepdim=True)) & first_slot)
        encoded = self.encoder(x.transpose(0, 1), src_key_padding_mask=~safe_valid).transpose(0, 1)
        return encoded * valid.unsqueeze(-1)


class _CandidateRolloutLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.self_attention = BatchFirstAttention(dim, heads, dropout=dropout)
        self.cross_attention = BatchFirstAttention(dim, heads, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        temporal = self.self_norm(query.flatten(0, 1))
        temporal = self.self_attention(temporal, temporal, temporal, need_weights=False)[0]
        query = query + self.dropout(temporal.reshape_as(query))
        # Cross-attention reads only scene keys. Flattening the queries here
        # reuses each group's memory projection without mixing candidate queries.
        context = self.cross_attention(
            self.cross_norm(query.flatten(1, 2)), memory, memory, need_weights=False
        )[0].reshape_as(query)
        query = query + self.dropout(context)
        return query + self.dropout(self.ffn(self.ffn_norm(query)))


class ZoneLocalManifoldWorldModel(nn.Module):
    def __init__(self, config: "DriveJEPAConfig") -> None:
        super().__init__()
        dim = config.tf_d_model
        ffn = config.tf_d_ffn
        self.temporal_pos = nn.Parameter(torch.empty(1, config.num_poses, dim))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        self.base_pose_mlp = nn.Sequential(nn.Linear(4, ffn), nn.GELU(), nn.Linear(ffn, dim))
        self.delta_mlp = nn.Sequential(nn.Linear(8, ffn), nn.GELU(), nn.Linear(ffn, dim))
        self.delta_fuse = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.GELU())
        # The supplied memory enters the pre-norm decoder cross-attention directly.
        layer = nn.TransformerDecoderLayer(
            dim, config.tf_num_head, ffn, config.tf_dropout,
            activation="gelu", norm_first=True,
        )
        self.p_base = nn.TransformerDecoder(layer, config.rz_p_base_layers)
        self.p_delta = nn.ModuleList(
            _CandidateRolloutLayer(dim, config.tf_num_head, ffn, config.tf_dropout)
            for _ in range(config.rz_p_delta_layers)
        )
        self.base_out_norm = nn.LayerNorm(dim)
        self.delta_zero_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.delta_zero_proj.weight)
        nn.init.zeros_(self.delta_zero_proj.bias)
        self.delta_temp_enc = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.base_temp_enc = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.post_rollout_sa = PostRolloutSA(config)
        self.stage1_head = nn.Sequential(nn.Linear(3 * dim, ffn), nn.GELU(), nn.Linear(ffn, 6))

    @staticmethod
    def encode_pose_geometry(traj: torch.Tensor) -> torch.Tensor:
        x, y, heading = traj.float().unbind(dim=-1)
        return torch.stack((x, y, heading.sin(), heading.cos()), dim=-1)

    @staticmethod
    def encode_relative_delta(traj: torch.Tensor, ref_traj: torch.Tensor) -> torch.Tensor:
        dx, dy, dpsi = (traj.float() - ref_traj.float()).unbind(dim=-1)
        ref_heading = ref_traj[..., 2].float()
        cos_r, sin_r = ref_heading.cos(), ref_heading.sin()
        dx_loc = cos_r * dx + sin_r * dy
        dy_loc = -sin_r * dx + cos_r * dy
        dpsi = torch.atan2(dpsi.sin(), dpsi.cos())
        local = torch.stack((dx_loc, dy_loc, dpsi), dim=-1)
        vx, vy, omega = (torch.diff(local, dim=-2, prepend=torch.zeros_like(local[..., :1, :])) / 0.5).unbind(-1)
        dist_sq = dx_loc.square() + dy_loc.square()
        distance = torch.where(dist_sq > 0, (dist_sq + 1e-6).sqrt(), 0.0)
        return torch.stack((dx_loc, dy_loc, dpsi.sin(), dpsi.cos() - 1, vx, vy, omega, distance), dim=-1)

    def _run_p_base_single(self, traj: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        query = self.base_pose_mlp(self.encode_pose_geometry(traj)) + self.temporal_pos
        decoded = self.p_base(query.transpose(0, 1), memory.transpose(0, 1)).transpose(0, 1)
        return self.base_out_norm(decoded)

    def _run_p_delta_single(
        self, relative_delta: torch.Tensor, base: torch.Tensor, memory: torch.Tensor
    ) -> torch.Tensor:
        return self._run_p_delta(relative_delta.unsqueeze(1), base.unsqueeze(1), memory).squeeze(1)

    def _run_p_delta(self, relative_delta, base, memory):
        delta = self.delta_mlp(relative_delta)
        query = self.delta_fuse(torch.cat((base.expand_as(delta), delta), dim=-1)) + self.temporal_pos
        for layer in self.p_delta:
            query = layer(query, memory)
        return self.delta_zero_proj(query)

    @staticmethod
    def _select_medoid(group_trajs, valid, hard_neg):
        medoid_cand = valid & ~hard_neg
        medoid_cand = torch.where(medoid_cand.any(dim=-1, keepdim=True), medoid_cand, valid)
        # Compute direct per-time Euclidean distances to keep diagonal distances exactly zero.
        with torch.autocast(device_type=group_trajs.device.type, enabled=False):
            xy = group_trajs[..., :2].float().transpose(2, 3)
            distance = torch.cdist(xy, xy, compute_mode="donot_use_mm_for_euclid_dist").mean(dim=2)
            cost = (distance * medoid_cand.unsqueeze(-2)).sum(dim=-1).masked_fill(~medoid_cand, torch.inf)
        return cost.argmin(dim=-1)

    def forward(
        self,
        proposals: torch.Tensor,
        kv_mem: torch.Tensor,
        r_zone_all: torch.Tensor,
        group_traj_idx: torch.Tensor,
        group_valid_mask: torch.Tensor,
        is_hard_neg_anchor: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch_size, groups, slots = group_traj_idx.shape
        _, time_count, dim = self.temporal_pos.shape
        batch = torch.arange(batch_size, device=proposals.device)
        group_trajs = proposals.detach()[batch[:, None, None], group_traj_idx]
        medoid_slot = self._select_medoid(group_trajs, group_valid_mask, is_hard_neg_anchor)
        anchor_idx = medoid_slot[..., None, None, None].expand(-1, -1, 1, time_count, 3)
        ref_traj = group_trajs.gather(2, anchor_idx).squeeze(2)
        nonempty = group_valid_mask.any(dim=-1)[..., None, None]
        ref_traj = ref_traj * nonempty

        flat_mem = kv_mem.flatten(0, 1)
        base = self._run_p_base_single(ref_traj.flatten(0, 1), flat_mem).reshape(
            batch_size, groups, time_count, dim
        ) * nonempty
        relative_delta = self.encode_relative_delta(group_trajs, ref_traj.unsqueeze(2))
        delta_xy_norm = relative_delta[..., 7].mean(dim=-1) * group_valid_mask
        delta = self._run_p_delta(relative_delta.flatten(0, 1), base.flatten(0, 1).unsqueeze(1), flat_mem)
        slot_mask = group_valid_mask[..., None, None]
        delta = delta.reshape(batch_size, groups, slots, time_count, dim) * slot_mask
        z_full = (base.unsqueeze(2) + delta) * slot_mask

        delta_pool = self.delta_temp_enc(delta).amax(dim=-2)
        base_pool = self.base_temp_enc(base).amax(dim=-2).unsqueeze(2).expand_as(delta_pool)
        h_intra = self.post_rollout_sa(delta_pool.flatten(0, 1), group_valid_mask.flatten(0, 1))
        stage1_logits = self.stage1_head(
            torch.cat((base_pool, h_intra.reshape_as(delta_pool),
                       r_zone_all.unsqueeze(2).expand_as(delta_pool)), dim=-1)
        )
        return {
            "ref_traj": ref_traj,
            "medoid_slot": medoid_slot,
            "z_base": base,
            "delta_z": delta,
            "delta_xy_norm": delta_xy_norm,
            "z_full": z_full,
            "stage1_logits": stage1_logits,
            "s_stage1_raw": stage1_logits[..., 5].float().sigmoid(),
        }

    def recompute_expert_non_zero_delta(
        self,
        proposals: torch.Tensor,
        kv_mem: torch.Tensor,
        primary_group_idx: torch.Tensor,
        i_exp: torch.Tensor,
        min_delta_m: float = 0.15,
    ) -> torch.Tensor:
        batch = torch.arange(proposals.shape[0], device=proposals.device)
        proposals = proposals.detach().float()
        expert = proposals[batch, i_exp]
        primary = primary_group_idx[batch, i_exp]
        ade_xy = torch.linalg.vector_norm(
            proposals[..., :2] - expert[:, None, :, :2], dim=-1
        ).mean(dim=-1)
        valid_neighbor = ade_xy >= min_delta_m
        same_group = primary_group_idx == primary.unsqueeze(1)
        cost = ade_xy + (~same_group) * 5.0 + (~valid_neighbor) * 1e6
        has_neighbor = valid_neighbor.any(dim=-1)
        anchor_idx = torch.where(has_neighbor, cost.argmin(dim=-1), ade_xy.argmax(dim=-1))
        anchor = proposals[batch, anchor_idx]

        # Start with the furthest proposal if the pool has collapsed. Move it
        # along its mean displacement (or locally left for exact duplicates)
        # so the expert still gets a physically non-degenerate reference.
        offset = anchor[..., :2] - expert[..., :2]
        length = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        local_left = torch.stack((-expert[..., 2].sin(), expert[..., 2].cos()), dim=-1)
        direction = torch.where(length > 0, offset / length.clamp_min(1e-8), local_left)
        shift = (min_delta_m - ade_xy[batch, anchor_idx]).clamp_min(0) + 1e-5
        adjusted = torch.cat((anchor[..., :2] + shift[:, None, None] * direction, anchor[..., 2:]), dim=-1)
        anchor = torch.where(has_neighbor[:, None, None], anchor, adjusted)

        memory = kv_mem[batch, primary]
        base = self._run_p_base_single(anchor, memory)
        return base + self._run_p_delta_single(self.encode_relative_delta(expert, anchor), base, memory)
