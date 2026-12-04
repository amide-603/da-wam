from typing import TYPE_CHECKING, Tuple

import torch
from torch import nn

from ..bevformer.transformer_decoder import MLP

from .attention import BatchFirstAttention

if TYPE_CHECKING:
    from ..drive_jepa_config import DriveJEPAConfig


class _HolisticLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.self_attention = BatchFirstAttention(dim, num_heads, dropout=dropout)
        self.cross_attention = BatchFirstAttention(dim, num_heads, dropout=dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, scene_tokens, attention_bias):
        q = self.self_norm(tokens)
        mask_dtype = q.dtype
        if q.device.type == "cpu" and torch.is_autocast_cpu_enabled():
            mask_dtype = torch.get_autocast_cpu_dtype()
        if q.device.type == "cuda" and torch.is_autocast_enabled():
            mask_dtype = torch.get_autocast_gpu_dtype()
        attention_bias = attention_bias.to(mask_dtype)
        tokens = tokens + self.dropout(
            self.self_attention(q, q, q, attn_mask=attention_bias, need_weights=False)[0]
        )
        tokens = tokens + self.dropout(
            self.cross_attention(self.cross_norm(tokens), scene_tokens, scene_tokens, need_weights=False)[0]
        )
        return tokens + self.dropout(self.ffn(self.ffn_norm(tokens)))


class Stage2HolisticArbitrator(nn.Module):
    def __init__(self, config: "DriveJEPAConfig") -> None:
        super().__init__()
        dim, ffn = config.tf_d_model, config.tf_d_ffn
        self.num_heads = config.tf_num_head
        self.gamma = config.rz_stage2_quality_gamma
        self.residual_alpha = config.rz_stage1_residual_alpha
        self.budget = config.rz_stage2_budget
        self.native_norm = nn.LayerNorm(dim)
        self.trajectory_embed = MLP(3, ffn, dim)
        self.future_norm = nn.LayerNorm(dim)
        self.pose_fuse = nn.Sequential(nn.Linear(3 * dim, dim), nn.LayerNorm(dim), nn.GELU())
        temporal_layer = nn.TransformerEncoderLayer(
            dim, self.num_heads, ffn, config.tf_dropout,
            activation="gelu", norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer, config.posttraj_scorer_temporal_layers, enable_nested_tensor=False
        )
        self.layers = nn.ModuleList(
            _HolisticLayer(dim, self.num_heads, ffn, config.tf_dropout)
            for _ in range(config.rz_stage2_layers)
        )
        self.score_norm = nn.LayerNorm(dim)
        self.pred_score = MLP(dim, ffn, 6)
        self.external_temporal_pos = nn.Parameter(
            torch.zeros(1, 1, config.num_poses, dim), requires_grad=config.posttraj_joint_enabled
        )
        self.external_scene_proj = nn.Linear(dim, dim).requires_grad_(config.posttraj_joint_enabled)
        nn.init.trunc_normal_(self.external_temporal_pos, std=0.02)

    def external_pose_tokens(
        self,
        trajectories: torch.Tensor,
        scene_map: torch.Tensor,
    ) -> torch.Tensor:
        """Build Q4-shaped tokens without a nearest-proposal lookup."""
        if trajectories.ndim != 4 or trajectories.shape[-1] != 3:
            raise ValueError("external trajectories must be [B,K,T,3]")
        scene_global = self.external_scene_proj(scene_map.flatten(2).mean(dim=-1))
        return (
            self.trajectory_embed(trajectories.to(dtype=scene_map.dtype))
            + scene_global[:, None, None]
            + self.external_temporal_pos
        )

    def _score_finalists(self, proposals, pose_tokens, scene_tokens, future, logits_s1, min_prob):
        batch, finalists, _, dim = pose_tokens.shape
        traj_emb = self.trajectory_embed(proposals.to(pose_tokens.dtype))
        fused_pose = self.pose_fuse(
            torch.cat((self.native_norm(pose_tokens), traj_emb, self.future_norm(future)), dim=-1)
        )
        temporal_tokens = fused_pose.flatten(0, 1).transpose(0, 1)
        h_elites = self.temporal_encoder(temporal_tokens).amax(dim=0).reshape(batch, finalists, dim)
        key_bias = self.gamma * min_prob.detach().float().clamp_min(1e-4).log()
        attention_bias = key_bias[:, None, None, :].expand(
            -1, self.num_heads, finalists, -1
        ).reshape(batch * self.num_heads, finalists, finalists)
        for layer in self.layers:
            h_elites = layer(h_elites, scene_tokens, attention_bias)
        logits = self.pred_score(self.score_norm(h_elites))
        final_logit = logits[..., 5:].float() + self.residual_alpha * logits_s1.unsqueeze(-1)
        return torch.cat((logits[..., :5], final_logit), dim=-1)

    def forward(
        self,
        proposals: torch.Tensor,
        pose_tokens: torch.Tensor,
        scene_tokens_pos: torch.Tensor,
        z_bar_all: torch.Tensor,
        elite_idx: torch.Tensor,
        elite_s1_logit: torch.Tensor,
        elite_s1_min_prob: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, candidate_count = proposals.shape[:2]
        row = torch.arange(batch, device=proposals.device)[:, None]
        elite_logits = self._score_finalists(
            proposals[row, elite_idx], pose_tokens[row, elite_idx], scene_tokens_pos,
            z_bar_all[row, elite_idx], elite_s1_logit, elite_s1_min_prob,
        )
        if self.external_temporal_pos.requires_grad:
            # The optional joint schedule skips external anchors during warm-up.
            # Keep their parameters in the DDP graph while their weight is zero.
            adapter_reference = (
                self.external_scene_proj(scene_tokens_pos[:, :1].detach()).sum()
                + self.external_temporal_pos.sum()
            )
            elite_logits = elite_logits + 0.0 * adapter_reference
        pred_logit = elite_logits.new_full((batch, candidate_count, 6), -20.0).scatter(
            1, elite_idx.unsqueeze(-1).expand_as(elite_logits), elite_logits
        )
        elite_probs = elite_logits[..., 5].sigmoid().clamp(min=1e-6, max=1 - 1e-6)
        pdm_score = elite_probs.new_full((batch, candidate_count), -1.0).scatter(1, elite_idx, elite_probs)
        return elite_logits, pred_logit, pdm_score

    def score_external(
        self, trajectories, scene_map, scene_tokens_pos, candidate_future_tokens,
        stage1_logits, stage1_min_probs,
    ) -> torch.Tensor:
        """Score every supplied counterfactual, in groups of at most 48."""
        pose_tokens = self.external_pose_tokens(trajectories, scene_map)
        inputs = (trajectories, pose_tokens, candidate_future_tokens, stage1_logits, stage1_min_probs)
        return torch.cat([
            self._score_finalists(traj, pose, scene_tokens_pos, future, logits, min_prob)
            for traj, pose, future, logits, min_prob in zip(*(x.split(self.budget, dim=1) for x in inputs))
        ], dim=1)
