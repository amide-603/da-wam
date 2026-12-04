from typing import Tuple
import torch
import torch.nn as nn


class RZJEPADenseDecoder(nn.Module):
    """DDP-safe spatial future latent decoder 100% key-compatible with PostTrajectoryFutureHead."""

    def __init__(
        self,
        dim: int = 256,
        num_poses: int = 8,
        spatial_hw: Tuple[int, int] = (16, 32),
        num_heads: int = 8,
        ffn_dim: int = 1024,
        full_decoder_layers: int = 2,
        dropout: float = 0.0,
        enable_future_decoder: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_poses = int(num_poses)
        self.spatial_hw = tuple(int(v) for v in spatial_hw)
        self.num_scene_tokens = self.spatial_hw[0] * self.spatial_hw[1]
        self.enable_future_decoder = bool(enable_future_decoder)

        # Always instantiated: provides normalized 2D-positioned scene tokens to RiskZoneDecoder & Stage 2
        self.scene_norm = nn.LayerNorm(self.dim)
        self.scene_pos = nn.Parameter(torch.zeros(1, self.num_scene_tokens, self.dim))
        nn.init.trunc_normal_(self.scene_pos, std=0.02)

        # Only instantiated when posttraj_future_enabled=True (prevents unused DDP params when L_JEPA is off!)
        if self.enable_future_decoder:
            self.full_queries = nn.Parameter(torch.zeros(1, self.num_scene_tokens, self.dim))
            full_layer = nn.TransformerDecoderLayer(
                d_model=self.dim,
                nhead=num_heads,
                dim_feedforward=ffn_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.full_decoder = nn.TransformerDecoder(full_layer, num_layers=full_decoder_layers)
            self.full_norm = nn.LayerNorm(self.dim)
            nn.init.trunc_normal_(self.full_queries, std=0.02)

    def _scene_tokens(self, scene_map: torch.Tensor) -> torch.Tensor:
        """scene_map: [B, 256, 16, 32] -> [B, 512, 256] (LayerNormed with 2D scene_pos)."""
        tokens = scene_map.flatten(2).transpose(1, 2)
        return self.scene_norm(tokens + self.scene_pos)

    @staticmethod
    def match_proposals(
        trajectories: torch.Tensor,
        target_trajectory: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact L1 full-pose matching [B, P, 8, 3] vs [B, 8, 3] -> (matched_idx [B], matched_dist [B])."""
        distances = torch.linalg.vector_norm(
            trajectories - target_trajectory[:, None], ord=1, dim=-1
        ).mean(dim=-1)
        matched_distance, matched_index = distances.min(dim=1)
        return matched_index.detach(), matched_distance

    def decode_full_latent(
        self,
        scene_map: torch.Tensor,
        selected_candidate_tokens: torch.Tensor,
        horizon_offset: int = 1,
    ) -> torch.Tensor:
        """Decode [B, T=8, D=256] unpooled temporal future tokens -> [B, 256, 16, 32]."""
        if not self.enable_future_decoder:
            raise RuntimeError("RZJEPADenseDecoder future decoder is disabled")
        if selected_candidate_tokens.ndim != 3:
            raise ValueError(f"Expected [B, T, D], got {tuple(selected_candidate_tokens.shape)}")
        scene_tokens = self._scene_tokens(scene_map)
        queries = scene_tokens + self.full_queries
        if horizon_offset < 1:
            raise ValueError("horizon_offset must be >= 1")
        if horizon_offset != 1:
            freq = torch.exp(
                torch.arange(0, self.dim, 2, device=queries.device, dtype=torch.float32)
                * (-9.210340372 / self.dim)
            )
            phase = (horizon_offset - 1) * 0.5 * freq
            encoding = torch.zeros(self.dim, device=queries.device, dtype=torch.float32)
            encoding[0::2] = phase.sin()
            encoding[1::2] = phase[: encoding[1::2].numel()].cos() - 1.0
            queries = queries + encoding.to(queries.dtype)
        decoded = self.full_norm(self.full_decoder(queries, selected_candidate_tokens))
        h, w = self.spatial_hw
        return decoded.transpose(1, 2).reshape(scene_map.shape[0], self.dim, h, w)

    def decode_matched_latent(
        self,
        scene_map: torch.Tensor,
        candidate_tokens: torch.Tensor,
        trajectories: torch.Tensor,
        target_trajectory: torch.Tensor,
        horizon_offset: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        matched_index, matched_distance = self.match_proposals(trajectories, target_trajectory)
        batch_index = torch.arange(candidate_tokens.shape[0], device=candidate_tokens.device)
        selected_tokens = candidate_tokens[batch_index, matched_index]
        predicted_latent = self.decode_full_latent(
            scene_map, selected_tokens, horizon_offset=horizon_offset
        )
        return predicted_latent, matched_index, matched_distance
