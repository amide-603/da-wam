from typing import TYPE_CHECKING, Dict

import torch
from torch import nn
from torch.nn import functional as F

from .attention import BatchFirstAttention

if TYPE_CHECKING:
    from ..drive_jepa_config import DriveJEPAConfig


class _RiskZoneLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.self_attn = BatchFirstAttention(dim, heads, dropout=dropout)
        # Spotlight weights must remain normalized during training as well.
        self.cross_attn = BatchFirstAttention(dim, heads)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, zones: torch.Tensor, scene: torch.Tensor):
        q = self.self_norm(zones)
        zones = zones + self.dropout(self.self_attn(q, q, q, need_weights=False)[0])
        cross, weights = self.cross_attn(
            self.cross_norm(zones), scene, scene, need_weights=True, average_attn_weights=True
        )
        zones = zones + self.dropout(cross)
        return zones + self.dropout(self.ffn(self.ffn_norm(zones))), weights


class RiskZoneDecoder(nn.Module):
    def __init__(self, config: "DriveJEPAConfig") -> None:
        super().__init__()
        dim = config.tf_d_model
        ego_dim = 7 + config.command_num if config.b2d else 11
        self.static_count = config.rz_num_static_zones
        self.dynamic_count = config.rz_num_dynamic_zones
        zone_count = self.static_count + self.dynamic_count
        self.poses = config.num_poses
        self.topk = config.rz_spotlight_topk
        self.bev_size = config.rz_bev_h, config.rz_bev_w

        self.ego_proj = nn.Sequential(
            nn.Linear(ego_dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.zone_queries = nn.Parameter(torch.empty(1, zone_count, dim))
        self.r_free_space = nn.Parameter(torch.empty(1, dim))
        nn.init.trunc_normal_(self.zone_queries, std=0.02)
        nn.init.trunc_normal_(self.r_free_space, std=0.02)
        self.layers = nn.ModuleList(
            _RiskZoneLayer(dim, config.tf_num_head, config.tf_d_ffn, config.tf_dropout)
            for _ in range(config.rz_decoder_layers)
        )
        self.r0_norm = nn.LayerNorm(dim)
        self.r_risk_norm = nn.LayerNorm(dim)
        self.g0_roi_norm = nn.LayerNorm(dim)

        self.pi_static_head = nn.Linear(dim, 1)
        self.bev_proj = nn.Sequential(nn.Conv2d(dim, 64, 1), nn.GELU())
        self.bev_conv = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU()
        )
        self.static_film = nn.Linear(dim, 2 * 64)
        self.static_grid_head = nn.Conv2d(64, 1, 1)
        self.pi_dyn_head = nn.Linear(dim, 1)
        self.tube_head = nn.Linear(dim, self.poses * 6)
        longitudinal = torch.arange(1, self.poses + 1, dtype=torch.float32) * 4
        lateral = torch.linspace(-9.0, 9.0, self.dynamic_count)
        prior = torch.stack(torch.broadcast_tensors(longitudinal[None, :], lateral[:, None]), dim=-1)
        self.tube_xy_prior = nn.Parameter(prior.unsqueeze(0))

    def forward(
        self,
        scene_map: torch.Tensor,
        scene_tokens_pos: torch.Tensor,
        ego_status: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch_size, dim, height, width = scene_map.shape
        ego_cond = self.ego_proj(ego_status)
        risk_zones = self.zone_queries + ego_cond.unsqueeze(1)
        for layer in self.layers:
            risk_zones, attn_probs = layer(risk_zones, scene_tokens_pos)

        top_w, top_idx = torch.topk(attn_probs.float(), k=self.topk, dim=-1)
        norm_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-6)
        risk_scene = scene_tokens_pos.unsqueeze(1).expand(-1, risk_zones.shape[1], -1, -1)
        spotlight = risk_scene.gather(2, top_idx.unsqueeze(-1).expand(-1, -1, -1, dim))
        mod_scale = (0.5 + 0.5 * norm_w * self.topk).clamp(0.5, 2.5)
        spotlight = spotlight * mod_scale.unsqueeze(-1).to(spotlight.dtype)

        scene_pos_map = scene_tokens_pos.transpose(1, 2).reshape(batch_size, dim, height, width)
        g0_roi = F.avg_pool2d(scene_pos_map, kernel_size=4, stride=4)
        g0_roi = self.g0_roi_norm(g0_roi.flatten(2).transpose(1, 2))
        if self.topk != g0_roi.shape[1]:
            g0_roi = F.adaptive_avg_pool1d(g0_roi.transpose(1, 2), self.topk).transpose(1, 2)
        r_0 = self.r0_norm(self.r_free_space + g0_roi.mean(dim=1) + ego_cond).unsqueeze(1)
        r_risk = self.r_risk_norm(risk_zones)
        kv_g0 = torch.cat((r_0.unsqueeze(2), g0_roi.unsqueeze(1)), dim=2)
        kv_risk = torch.cat((r_risk.unsqueeze(2), spotlight), dim=2)

        stat_zones = r_risk[:, :self.static_count]
        logit_pi_static = self.pi_static_head(stat_zones).squeeze(-1)
        bev_feat = self.bev_conv(
            F.interpolate(self.bev_proj(scene_map), self.bev_size, mode="bilinear", align_corners=False)
        )
        film_w, film_b = self.static_film(stat_zones)[..., None, None].chunk(2, dim=2)
        static_feat = (1 + film_w) * bev_feat.unsqueeze(1) + film_b
        logit_static_grid = self.static_grid_head(static_feat.flatten(0, 1)).reshape(
            batch_size, self.static_count, *self.bev_size
        )

        dyn_zones = r_risk[:, self.static_count:]
        logit_pi_dyn = self.pi_dyn_head(dyn_zones).squeeze(-1)
        raw_tube = self.tube_head(dyn_zones).reshape(batch_size, self.dynamic_count, self.poses, 6)
        mu = raw_tube[..., :2] + self.tube_xy_prior
        raw_yaw = raw_tube[..., 2].float()
        yaw = torch.atan2(raw_yaw.sin(), raw_yaw.cos())
        sigma_lon = 2.0 + F.softplus(raw_tube[..., 3].float())
        sigma_lat = 1.2 + F.softplus(raw_tube[..., 4].float())
        tubes = torch.stack((mu[..., 0], mu[..., 1], yaw, sigma_lon, sigma_lat,
                             raw_tube[..., 5].float().sigmoid()), dim=-1)
        return {
            "kv_mem": torch.cat((kv_g0, kv_risk), dim=1),
            "r_zone_all": torch.cat((r_0, r_risk), dim=1),
            "logit_static_grid": logit_static_grid,
            "R_static": logit_static_grid.float().sigmoid(),
            "logit_pi_static": logit_pi_static,
            "pi_static": logit_pi_static.float().sigmoid(),
            "R_dyn": tubes,
            "logit_pi_dyn": logit_pi_dyn,
            "pi_dyn": logit_pi_dyn.float().sigmoid(),
            "attn_probs": attn_probs,
        }
