from typing import TYPE_CHECKING, Dict

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from ..drive_jepa_config import DriveJEPAConfig


def _swept_segment_response(proposals: torch.Tensor, tubes: torch.Tensor):
    """Continuous closest approach over each interval in the midpoint tube frame."""
    xy = proposals[..., :2].float()
    tubes = tubes.float()
    xy = torch.cat((torch.zeros_like(xy[..., :1, :]), xy), dim=-2)
    mu = tubes[..., :2]
    mu_zero = 2 * mu[..., :1, :] - mu[..., 1:2, :]
    mu = torch.cat((mu_zero, mu), dim=-2)
    yaw, sigma_lon, sigma_lat, amp = tubes[..., 2:].unbind(-1)
    yaw = torch.cat((yaw[..., :1], yaw), dim=-1)
    mean_yaw = torch.atan2(
        yaw[..., :-1].sin() + yaw[..., 1:].sin(),
        yaw[..., :-1].cos() + yaw[..., 1:].cos(),
    )
    lon = torch.stack((mean_yaw.cos(), mean_yaw.sin()), dim=-1)
    lat = torch.stack((-mean_yaw.sin(), mean_yaw.cos()), dim=-1)
    lon_sigma = _segment_means(sigma_lon).clamp_min(1e-6).unsqueeze(1)
    lat_sigma = _segment_means(sigma_lat).clamp_min(1e-6).unsqueeze(1)
    offset = xy.unsqueeze(2) - mu.unsqueeze(1)
    start = offset[..., :-1, :]
    step = offset[..., 1:, :] - start

    d = torch.stack(((start * lon.unsqueeze(1)).sum(-1) / lon_sigma,
                     (start * lat.unsqueeze(1)).sum(-1) / lat_sigma), dim=-1)
    delta = torch.stack(((step * lon.unsqueeze(1)).sum(-1) / lon_sigma,
                         (step * lat.unsqueeze(1)).sum(-1) / lat_sigma), dim=-1)
    segment_fraction = (-(d * delta).sum(-1) / (delta.square().sum(-1) + 1e-6)).clamp(0, 1)
    min_dist_sq = (d + segment_fraction.unsqueeze(-1) * delta).square().sum(-1)
    response = _segment_means(amp).unsqueeze(1) * (-0.5 * min_dist_sq).exp()
    return response, segment_fraction, min_dist_sq


def _segment_means(values: torch.Tensor) -> torch.Tensor:
    return torch.cat((values[..., :1], (values[..., 1:] + values[..., :-1]) * 0.5), dim=-1)


def compute_dyn_halo_response(proposals_detached: torch.Tensor, R_dyn_live: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=proposals_detached.device.type, enabled=False):
        return _swept_segment_response(proposals_detached.detach(), R_dyn_live)[0].amax(dim=-1)


class SweptTubeRouter(nn.Module):
    def __init__(self, config: "DriveJEPAConfig") -> None:
        super().__init__()
        self.x_min, self.x_max = config.rz_bev_x_min, config.rz_bev_x_max
        self.y_min, self.y_max = config.rz_bev_y_min, config.rz_bev_y_max
        self.zone_active_thresh = config.rz_zone_active_thresh
        self.route_risk_thresh = config.rz_route_risk_thresh
        self.max_zones_per_traj = config.rz_max_zones_per_traj
        self.max_group_cap = config.rz_max_group_cap
        self.boundary_keep = config.rz_boundary_keep

    def _pack(self, proposals, phi_risk, route_mask):
        _, proposal_count, _ = route_mask.shape
        limit = min(proposal_count, self.max_group_cap)
        count = route_mask.sum(dim=1)
        positions = torch.arange(limit, device=proposals.device)
        valid = positions.view(1, 1, limit) < count.unsqueeze(-1)

        endpoint_x = proposals[..., -1, 0].masked_fill(~route_mask[..., 0], torch.inf)
        free_x_order = endpoint_x.argsort(dim=-1, stable=True)
        free_input_order = (~route_mask[..., 0]).long().argsort(dim=-1, stable=True)
        free_order = torch.where(count[:, :1] > limit, free_x_order, free_input_order)
        free_stride = positions.to(torch.float32) / max(limit - 1, 1)
        strided = ((count[:, :1] - 1) * free_stride).round().long()
        free_positions = torch.where(count[:, :1] > limit, strided, positions)
        free_idx = free_order.gather(1, free_positions)

        risk_phi = phi_risk.transpose(1, 2).masked_fill(~route_mask[..., 1:].transpose(1, 2), torch.inf)
        risk_order = risk_phi.argsort(dim=-1, stable=True)
        hard_neg = (count[:, 1:, None] > limit) & (positions >= min(self.boundary_keep, limit))
        risk_positions = torch.where(hard_neg, count[:, 1:, None] - limit + positions, positions)
        risk_idx = risk_order.gather(2, risk_positions)
        indices = torch.cat((free_idx.unsqueeze(1), risk_idx), dim=1).masked_fill(~valid, 0)
        hard_neg = torch.cat((torch.zeros_like(valid[:, :1]), hard_neg), dim=1)
        evaluated = torch.zeros_like(route_mask.transpose(1, 2), dtype=torch.long)
        evaluated = evaluated.scatter_add(2, indices, valid.long()).transpose(1, 2).bool()
        return indices, valid, hard_neg, evaluated

    @torch.no_grad()
    def forward(
        self,
        proposals: torch.Tensor,
        R_static: torch.Tensor,
        pi_static: torch.Tensor,
        R_dyn: torch.Tensor,
        pi_dyn: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.autocast(device_type=proposals.device.type, enabled=False):
            proposals = proposals.detach().float()
            x, y = proposals[..., :2].unbind(-1)
            grid_u = (y - self.y_min) / (self.y_max - self.y_min) * 2 - 1
            grid_v = (x - self.x_min) / (self.x_max - self.x_min) * 2 - 1
            sampled = F.grid_sample(
                R_static.detach().float(), torch.stack((grid_u, grid_v), dim=-1),
                mode="bilinear", padding_mode="border", align_corners=False,
            )
            pi_static = pi_static.detach().float()
            active_static = pi_static * (pi_static >= self.zone_active_thresh)
            phi_static = (sampled.amax(dim=-1) * active_static.unsqueeze(-1)).transpose(1, 2)

            response, segment_fraction, min_dist_sq = _swept_segment_response(proposals, R_dyn.detach())
            pi_dyn = pi_dyn.detach().float()
            active_dyn = pi_dyn * (pi_dyn >= self.zone_active_thresh)
            phi_dyn = response.amax(dim=-1) * active_dyn.unsqueeze(1)
            phi_risk = torch.cat((phi_static, phi_dyn), dim=-1)
            max_phi, max_zone = phi_risk.max(dim=-1)
            is_free = max_phi < self.route_risk_thresh
            primary_group = torch.where(is_free, 0, max_zone + 1)
            # Stable ties ensure the primary (first maximum) is routed too.
            top_indices = phi_risk.argsort(dim=-1, descending=True, stable=True)[..., :self.max_zones_per_traj]
            top_values = phi_risk.gather(-1, top_indices)
            route_zones = torch.zeros_like(phi_risk, dtype=torch.bool).scatter(
                -1, top_indices, (top_values >= self.route_risk_thresh) & ~is_free.unsqueeze(-1)
            )
            route_mask = torch.cat((is_free.unsqueeze(-1), route_zones), dim=-1)
            group_idx, valid, hard_neg, evaluated = self._pack(proposals, phi_risk, route_mask)

        return {
            "phi_static": phi_static,
            "phi_dyn": phi_dyn,
            "phi_risk": phi_risk,
            "phi_geom": (-0.5 * min_dist_sq.amin(dim=-1)).exp(),
            "s_star": segment_fraction,
            "route_mask": route_mask,
            "primary_group_idx": primary_group,
            "group_traj_idx": group_idx,
            "group_valid_mask": valid,
            "is_hard_neg_anchor": hard_neg,
            "evaluated_in_group": evaluated,
        }
