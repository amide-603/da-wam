from typing import Dict

import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from ..score_module.posttraj_safety_hard import safety_hard_loss
from .swept_router import compute_dyn_halo_response


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.expand_as(values)
    return (values * weights).sum() / weights.sum().clamp_min(1)


def static_zone_loss(decoded: Dict[str, torch.Tensor], gt_static_risk: torch.Tensor) -> torch.Tensor:
    logits = decoded["logit_static_grid"].float()
    target = gt_static_risk.float()
    prob = logits.sigmoid()
    p_t = prob * target + (1 - prob) * (1 - target)
    grid_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    active = (target.amax(dim=(-1, -2)) > 0.5).float()
    return ((1 - p_t).square() * grid_bce).mean() + F.binary_cross_entropy_with_logits(
        decoded["logit_pi_static"].float(), active
    )


def dynamic_zone_loss(
    decoded: Dict[str, torch.Tensor], gt_tubes: torch.Tensor, gt_valid: torch.Tensor
) -> torch.Tensor:
    tubes = decoded["R_dyn"].float()
    logits = decoded["logit_pi_dyn"].float()
    with torch.no_grad():
        l1 = (tubes[:, :, None, :, :2] - gt_tubes[:, None, :, :, :2]).abs().sum(-1).mean(-1)
        assignments = (-decoded["pi_dyn"].float().unsqueeze(-1) + 0.15 * l1).cpu().numpy()
        valid_tracks = gt_valid.cpu().numpy()
        presence = torch.zeros_like(logits)
        match_batch, match_slot, match_track = [], [], []
        for batch_idx, (cost, valid) in enumerate(zip(assignments, valid_tracks)):
            candidate_tracks = valid.nonzero()[0]
            slots, indices = linear_sum_assignment(cost[:, candidate_tracks])
            match_batch.extend([batch_idx] * len(slots))
            match_slot.extend(slots.tolist())
            match_track.extend(candidate_tracks[indices].tolist())
        batch = torch.as_tensor(match_batch, device=tubes.device, dtype=torch.long)
        slot = torch.as_tensor(match_slot, device=tubes.device, dtype=torch.long)
        track = torch.as_tensor(match_track, device=tubes.device, dtype=torch.long)
        presence[batch, slot] = 1.0

    pred = tubes[batch, slot]
    target = gt_tubes[batch, track].float()
    pose_loss = F.smooth_l1_loss(pred[..., :2], target[..., :2], reduction="sum")
    yaw = torch.stack((pred[..., 2].sin(), pred[..., 2].cos()), dim=-1)
    yaw_target = torch.stack((target[..., 2].sin(), target[..., 2].cos()), dim=-1)
    yaw_loss = F.smooth_l1_loss(yaw, yaw_target, reduction="sum")
    return F.binary_cross_entropy_with_logits(logits, presence) + (
        (pose_loss + yaw_loss) / max(1, len(match_slot) * tubes.shape[-2] * 2)
    )


def dynamic_halo_loss(
    proposals: torch.Tensor, tubes: torch.Tensor, target_scores: torch.Tensor, expert_idx: torch.Tensor
) -> torch.Tensor:
    max_response = compute_dyn_halo_response(proposals.detach(), tubes).amax(dim=-1)
    unsafe = (target_scores[..., 0] < 0.5) | (target_scores[..., 3] < 0.5)
    safe = (target_scores[..., 0] >= 0.95) & (target_scores[..., 1] >= 0.95) & (target_scores[..., 3] >= 0.95)
    safe_expert = safe.gather(1, expert_idx[:, None])
    expert_response = max_response.gather(1, expert_idx[:, None])
    return _masked_mean(F.relu(0.70 - max_response), unsafe) + _masked_mean(
        F.relu(expert_response - 0.20), safe_expert
    )


def specialist_stage1_loss(
    stage1_logits: torch.Tensor, target_scores: torch.Tensor, group_idx: torch.Tensor,
    group_valid: torch.Tensor, rank_weight: float,
) -> torch.Tensor:
    logits = stage1_logits.float()
    batch = torch.arange(target_scores.shape[0], device=target_scores.device)
    scores = target_scores[batch[:, None, None], group_idx].detach().float()
    survival = torch.cat((scores[:, :1, :, 5], scores[:, 1:3, :, 1],
                          scores[:, 3:, :, 0] * scores[:, 3:, :, 3]), dim=1)
    survival_bce = F.binary_cross_entropy_with_logits(logits[..., 5], survival, reduction="none")
    metric_visibility = torch.tensor(
        [[True, True, True, True, True], [False, True, False, False, True],
         [True, False, False, True, True]], device=logits.device
    )
    groups = torch.arange(logits.shape[1], device=logits.device)
    zone_type = (groups > 0).long() + (groups > 2).long()
    visible = metric_visibility[zone_type][None, :, None, :] & group_valid.unsqueeze(-1)
    metric_bce = F.binary_cross_entropy_with_logits(logits[..., :5], scores[..., :5], reduction="none")

    safe = (survival >= 0.95) & group_valid
    unsafe = (survival < 0.50) & group_valid
    pairs = safe.unsqueeze(-1) & unsafe.unsqueeze(-2)
    prob = logits[..., 5].sigmoid()
    rank = F.relu(0.05 - (prob.unsqueeze(-1) - prob.unsqueeze(-2)))
    return (
        _masked_mean(survival_bce, group_valid)
        + 0.25 * _masked_mean(metric_bce, visible)
        + rank_weight * _masked_mean(rank, pairs)
    )


def finalist_stage2_loss(elite_logits: torch.Tensor, target_scores: torch.Tensor, elite_idx: torch.Tensor):
    elite_targets = target_scores.gather(1, elite_idx.unsqueeze(-1).expand_as(elite_logits)).detach().float()
    sub_score = F.binary_cross_entropy_with_logits(elite_logits[..., :5].float(), elite_targets[..., :5])
    safety = safety_hard_loss(elite_logits, elite_targets,
                              safety_threshold=0.95, unsafe_final_weight=4.0, topk=8, margin=0.05)
    return 0.5 * sub_score + safety.weighted_final_loss + safety.rank_loss, sub_score, safety
