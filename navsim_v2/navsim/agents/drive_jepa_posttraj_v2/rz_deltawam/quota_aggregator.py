from typing import TYPE_CHECKING, Dict

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    from ..drive_jepa_config import DriveJEPAConfig


class QuotaAndLatentAggregator(nn.Module):
    def __init__(self, config: "DriveJEPAConfig") -> None:
        super().__init__()
        self.beta = config.rz_softmin_beta
        self.veto_power = config.rz_veto_power
        self.score_floor = config.rz_pass_score_thresh
        self.survival_ratio = config.rz_max_zone_survival_ratio
        self.budget = config.rz_stage2_budget
        self.boundary_keep = config.rz_boundary_keep

    def _fuse(self, z_full, z_base, delta_xy_norm, scores, group_idx, valid, primary):
        batch, groups, slots, time_count, dim = z_full.shape
        candidates = primary.shape[1]
        flat_idx = group_idx.reshape(batch, groups * slots)
        unnorm_w = (-self.beta * (scores.detach().float() - 0.5)).exp() * valid
        flat_w = unnorm_w.flatten(1)
        denom = flat_w.new_zeros(batch, candidates).scatter_add(1, flat_idx, flat_w)
        evaluated = denom > 0
        weighted_latents = z_full.float().flatten(3) * unnorm_w.unsqueeze(-1)
        num = denom.new_zeros(batch, candidates, time_count * dim).scatter_add(
            1, flat_idx.unsqueeze(-1).expand(-1, -1, time_count * dim), weighted_latents.flatten(1, 2)
        )
        fused = (num / denom.unsqueeze(-1).clamp_min(1e-8)).reshape(batch, candidates, time_count, dim)
        fallback = z_base.gather(1, primary[..., None, None].expand(-1, -1, time_count, dim))
        z_bar = torch.where(evaluated[..., None, None], fused.to(fallback.dtype), fallback)
        num_delta = denom.new_zeros(batch, candidates).scatter_add(
            1, flat_idx, (delta_xy_norm * unnorm_w).flatten(1)
        )
        return z_bar, evaluated, num_delta / denom.clamp_min(1e-8)

    def _select(self, group_idx, base_eligible, non_hard_neg, slot_rank, bottleneck):
        """Allocate capped bucket quotas and deterministically deduplicate."""
        batch, candidates = bottleneck.shape
        budget = min(candidates, self.budget)
        # Transfer compact ranking data once, rather than synchronizing each group.
        metadata = torch.stack((group_idx, base_eligible, non_hard_neg), dim=-1).cpu().numpy()
        ranking = slot_rank.float().cpu().numpy()
        bottleneck_np = bottleneck.float().cpu().numpy()
        finalists = []
        for b in range(batch):
            indices = metadata[b, ..., 0]
            eligible = metadata[b, ..., 1].astype(bool)
            cap = eligible.sum(axis=1)
            cap[1:] = np.minimum(
                cap[1:], np.ceil(self.survival_ratio * metadata[b, 1:, :, 2].sum(axis=1)).astype(int)
            )
            assigned = min(budget, cap.sum())
            quotas = (assigned * cap // max(cap.sum(), 1)).astype(int)
            for _ in range(assigned - quotas.sum()):
                group = np.argmax(np.where(quotas < cap, cap - quotas, -1))
                quotas[group] += 1

            selected = []
            for group, quota in enumerate(quotas):
                slots = np.flatnonzero(eligible[group])
                order = np.argsort(-ranking[b, group, slots], kind="stable")[:quota]
                selected.extend(indices[group, slots[order]].tolist())

            selected = sorted(set(selected), key=lambda i: (-bottleneck_np[b, i], i))
            remaining = np.ones(candidates, dtype=bool)
            remaining[selected] = False
            fallback = np.argsort(-bottleneck_np[b], kind="stable")
            selected.extend(fallback[remaining[fallback]][:budget - len(selected)].tolist())
            finalists.append(selected)
        return torch.tensor(finalists, device=group_idx.device, dtype=torch.long)

    def forward(
        self, z_full: torch.Tensor, z_base: torch.Tensor, delta_xy_norm: torch.Tensor,
        stage1_logits: torch.Tensor, s_stage1_raw: torch.Tensor, phi_risk: torch.Tensor,
        route_mask: torch.Tensor, primary_group_idx: torch.Tensor, group_traj_idx: torch.Tensor,
        group_valid_mask: torch.Tensor, is_hard_neg_anchor: torch.Tensor,
        evaluated_in_group: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        z_bar, evaluated, delta_eff = self._fuse(
            z_full, z_base, delta_xy_norm, s_stage1_raw, group_traj_idx, group_valid_mask, primary_group_idx
        )
        batch, groups, slots = group_traj_idx.shape
        count = primary_group_idx.shape[1]
        raw_probs = s_stage1_raw.float()
        eval_probs = raw_probs.new_zeros(batch, groups, count).scatter_add(
            2, group_traj_idx, raw_probs * group_valid_mask
        )
        logits = stage1_logits[..., 5].float()
        eval_logits = logits.new_zeros(batch, groups, count).scatter_add(
            2, group_traj_idx, logits * group_valid_mask
        )
        zone_mask = route_mask[..., 1:]
        risk_eval = evaluated_in_group[..., 1:]
        risk_probs = raw_probs[:, 1:].detach()
        risk_valid = group_valid_mask[:, 1:]
        cutoff_start = max(0, self.boundary_keep - 8)
        if slots >= self.boundary_keep > 0:
            cutoff = risk_probs[..., cutoff_start:self.boundary_keep]
            cutoff_mask = risk_valid[..., cutoff_start:self.boundary_keep]
            cutoff = (cutoff * cutoff_mask).sum(dim=-1)
            cutoff = cutoff / cutoff_mask.sum(dim=-1).clamp_min(1)
        else:
            cutoff = (risk_probs * risk_valid).sum(dim=-1) / risk_valid.sum(dim=-1).clamp_min(1)
        geo_decay = (1 - phi_risk.float()).clamp(0, 1).pow(1.5)
        overflow = torch.minimum(cutoff.unsqueeze(1), geo_decay)
        full_risk_scores = torch.where(
            zone_mask, torch.where(risk_eval, eval_probs[:, 1:].transpose(1, 2), overflow), 1.0
        )
        min_prob = full_risk_scores.amin(dim=-1)
        veto = (full_risk_scores * min_prob.unsqueeze(-1).clamp_min(1e-6)).clamp_min(1e-12)
        veto = veto.pow(self.veto_power)

        logits_risk = eval_logits[:, 1:].sum(dim=1)
        risk_eval_count = risk_eval.sum(dim=-1)
        risk_utility = torch.where(
            risk_eval_count > 0,
            logits_risk / risk_eval_count.clamp_min(1),
            torch.logit(min_prob.clamp(1e-4, 1 - 1e-4)),
        )
        free_eval = evaluated_in_group[..., 0]
        utility = torch.where(route_mask[..., 0], torch.where(free_eval, eval_logits[:, 0], -2.0), risk_utility)
        bottleneck = torch.where(route_mask[..., 0], torch.where(free_eval, eval_probs[:, 0], 0.25), min_prob)

        with torch.no_grad():
            non_hard_neg = group_valid_mask & ~is_hard_neg_anchor
            veto_slots = veto.transpose(1, 2).gather(2, group_traj_idx[:, 1:])
            min_slots = min_prob.unsqueeze(1).expand(-1, groups - 1, -1).gather(2, group_traj_idx[:, 1:])
            slot_scores = torch.cat((raw_probs[:, :1], veto_slots), dim=1)
            eligible_free = group_valid_mask[:, :1] & (raw_probs[:, :1] >= self.score_floor)
            eligible_risk = non_hard_neg[:, 1:] & (veto_slots >= self.score_floor) & (min_slots >= self.score_floor)
            eligible = torch.cat((eligible_free, eligible_risk), dim=1)
            elite_idx = self._select(group_traj_idx, eligible, non_hard_neg, slot_scores, bottleneck)

        return {
            "z_bar_all": z_bar,
            "evaluated_mask": evaluated,
            "delta_eff": delta_eff,
            "S_full_risk": full_risk_scores,
            "s_min": min_prob,
            "s_tilde": veto,
            "stage1_utility_logit": utility,
            "stage1_bottleneck": bottleneck,
            "elite_idx": elite_idx,
            "elite_s1_logit": utility.gather(1, elite_idx),
            "elite_s1_min_prob": bottleneck.gather(1, elite_idx),
        }
