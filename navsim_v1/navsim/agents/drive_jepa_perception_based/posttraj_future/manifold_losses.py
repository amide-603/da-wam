"""Training-only losses of the manifold-delta world model (M2-B, distill)."""

from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F

SAFE_COLS = (0, 1, 3)  # NOC, DAC, TTC in [NOC, DAC, EP, TTC, comfort, final]


class CFDeltaLossOutput(NamedTuple):
    loss: torch.Tensor
    antisym_loss: torch.Tensor
    flip_rate: torch.Tensor  # detached
    pair_count: torch.Tensor  # detached


def cf_delta_alignment_loss(
    cf_pred: torch.Tensor,
    target_scores: torch.Tensor,
    anchor_targets: torch.Tensor,
    nearest_proposals: torch.Tensor,
    is_local_hard: torch.Tensor,
    *,
    safety_threshold: float = 0.95,
    safety_flip_weight: float = 3.0,
    beta: float = 0.1,
    cf_pred_reverse: Optional[torch.Tensor] = None,
) -> CFDeltaLossOutput:
    """Local-hard 6-dim outcome-difference alignment of the tangent probe.

    ``delta_s_gt = anchor_targets - target_scores[b, nearest]`` (``[B,A,6]``).
    Only local-hard pairs contribute; pairs whose NOC/DAC/TTC safety flips
    across ``safety_threshold`` are weighted by ``safety_flip_weight``.
    The loss is ``sum_w mean_c SmoothL1_beta / sum_w``.  The optional
    reverse probe is aligned to ``-delta_s_gt`` with the same weights.
    Without local-hard pairs the losses are graph-preserving zeros.
    """
    if cf_pred.ndim != 3 or cf_pred.shape[-1] != 6:
        raise ValueError("cf_pred must be [B,A,6]")
    if tuple(anchor_targets.shape) != tuple(cf_pred.shape):
        raise ValueError("anchor_targets must match cf_pred")
    if tuple(nearest_proposals.shape) != tuple(cf_pred.shape[:2]):
        raise ValueError("nearest_proposals must be [B,A]")
    if safety_flip_weight < 1.0:
        raise ValueError("safety_flip_weight must be >= 1")
    pred = cf_pred.float()
    batch_index = torch.arange(pred.shape[0], device=pred.device)[:, None]
    reference = target_scores.detach().float()[
        batch_index, nearest_proposals.to(device=pred.device, dtype=torch.long)
    ]
    anchor = anchor_targets.detach().float().to(pred.device)
    delta_gt = anchor - reference
    safe_cols = list(SAFE_COLS)
    flip = (
        (anchor[..., safe_cols] >= safety_threshold)
        != (reference[..., safe_cols] >= safety_threshold)
    ).any(dim=-1)
    mask = is_local_hard.to(device=pred.device, dtype=torch.bool)
    weight = torch.where(
        flip,
        pred.new_full((), float(safety_flip_weight)),
        pred.new_ones(()),
    ) * mask.float()
    normalizer = weight.sum().clamp_min(1.0)

    per_pair = F.smooth_l1_loss(
        pred, delta_gt, reduction="none", beta=beta
    ).mean(dim=-1)
    loss = (per_pair * weight).sum() / normalizer
    if cf_pred_reverse is not None:
        reverse = cf_pred_reverse.float()
        per_pair_reverse = F.smooth_l1_loss(
            reverse, -delta_gt, reduction="none", beta=beta
        ).mean(dim=-1)
        antisym_loss = (per_pair_reverse * weight).sum() / normalizer
    else:
        antisym_loss = pred.sum() * 0.0
    pair_count = mask.sum()
    flip_rate = (flip & mask).sum().float() / pair_count.clamp_min(1).float()
    return CFDeltaLossOutput(
        loss=loss,
        antisym_loss=antisym_loss,
        flip_rate=flip_rate.detach(),
        pair_count=pair_count.float().detach(),
    )


def manifold_distill_loss(
    z_prop: torch.Tensor,
    teacher_tokens: torch.Tensor,
    is_medoid: torch.Tensor,
) -> torch.Tensor:
    """LayerNorm-L1 between manifold latents and the full base decoder.

    ``z_prop``/``teacher_tokens`` are ``[B,P,T,D]``; medoid rows (exact by
    construction) are excluded and the teacher is detached.
    """
    if tuple(z_prop.shape) != tuple(teacher_tokens.shape):
        raise ValueError("z_prop and teacher_tokens must have the same shape")
    dim = z_prop.shape[-1]
    student = F.layer_norm(z_prop.float(), (dim,))
    teacher = F.layer_norm(teacher_tokens.detach().float(), (dim,))
    per_row = (student - teacher).abs().mean(dim=(-1, -2))
    keep = (~is_medoid.to(device=z_prop.device, dtype=torch.bool)).float()
    return (per_row * keep).sum() / keep.sum().clamp_min(1.0)
