"""Inference-only tangent-space local refinement of the hybrid pool (M3-B).

Upstream state (scene, backbone, refiner, z_base, ...) is frozen: only the
per-candidate offset ``delta_xy_yaw [B,M,T,3]`` is optimized ("grad") or
enumerated ("fanout").  A refined candidate replaces its own pool slot only
through a monotone safety gate, so ``trajectory == pool[argmax(pdm)]`` holds.
"""

import math
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F

from .manifold_geometry import gather_rows

SAFE_COLS = (0, 1, 3)
ScoreFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
_DIAGONAL = 1.0 / math.sqrt(2.0)
# (longitudinal, lateral) unit directions in each pose's heading frame.
FANOUT_DIRECTIONS = (
    (1.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, -1.0),
    (_DIAGONAL, _DIAGONAL),
    (_DIAGONAL, -_DIAGONAL),
    (-_DIAGONAL, _DIAGONAL),
    (-_DIAGONAL, -_DIAGONAL),
)


class RefineConfig(NamedTuple):
    mode: str = "none"
    topk: int = 4
    steps: int = 2
    lr: float = 0.08
    max_shift_m: float = 0.6
    max_yaw_rad: float = 0.15
    tr_weight: float = 0.5
    jerk_weight: float = 0.2
    safety_weight: float = 2.0
    safety_threshold: float = 0.95
    safety_tol: float = 0.01
    min_gain: float = 0.0

    @classmethod
    def from_model_config(cls, config) -> "RefineConfig":
        defaults = cls()
        return cls(
            mode=str(getattr(config, "posttraj_tangent_refine_mode", defaults.mode)),
            topk=int(getattr(config, "posttraj_tangent_refine_topk", defaults.topk)),
            steps=int(getattr(config, "posttraj_tangent_refine_steps", defaults.steps)),
            lr=float(getattr(config, "posttraj_tangent_refine_lr", defaults.lr)),
            max_shift_m=float(
                getattr(config, "posttraj_tangent_refine_max_shift_m", defaults.max_shift_m)
            ),
            max_yaw_rad=float(
                getattr(config, "posttraj_tangent_refine_max_yaw_rad", defaults.max_yaw_rad)
            ),
            tr_weight=float(
                getattr(config, "posttraj_tangent_refine_tr_weight", defaults.tr_weight)
            ),
            jerk_weight=float(
                getattr(config, "posttraj_tangent_refine_jerk_weight", defaults.jerk_weight)
            ),
            safety_weight=float(
                getattr(config, "posttraj_tangent_refine_safety_weight", defaults.safety_weight)
            ),
            safety_threshold=float(
                getattr(config, "posttraj_safety_threshold", defaults.safety_threshold)
            ),
            safety_tol=float(
                getattr(config, "posttraj_tangent_refine_safety_tol", defaults.safety_tol)
            ),
            min_gain=float(
                getattr(config, "posttraj_tangent_refine_min_gain", defaults.min_gain)
            ),
        )


class RefineResult(NamedTuple):
    trajectories: torch.Tensor  # [B,Np,T,3] pool with accepted slots replaced
    logits: torch.Tensor  # [B,Np,6]
    pdm_score: torch.Tensor  # [B,Np]
    accepted: torch.Tensor  # [B] bool
    slot: torch.Tensor  # [B] int64 pool slot, -1 if not accepted
    gain: torch.Tensor  # [B] new best final - old best final (0 if rejected)
    delta: torch.Tensor  # [B,T,3] applied offset (zeros if rejected)


def refine_objective(
    logits: torch.Tensor, delta: torch.Tensor, cfg: RefineConfig
) -> torch.Tensor:
    """``l_final - l_safe*sum ReLU(thr - sigma(l_c)) - l_tr*|d|^2 - l_jerk*|D2 d|^2``."""
    logits = logits.float()
    delta = delta.float()
    final = logits[..., 5]
    safety_prob = torch.sigmoid(logits[..., list(SAFE_COLS)])
    safety = F.relu(cfg.safety_threshold - safety_prob).sum(dim=-1)
    trust = delta.pow(2).sum(dim=(-1, -2))
    padded = torch.cat(
        [delta.new_zeros(delta.shape[:-2] + (1, delta.shape[-1])), delta],
        dim=-2,
    )
    second = padded[..., 2:, :] - 2.0 * padded[..., 1:-1, :] + padded[..., :-2, :]
    jerk = second.pow(2).sum(dim=(-1, -2))
    return (
        final
        - cfg.safety_weight * safety
        - cfg.tr_weight * trust
        - cfg.jerk_weight * jerk
    )


def fanout_offsets(ref_traj: torch.Tensor, amplitude: float) -> torch.Tensor:
    """Eight smooth local offsets per candidate -> ``[B,M,8,T,3]`` (yaw unchanged).

    Directions are expressed in each pose's heading frame; the temporal
    profile is the smoothstep ``3u^2 - 2u^3`` with ``u = t / T``.
    """
    ref = ref_traj.float()
    time_count = ref.shape[-2]
    u = torch.arange(1, time_count + 1, device=ref.device, dtype=ref.dtype) / time_count
    profile = 3.0 * u.pow(2) - 2.0 * u.pow(3)
    psi = ref[..., 2]
    longitudinal = torch.stack([torch.cos(psi), torch.sin(psi)], dim=-1)
    lateral = torch.stack([-torch.sin(psi), torch.cos(psi)], dim=-1)
    directions = ref.new_tensor(FANOUT_DIRECTIONS)  # [8,2]
    xy = (
        directions[:, 0][None, None, :, None, None] * longitudinal[:, :, None]
        + directions[:, 1][None, None, :, None, None] * lateral[:, :, None]
    ) * (float(amplitude) * profile)[None, None, None, :, None]
    return torch.cat([xy, xy.new_zeros(xy.shape[:-1] + (1,))], dim=-1)


def _project(delta: torch.Tensor, cfg: RefineConfig) -> torch.Tensor:
    xy = delta[..., :2].clamp(-cfg.max_shift_m, cfg.max_shift_m)
    yaw = delta[..., 2:].clamp(-cfg.max_yaw_rad, cfg.max_yaw_rad)
    return torch.cat([xy, yaw], dim=-1)


def _min_safety(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits[..., list(SAFE_COLS)].float()).amin(dim=-1)


def refine_pool(
    score_fn: ScoreFn,
    pool_traj: torch.Tensor,
    pool_logits: torch.Tensor,
    pool_pdm: torch.Tensor,
    pool_ref_idx: torch.Tensor,
    cfg: RefineConfig,
) -> RefineResult:
    """Refine the Top-M pool candidates and gate the replacement.

    ``score_fn(traj [B,M,T,3] fp32, ref_idx [B,M]) -> logits [B,M,6]`` must
    be the same anchor-path scorer that produced ``pool_logits`` for anchors
    (pure-residual: it reproduces every pool score at zero offset).
    """
    if cfg.mode not in ("grad", "fanout"):
        raise ValueError(f"unsupported refine mode: {cfg.mode}")
    batch_size, pool_count, time_count, _ = pool_traj.shape
    topk = min(int(cfg.topk), pool_count)
    order = torch.sort(
        pool_pdm.float(), dim=1, descending=True, stable=True
    ).indices[:, :topk]
    base_traj = gather_rows(pool_traj, order).float().detach()
    ref_idx = pool_ref_idx.gather(1, order)
    best_final = pool_pdm.float().amax(dim=1)
    best_slot = order[:, 0]
    best_min_safety = _min_safety(
        gather_rows(pool_logits, best_slot[:, None])[:, 0]
    )

    if cfg.mode == "grad":
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "gradient refinement needs torch.no_grad(), not inference_mode"
            )
        delta = torch.zeros_like(base_traj)
        yaw_lr = cfg.lr * (cfg.max_yaw_rad / cfg.max_shift_m)
        for _ in range(int(cfg.steps)):
            with torch.enable_grad():
                offset = delta.detach().requires_grad_(True)
                logits = score_fn(base_traj + offset, ref_idx)
                objective = refine_objective(logits, offset, cfg)
                (gradient,) = torch.autograd.grad(objective.sum(), offset)
            gradient = gradient.detach().float()
            grad_xy = gradient[..., :2]
            grad_yaw = gradient[..., 2:]
            rms_xy = grad_xy.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt()
            rms_yaw = grad_yaw.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt()
            step = torch.cat(
                [
                    cfg.lr * grad_xy / (rms_xy + 1e-6),
                    yaw_lr * grad_yaw / (rms_yaw + 1e-6),
                ],
                dim=-1,
            )
            delta = _project(delta + step, cfg).detach()
        with torch.no_grad():
            candidate_logits = score_fn(base_traj + delta, ref_idx).float()
        candidate_delta = delta
    else:
        amplitude = min(cfg.max_shift_m, cfg.steps * cfg.lr)
        offsets = _project(fanout_offsets(base_traj, amplitude), cfg)
        directions = offsets.shape[2]
        candidates = (base_traj[:, :, None] + offsets).reshape(
            batch_size, topk * directions, time_count, 3
        )
        refs = ref_idx[:, :, None].expand(batch_size, topk, directions).reshape(
            batch_size, topk * directions
        )
        with torch.no_grad():
            logits = score_fn(candidates, refs).float().reshape(
                batch_size, topk, directions, -1
            )
        objective = refine_objective(logits, offsets, cfg)
        # Rank directions by J among those that already pass the shared gate
        # below.  Otherwise the safety barrier can pick a direction that
        # trades away `final` and gets rejected, while a direction that
        # would pass is dropped.  With no passing direction, the plain J-best
        # is kept and the gate then rejects it.
        passes = (torch.sigmoid(logits[..., 5]) > best_final[:, None, None]) & (
            _min_safety(logits) >= best_min_safety[:, None, None] - cfg.safety_tol
        )
        ranked = torch.where(
            passes.any(dim=-1, keepdim=True),
            objective.masked_fill(~passes, float("-inf")),
            objective,
        )
        best_direction = ranked.argmax(dim=-1)
        candidate_logits = logits.gather(
            2,
            best_direction[..., None, None].expand(
                batch_size, topk, 1, logits.shape[-1]
            ),
        )[:, :, 0]
        candidate_delta = offsets.gather(
            2,
            best_direction[..., None, None, None].expand(
                batch_size, topk, 1, time_count, 3
            ),
        )[:, :, 0]

    candidate_final = torch.sigmoid(candidate_logits[..., 5])
    eligible = (candidate_final > best_final[:, None] + cfg.min_gain) & (
        _min_safety(candidate_logits) >= best_min_safety[:, None] - cfg.safety_tol
    )
    choice = candidate_final.masked_fill(~eligible, float("-inf")).argmax(dim=-1)
    accepted = eligible.any(dim=-1)
    chosen_slot = order.gather(1, choice[:, None])[:, 0]
    chosen_traj = gather_rows(base_traj + candidate_delta, choice[:, None])[:, 0]
    chosen_logits = gather_rows(candidate_logits, choice[:, None])[:, 0]
    chosen_delta = gather_rows(candidate_delta, choice[:, None])[:, 0]

    trajectories = pool_traj.clone()
    logits_out = pool_logits.clone()
    pdm_out = pool_pdm.clone()
    rows = torch.nonzero(accepted, as_tuple=False)[:, 0]
    if rows.numel():
        slots = chosen_slot[rows]
        trajectories[rows, slots] = chosen_traj[rows].to(trajectories.dtype)
        new_logits = chosen_logits[rows].to(logits_out.dtype)
        logits_out[rows, slots] = new_logits
        pdm_out[rows, slots] = torch.sigmoid(new_logits)[..., -1].to(pdm_out.dtype)
    gain = torch.where(
        accepted,
        candidate_final.gather(1, choice[:, None])[:, 0] - best_final,
        torch.zeros_like(best_final),
    )
    return RefineResult(
        trajectories=trajectories,
        logits=logits_out,
        pdm_score=pdm_out,
        accepted=accepted,
        slot=torch.where(accepted, chosen_slot, torch.full_like(chosen_slot, -1)),
        gain=gain,
        delta=torch.where(
            accepted[:, None, None], chosen_delta, torch.zeros_like(chosen_delta)
        ),
    )
