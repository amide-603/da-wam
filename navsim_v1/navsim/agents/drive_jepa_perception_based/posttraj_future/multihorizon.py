"""Mean, time-conditioned EMA supervision with an unchanged inference scorer."""
from typing import List, NamedTuple, Sequence

import torch
import torch.nn.functional as F
from .manifold_geometry import (
    fp32_region,
    gather_rows,
    pairwise_trajectory_distance,
)
from .target_pair import build_current_future_pair

_VALID_OFFSETS = ((1,), (1, 2), (1, 2, 3), (1, 2, 3, 4))


def _manifold_enabled(model) -> bool:
    config = getattr(model, "_config", None)
    return bool(getattr(config, "posttraj_manifold_delta_enabled", False))


def _prepare_future_frame(model, frame, device):
    frame = frame.to(device)
    if frame.dtype == torch.uint8:
        frame = frame.float().div(255.0)
    elif not frame.is_floating_point():
        frame = frame.float()
    return model.transform(frame)


def encode_multihorizon_targets(model, pred, future_cameras, offsets) -> List[torch.Tensor]:
    """Encode the EMA future targets once; one ``[B,D,16,32]`` map per offset.

    The frame chaining (``[t, t+0.5]``, then ``[t+0.5, t+1.0]``, ...) is
    identical to ``multihorizon_loss``, so passing the result back through
    ``encoded_targets`` reproduces the legacy loss exactly.
    """
    offsets = tuple(offsets)
    if offsets not in _VALID_OFFSETS:
        raise ValueError("expected contiguous future offsets 1..H, H<=4")
    if future_cameras.shape[1] != len(offsets):
        raise ValueError("camera count does not match requested offsets")
    previous = pred["future_target_current_frame"]
    targets = []
    for j, _ in enumerate(offsets):
        frame = _prepare_future_frame(model, future_cameras[:, j], previous.device)
        with torch.no_grad():
            target = model.encode_future_target(build_current_future_pair(previous, frame))
        targets.append(target)
        previous = frame
    return targets


def multihorizon_loss(model, pred, proposals, target_trajectory, future_cameras,
                      offsets, normalize=True, encoded_targets=None):
    offsets = tuple(offsets)
    if offsets not in _VALID_OFFSETS:
        raise ValueError("expected contiguous future offsets 1..H, H<=4")
    if encoded_targets is None:
        if future_cameras.shape[1] != len(offsets):
            raise ValueError("camera count does not match requested offsets")
    elif len(encoded_targets) != len(offsets):
        raise ValueError("encoded target count does not match requested offsets")
    previous = pred["future_target_current_frame"]
    losses = []
    full_candidate_latents = pred.get("candidate_full_latents")
    if (
        full_candidate_latents is not None
        and offsets != (1,)
        and not _manifold_enabled(model)
    ):
        raise ValueError(
            "full-candidate latent supervision requires offsets=(1,)"
        )
    for j, offset in enumerate(offsets):
        if encoded_targets is None:
            frame = future_cameras[:, j].to(proposals.device)
            if frame.dtype == torch.uint8:
                frame = frame.float().div(255.0)
            elif not frame.is_floating_point():
                frame = frame.float()
            frame = model.transform(frame)
            with torch.no_grad():
                target = model.encode_future_target(build_current_future_pair(previous, frame))
        else:
            target = encoded_targets[j]
        if full_candidate_latents is None:
            predicted, index, distance = model.predict_matched_future_latent(
                pred["future_scene_map"], pred["candidate_future_tokens"],
                proposals, target_trajectory, horizon_offset=offset)
        else:
            index, distance = model._future_predictor.match_proposals(
                proposals, target_trajectory
            )
            batch_index = torch.arange(
                proposals.shape[0], device=proposals.device
            )
            if offset == 1:
                predicted = full_candidate_latents[batch_index, index]
            else:
                # Manifold full-candidate mode: the scorer consumes offset-1
                # maps only; later windows are decoded for the matched
                # candidate alone.
                matched_tokens = pred["candidate_future_tokens"][batch_index, index]
                predicted = model._future_predictor.decode_all_latents(
                    pred["future_scene_map"], matched_tokens[:, None],
                    horizon_offset=offset,
                )[:, 0]
        if normalize:
            channels = predicted.shape[1]
            predicted = F.layer_norm(predicted.permute(0, 2, 3, 1), (channels,)).permute(0, 3, 1, 2)
            target = F.layer_norm(target.permute(0, 2, 3, 1), (channels,)).permute(0, 3, 1, 2)
        losses.append(F.l1_loss(predicted, target.detach()))
        if encoded_targets is None:
            previous = frame
    # Fixed total weight in the caller, independent of horizon count.
    return torch.stack(losses).mean(), index, distance, losses


# ----------------------------------------------------------------------
# M2-A: bi-anchor path-independent JEPA supervision.
# ----------------------------------------------------------------------
class BiAnchorPair(NamedTuple):
    traj: torch.Tensor  # [B,2,T,3] fp32 (a1, a2)
    q_index: torch.Tensor  # [B,2] int64 proposal whose native q is borrowed
    is_synthetic: torch.Tensor  # [B,2] bool
    radius: torch.Tensor  # [B,2] fp32 mean XY distance to the expert
    opposite: torch.Tensor  # [B] bool, a1 and a2 on opposite lateral sides


class BiAnchorLossOutput(NamedTuple):
    jepa_loss: torch.Tensor
    path_loss: torch.Tensor
    horizon_losses: List[torch.Tensor]
    radius: torch.Tensor  # [2] batch mean (detached)
    synthetic_rate: torch.Tensor
    opposite_rate: torch.Tensor


@torch.no_grad()
def select_bi_anchor_pair(
    proposals: torch.Tensor,
    target_trajectory: torch.Tensor,
    r1: Sequence[float] = (0.2, 1.0),
    r2: Sequence[float] = (1.0, 2.5),
    yaw_weight: float = 0.5,
) -> BiAnchorPair:
    """Deterministically pick two base points around the expert ``a*``.

    a1/a2 are proposals with mean XY distance in ``r1``/``r2`` (opposite
    lateral sides preferred, then closest to each band centre).  A missing
    base point is synthesized by translating ``a*`` along its local left
    normal by the band centre, on the side opposite to the other base point.
    """
    if proposals.ndim != 4 or target_trajectory.ndim != 3:
        raise ValueError("expected proposals [B,P,T,3] and target [B,T,3]")
    r1_min, r1_max = float(r1[0]), float(r1[1])
    r2_min, r2_max = float(r2[0]), float(r2[1])
    with fp32_region(proposals):
        props = proposals.detach().float()
        target = target_trajectory.detach().to(props.device).float()
        batch_size, count = props.shape[:2]
        device = props.device
        offset_xy = props[..., :2] - target[:, None, :, :2]
        distance = torch.linalg.vector_norm(offset_xy, dim=-1).mean(dim=-1)
        psi = target[..., 2]
        sin_psi, cos_psi = torch.sin(psi), torch.cos(psi)
        lateral = (
            -sin_psi[:, None] * offset_xy[..., 0]
            + cos_psi[:, None] * offset_xy[..., 1]
        ).mean(dim=-1)
        side = torch.where(
            lateral >= 0, torch.ones_like(lateral), -torch.ones_like(lateral)
        )
        in1 = (distance >= r1_min) & (distance <= r1_max)
        in2 = (distance >= r2_min) & (distance <= r2_max)
        centre1 = 0.5 * (r1_min + r1_max)
        centre2 = 0.5 * (r2_min + r2_max)

        score = (
            10.0 * (side[:, :, None] != side[:, None, :]).float()
            - (distance - centre1).abs()[:, :, None]
            - (distance - centre2).abs()[:, None, :]
        )
        eye = torch.eye(count, dtype=torch.bool, device=device)
        valid = in1[:, :, None] & in2[:, None, :] & ~eye
        flat = score.masked_fill(~valid, float("-inf")).reshape(batch_size, -1)
        best = flat.argmax(dim=-1)
        has_pair = valid.reshape(batch_size, -1).any(dim=-1)
        pair_i = torch.div(best, count, rounding_mode="floor")
        pair_j = best % count

        single1 = (distance - centre1).abs().masked_fill(~in1, float("inf")).argmin(-1)
        single2 = (distance - centre2).abs().masked_fill(~in2, float("inf")).argmin(-1)
        has1 = in1.any(dim=-1)
        has2 = in2.any(dim=-1)
        use_real1 = has_pair | has1
        use_real2 = has_pair | (~has1 & has2)
        index1 = torch.where(has_pair, pair_i, single1)
        index2 = torch.where(has_pair, pair_j, single2)
        side1_real = side.gather(1, index1[:, None])[:, 0]
        side2_real = side.gather(1, index2[:, None])[:, 0]
        plus = torch.ones_like(side1_real)
        side1 = torch.where(
            use_real1, side1_real, torch.where(use_real2, -side2_real, plus)
        )
        side2 = torch.where(
            use_real2, side2_real, torch.where(use_real1, -side1_real, -plus)
        )

        normal = torch.stack([-sin_psi, cos_psi], dim=-1)  # [B,T,2]

        def synthesize(sign, radius):
            synthetic = target.clone()
            synthetic[..., :2] = target[..., :2] + (sign * radius)[:, None, None] * normal
            return synthetic

        synthetic1 = synthesize(side1, torch.full_like(side1, centre1))
        synthetic2 = synthesize(side2, torch.full_like(side2, centre2))
        real1 = gather_rows(props, index1[:, None])[:, 0]
        real2 = gather_rows(props, index2[:, None])[:, 0]
        traj1 = torch.where(use_real1[:, None, None], real1, synthetic1)
        traj2 = torch.where(use_real2[:, None, None], real2, synthetic2)
        traj = torch.stack([traj1, traj2], dim=1)
        is_synthetic = torch.stack([~use_real1, ~use_real2], dim=1)
        radius = torch.stack(
            [
                torch.where(use_real1, distance.gather(1, index1[:, None])[:, 0],
                            torch.full_like(side1, centre1)),
                torch.where(use_real2, distance.gather(1, index2[:, None])[:, 0],
                            torch.full_like(side2, centre2)),
            ],
            dim=1,
        )
        nearest = pairwise_trajectory_distance(traj, props, yaw_weight).argmin(dim=-1)
        q_index = torch.where(
            is_synthetic, nearest, torch.stack([index1, index2], dim=1)
        )
    return BiAnchorPair(
        traj=traj,
        q_index=q_index,
        is_synthetic=is_synthetic,
        radius=radius,
        opposite=side1 != side2,
    )


def _layer_norm_last(tensor: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(tensor, (tensor.shape[-1],))


def bi_anchor_multihorizon_loss(
    model,
    pred,
    target_trajectory: torch.Tensor,
    encoded_targets: Sequence[torch.Tensor],
    offsets: Sequence[int],
    *,
    r1: Sequence[float] = (0.2, 1.0),
    r2: Sequence[float] = (1.0, 2.5),
    normalize: bool = True,
) -> BiAnchorLossOutput:
    """Two-path JEPA loss on the expert trajectory plus path independence.

    ``z_m = P_base(a_m) + P_delta(T_{a_m}(a*), P_base(a_m), 0, S)`` for the
    two base points; each is decoded with the decoder of the active latent
    mode at every offset and matched (LayerNorm-L1) to the shared EMA target.
    ``path_loss = 0.5 (|z1 - sg(z2)| + |z2 - sg(z1)|)``.  Requires
    ``pred["manifold_state"]`` (proposals and native pose tokens).
    """
    offsets = tuple(offsets)
    if offsets not in _VALID_OFFSETS:
        raise ValueError("expected contiguous future offsets 1..H, H<=4")
    if len(encoded_targets) != len(offsets):
        raise ValueError("encoded target count does not match requested offsets")
    state = pred.get("manifold_state")
    if state is None:
        raise RuntimeError("bi-anchor JEPA requires pred['manifold_state']")
    head = model._future_predictor
    scene_map = pred["future_scene_map"]
    pair = select_bi_anchor_pair(
        state.proposals, target_trajectory, r1, r2, head.yaw_weight
    )
    base_pose = gather_rows(state.pose_tokens, pair.q_index)
    target_traj = target_trajectory.to(device=scene_map.device)
    latents = head.transport_to_target(scene_map, pair.traj, base_pose, target_traj)
    batch_size, branches, time_count, dim = latents.shape

    horizon_losses = []
    for j, offset in enumerate(offsets):
        target = encoded_targets[j]
        if head.decode_all_candidates:
            decoded = head.decode_all_latents(scene_map, latents, horizon_offset=offset)
        else:
            decoded = head.decode_full_latent(
                scene_map.repeat_interleave(branches, dim=0),
                latents.reshape(batch_size * branches, time_count, dim),
                horizon_offset=offset,
            ).reshape(batch_size, branches, *target.shape[1:])
        predicted = decoded.permute(0, 1, 3, 4, 2)  # [B,2,H,W,D]
        reference = target.permute(0, 2, 3, 1)[:, None]  # [B,1,H,W,D]
        if normalize:
            predicted = _layer_norm_last(predicted)
            reference = _layer_norm_last(reference)
        horizon_losses.append(
            F.l1_loss(predicted, reference.detach().expand_as(predicted))
        )
    jepa_loss = torch.stack(horizon_losses).mean()
    first = latents[:, 0].float()
    second = latents[:, 1].float()
    path_loss = 0.5 * (
        (first - second.detach()).abs().mean()
        + (second - first.detach()).abs().mean()
    )
    return BiAnchorLossOutput(
        jepa_loss=jepa_loss,
        path_loss=path_loss,
        horizon_losses=horizon_losses,
        radius=pair.radius.mean(dim=0).detach(),
        synthetic_rate=pair.is_synthetic.float().mean().detach(),
        opposite_rate=pair.opposite.float().mean().detach(),
    )
