from typing import Any, List, Dict, NamedTuple, Optional, Union
import hashlib

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import pytorch_lightning as pl
import os
from pathlib import Path
import pickle
from navsim.agents.drive_jepa_perception_based.drive_jepa_model import DriveJEPAModel 
from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig
from navsim.agents.abstract_agent import AbstractAgent
from navsim.planning.training.dataset import load_feature_target_from_pickle
from pytorch_lightning.callbacks import ModelCheckpoint
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.dataclasses import SensorConfig
from navsim.agents.drive_jepa_perception_based.drive_jepa_features import (
    DriveJEPAFeatureBuilder,
    DriveJEPATargetBuilder,
    select_future_camera_features,
)
from navsim.agents.transfuser.transfuser_loss import _agent_loss
from .posttraj_future import build_current_future_pair, MANIFOLD_PARAM_PREFIXES
from .score_module.posttraj_stage2_sampler import (
    PostTrajStage2Sampler,
    Stage2SamplerConfig,
    anchor_score_cache_path,
    load_anchor_scores,
)
from .score_module.posttraj_final_ranking import (
    FinalTopKRankingOutput,
    final_topk_hard_ranking_loss,
)
from .score_module.posttraj_safety_hard import (
    SafetyHardOutput,
    safety_hard_loss,
    zero_safety_hard_output,
)
from .score_module.posttraj_safe_final_rank import (
    safe_final_ranking_loss,
    zero_safe_final_ranking_output,
)


class PostTrajAnchorLossOutput(NamedTuple):
    final_loss: torch.Tensor
    logits: torch.Tensor
    target_scores: torch.Tensor
    distance: torch.Tensor
    score_gap: torch.Tensor
    local_hard_count: torch.Tensor
    local_distance: torch.Tensor
    local_score_gap: torch.Tensor
    high_safe_count: torch.Tensor
    medium_count: torch.Tensor
    noc_failure_count: torch.Tensor
    dac_failure_count: torch.Tensor
    ttc_only_count: torch.Tensor
    # Manifold extras – None when manifold is disabled.
    cf_delta_loss: Optional[torch.Tensor] = None
    cf_antisym_loss: Optional[torch.Tensor] = None
    cf_safety_flip_rate: Optional[torch.Tensor] = None
    delta_z_norm_local_hard: Optional[torch.Tensor] = None
    delta_z_norm_balanced: Optional[torch.Tensor] = None


def posttraj_joint_weight(
    epoch: int,
    warmup_epochs: int,
    ramp_epochs: int,
    target_weight: float,
) -> float:
    """Warm up at zero, then linearly ramp to the target weight."""
    warmup = max(0, int(warmup_epochs))
    ramp = max(0, int(ramp_epochs))
    target = float(target_weight)
    if epoch < warmup:
        return 0.0
    if ramp == 0:
        return target
    progress = min(1.0, (epoch - warmup + 1) / float(ramp))
    return target * progress


def posttraj_joint_safety_scale(
    current_anchor_weight: float,
    target_anchor_weight: float,
) -> float:
    """Normalize the joint anchor schedule to a stable [0, 1] scale."""
    target = float(target_anchor_weight)
    if target <= 0.0:
        return 1.0
    return min(1.0, max(0.0, float(current_anchor_weight) / target))


def posttraj_stage2_schedule_value(
    values,
    epoch: int,
    fallback: float,
) -> float:
    """Read one epoch value, holding the last entry after the schedule ends."""
    if not values:
        return float(fallback)
    index = min(max(0, int(epoch)), len(values) - 1)
    return float(values[index])


class FutureTargetEMACallback(pl.Callback):
    """Update the target encoder exactly once after each optimizer step."""

    def __init__(self):
        super().__init__()
        self._last_global_step = 0

    def on_train_start(self, trainer, pl_module) -> None:
        self._last_global_step = int(trainer.global_step)

    def on_train_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx
    ) -> None:
        global_step = int(trainer.global_step)
        if global_step <= self._last_global_step:
            return
        agent = getattr(pl_module, "agent", None)
        if agent is not None:
            agent.update_future_target_ema()
        self._last_global_step = global_step


class PostTrajJointWeightCallback(pl.Callback):
    """Advance the counterfactual weight once at each training epoch."""

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        agent = getattr(pl_module, "agent", None)
        if agent is not None:
            agent.set_posttraj_joint_epoch(int(trainer.current_epoch))


class PostTrajStage2ScheduleCallback(pl.Callback):
    """Advance Stage-2 loss weights and the shared optimizer LR by epoch."""

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        agent = getattr(pl_module, "agent", None)
        if agent is None:
            return
        learning_rate = agent.set_posttraj_stage2_epoch(
            int(trainer.current_epoch)
        )[-1]
        for optimizer in trainer.optimizers:
            for param_group in optimizer.param_groups:
                # Honor per-group lr_scale (manifold group gets lr*scale).
                param_group["lr"] = learning_rate * param_group.get(
                    "lr_scale", 1.0
                )


class DriveJEPAAgent(AbstractAgent):
    def __init__(
            self,
            config: DriveJEPAConfig,
            lr: float,
            checkpoint_path: str = None,
            cache_data: bool = False,
    ):
        super().__init__()
        self._config = config
        self._lr = lr
        self._checkpoint_path = checkpoint_path or ""
        self._cache_data = cache_data
        self._posttraj_joint_anchor_weight = 0.0
        self._posttraj_stage2_unsafe_final_weight = float(
            config.posttraj_safety_unsafe_final_weight
        )
        self._posttraj_stage2_safety_rank_weight = float(
            config.posttraj_safety_rank_weight
        )
        self._posttraj_stage2_safe_final_rank_weight = float(
            config.posttraj_safe_final_rank_weight
        )
        self._posttraj_stage2_lr = float(lr)
        self._posttraj_joint_unsafe_final_weight = float(
            config.posttraj_safety_unsafe_final_weight
        )
        self._posttraj_joint_safety_rank_weight = float(
            config.posttraj_safety_rank_weight
        )
        self._posttraj_joint_safe_final_rank_weight = float(
            config.posttraj_safe_final_rank_weight
        )

        if config.posttraj_stage2_enabled and config.posttraj_joint_enabled:
            raise ValueError(
                "posttraj_stage2_enabled and posttraj_joint_enabled are "
                "mutually exclusive"
            )

        if not self._cache_data:
            self._pad_model = DriveJEPAModel(config)

        training_setup = (
            not self._cache_data
            and (
                self._checkpoint_path == ""
                or config.posttraj_stage2_enabled
                or config.posttraj_joint_enabled
            )
        )
        if config.b2d:
            if config.b2d_expert_selection and (
                config.posttraj_safety_hard_enabled or config.posttraj_safety_rank_weight
                or config.posttraj_safe_final_rank_weight or config.posttraj_stage2_enabled
            ):
                raise ValueError('Expert selection must not mix rule-final ranking or Stage-2 objectives')
            from .score_module.b2d_rules_v2 import SUPPORTED_VERSIONS
            if config.b2d_scorer_version not in SUPPORTED_VERSIONS:
                raise ValueError('B2D requires an explicit supported rule label version')
            if config.agent_pred or config.area_pred:
                raise ValueError('B2D v2 uses six score targets; disable legacy agent_pred/area_pred heads')
            if config.posttraj_joint_enabled or (config.posttraj_stage2_enabled and config.posttraj_stage2_use_anchors):
                raise ValueError('NAVSIM anchor caches cannot be used for B2D v2')
            if config.command_num != 6:
                raise ValueError('B2D uses six commands and 13 ego-status features')
            from .score_module.b2d_v2_provider import B2DScoreProvider
            self._b2d_score_provider = B2DScoreProvider(config)
            self.bce_logit_loss = nn.BCEWithLogitsLoss()
        if training_setup and not config.b2d:
            self.bce_logit_loss = nn.BCEWithLogitsLoss()
            self.b2d = config.b2d

            self.ray=True

            if self.ray:
                from navsim.planning.utils.multithreading.worker_ray_no_torch import RayDistributedNoTorch
                from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
                from nuplan.planning.utils.multithreading.worker_utils import worker_map
                if self.b2d:
                    self.worker = RayDistributedNoTorch(threads_per_node=8)
                else:
                    self.worker = SingleMachineParallelExecutor(use_process_pool=True, max_workers=16)
                self.worker_map=worker_map

            from .score_module.compute_navsim_score import get_scores

            metric_cache = MetricCacheLoader(Path(os.environ.get("DA_WAM_METRIC_CACHE_ROOT", str(Path(os.environ["NAVSIM_EXP_ROOT"]) / "da_wam_cache"))) / "train_metric_cache")
            self.train_metric_cache_paths = metric_cache.metric_cache_paths
            self.test_metric_cache_paths = metric_cache.metric_cache_paths

            self.get_scores = get_scores
        
        if not self._cache_data:
            anchor_path = config.anchor_trajectory_path or "./data/8192.npy"
            if config.b2d:
                self.anchors = np.empty((0, config.num_poses, 3), dtype=np.float32)
            else:
                poses = np.load(anchor_path)
                self.anchors = poses[:, 4::5]
            if (
                (
                    config.posttraj_stage2_enabled
                    and config.posttraj_stage2_use_anchors
                )
                or config.posttraj_joint_enabled
            ):
                exp_root = Path(os.environ["NAVSIM_EXP_ROOT"])
                self._anchor_metric_cache_root = (
                    Path(os.environ.get("DA_WAM_METRIC_CACHE_ROOT", str(exp_root / "da_wam_cache"))) / "train_metric_cache"
                )
                self._anchor_score_root = (
                    Path(config.posttraj_stage2_anchor_cache_root)
                    if config.posttraj_stage2_anchor_cache_root
                    else Path(os.environ.get("DA_WAM_METRIC_CACHE_ROOT", str(exp_root / "da_wam_cache")))
                    / "anchors_scores_v1_full_fp16"
                )
                self._stage2_sampler = PostTrajStage2Sampler(
                    self.anchors,
                    Stage2SamplerConfig(
                        num_local_hard=config.posttraj_stage2_num_local_hard,
                        num_balanced=config.posttraj_stage2_num_balanced,
                        nearest_per_proposal=(
                            config.posttraj_stage2_nearest_per_proposal
                        ),
                        min_score_gap=config.posttraj_stage2_min_score_gap,
                        yaw_weight=config.posttraj_stage2_yaw_weight,
                        sampling_profile=(
                            config.posttraj_stage2_sampling_profile
                        ),
                        seed=config.posttraj_stage2_seed,
                    ),
                )

        if not self._cache_data and config.posttraj_stage2_enabled:
            if not self._checkpoint_path:
                raise ValueError(
                    "PostTraj Stage 2 requires a Stage A checkpoint_path"
                )
            self.initialize()
            self._pad_model.configure_posttraj_stage2_trainable()
        elif (
            not self._cache_data
            and config.posttraj_joint_enabled
            and self._checkpoint_path
        ):
            self.initialize()

    def set_posttraj_joint_epoch(self, epoch: int) -> float:
        """Set and return the scheduled external-anchor weight."""
        if not self._config.posttraj_joint_enabled:
            self._posttraj_joint_anchor_weight = 0.0
            return 0.0
        weight = posttraj_joint_weight(
            epoch,
            self._config.posttraj_joint_warmup_epochs,
            self._config.posttraj_joint_ramp_epochs,
            self._config.posttraj_joint_anchor_loss_weight,
        )
        self._posttraj_joint_anchor_weight = weight
        if self._config.posttraj_joint_safety_schedule_enabled:
            self._posttraj_joint_unsafe_final_weight = (
                posttraj_stage2_schedule_value(
                    self._config
                    .posttraj_joint_unsafe_final_weight_schedule,
                    epoch,
                    self._config.posttraj_safety_unsafe_final_weight,
                )
            )
            self._posttraj_joint_safety_rank_weight = (
                posttraj_stage2_schedule_value(
                    self._config
                    .posttraj_joint_safety_rank_weight_schedule,
                    epoch,
                    self._config.posttraj_safety_rank_weight,
                )
            )
            self._posttraj_joint_safe_final_rank_weight = (
                posttraj_stage2_schedule_value(
                    self._config
                    .posttraj_joint_safe_final_rank_weight_schedule,
                    epoch,
                    self._config.posttraj_safe_final_rank_weight,
                )
            )
        return weight

    def set_posttraj_stage2_epoch(self, epoch: int):
        """Set Stage-2-only scheduled weights and return all four values."""
        if not (
            self._config.posttraj_stage2_enabled
            and self._config.posttraj_stage2_schedule_enabled
        ):
            return (
                self._posttraj_stage2_unsafe_final_weight,
                self._posttraj_stage2_safety_rank_weight,
                self._posttraj_stage2_safe_final_rank_weight,
                self._posttraj_stage2_lr,
            )
        self._posttraj_stage2_unsafe_final_weight = (
            posttraj_stage2_schedule_value(
                self._config
                .posttraj_stage2_unsafe_final_weight_schedule,
                epoch,
                self._config.posttraj_safety_unsafe_final_weight,
            )
        )
        self._posttraj_stage2_safety_rank_weight = (
            posttraj_stage2_schedule_value(
                self._config.posttraj_stage2_safety_rank_weight_schedule,
                epoch,
                self._config.posttraj_safety_rank_weight,
            )
        )
        self._posttraj_stage2_safe_final_rank_weight = (
            posttraj_stage2_schedule_value(
                self._config
                .posttraj_stage2_safe_final_rank_weight_schedule,
                epoch,
                self._config.posttraj_safe_final_rank_weight,
            )
        )
        self._posttraj_stage2_lr = posttraj_stage2_schedule_value(
            self._config.posttraj_stage2_lr_schedule,
            epoch,
            self._lr,
        )
        return (
            self._posttraj_stage2_unsafe_final_weight,
            self._posttraj_stage2_safety_rank_weight,
            self._posttraj_stage2_safe_final_rank_weight,
            self._posttraj_stage2_lr,
        )

    def name(self) -> str:
        """Inherited, see superclass."""
        return 'drive_jepa_perception_based_agent' 

    def initialize(self) -> None:
        """Inherited, see superclass."""
        if self._checkpoint_path == "":
            return
        state_dict: Dict[str, Any] = torch.load(
            self._checkpoint_path, map_location="cpu"
        )["state_dict"]
        mapped = {
            key.replace("agent._pad_model", "_pad_model"): value
            for key, value in state_dict.items()
        }

        # Determine whether the model carries new manifold parameters.
        has_manifold = getattr(
            self._config, "posttraj_manifold_delta_enabled", False
        )
        has_tangent = getattr(
            self._config, "posttraj_tangent_diff_scorer_enabled", False
        )
        if not (has_manifold or has_tangent):
            # No new parameters – strict load preserves exact ckpt compatibility.
            self.load_state_dict(mapped, strict=True)
            return

        # Soft load: manifold params are absent in the base ckpt and get their
        # zero / default initialization.
        result = self.load_state_dict(mapped, strict=False)

        # Unexpected keys mean the ckpt has keys the model doesn't expect
        # (e.g., ckpt from a newer model loaded onto a disabled config).
        if result.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint has unexpected keys (manifold config mismatch): "
                f"{result.unexpected_keys[:10]}"
            )

        # Every missing key must belong to a known manifold prefix.
        valid_prefixes = tuple(
            "_pad_model." + p for p in MANIFOLD_PARAM_PREFIXES
        )
        invalid_missing = [
            k for k in result.missing_keys
            if not k.startswith(valid_prefixes)
        ]
        if invalid_missing:
            raise RuntimeError(
                f"Missing non-manifold keys during initialization "
                f"(checkpoint / config mismatch): {invalid_missing[:10]}"
            )

        # If the checkpoint already contains some manifold keys, all model-expected
        # manifold keys must be present (e.g., loading an E1 ckpt with an E3 config
        # would silently zero-initialize M3 params – disallow that).
        ckpt_has_manifold = any(
            k.startswith(valid_prefixes) for k in mapped.keys()
        )
        if ckpt_has_manifold and result.missing_keys:
            missing_manifold = [
                k for k in result.missing_keys if k.startswith(valid_prefixes)
            ]
            if missing_manifold:
                raise RuntimeError(
                    f"Checkpoint contains manifold keys but is missing "
                    f"model-expected manifold keys. This likely means you are "
                    f"loading an E1/E2 checkpoint with an E3/M3 config, which "
                    f"would silently zero-initialize the missing modules. "
                    f"Missing: {missing_manifold[:10]}"
                )

        print(
            f"[initialize] Loaded checkpoint with "
            f"{len(result.missing_keys)} missing manifold keys "
            f"(zero-/default-initialized)."
        )

    def get_sensor_config(self) :
        """Inherited, see superclass."""
        return SensorConfig(
            cam_f0=[2, 3],
            cam_l0=[3],
            cam_l1=[],
            cam_l2=[],
            cam_r0=[3],
            cam_r1=[],
            cam_r2=[],
            cam_b0=[3],
            lidar_pc=[],
        )
    
    def get_target_builders(self):
        return [DriveJEPATargetBuilder(config=self._config)]

    def get_feature_builders(self):
        return [DriveJEPAFeatureBuilder(config=self._config)]

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        hybrid_inference: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if self._cache_data:
            raise RuntimeError(
                "DriveJEPAAgent was initialized with cache_data=True "
                "and cannot run forward()."
            )
        # Honor the temporary instance flag set by compute_trajectory.
        actual_hybrid = hybrid_inference or getattr(
            self, "_hybrid_request", False
        )
        return self._pad_model(features, hybrid_inference=actual_hybrid)

    def compute_trajectory(self, agent_input):
        """Override to route through hybrid inference when enabled."""
        if not self._config.posttraj_hybrid_infer_enabled:
            return super().compute_trajectory(agent_input)
        # Set flag so that forward() passes hybrid_inference=True to the model.
        self._hybrid_request = True
        try:
            return super().compute_trajectory(agent_input)
        finally:
            self._hybrid_request = False

    def compute_score(self, targets, proposals, test=True):
        if self._config.b2d:
            detached = proposals.detach()
            results = self._b2d_score_provider.score(
                targets['token'], detached.float().cpu().numpy(), self.training
            )
            labels = torch.as_tensor(np.stack([r['scores'] for r in results]), device=proposals.device)
            if self._config.b2d_expert_selection:
                from .score_module.b2d_expert_objective import expert_quality
                labels[..., -1] = expert_quality(
                    detached, targets['trajectory'], self._config.b2d_expert_scale_m,
                    self._config.b2d_expert_yaw_weight_m)
            final = labels[..., -1]
            if test:
                l2 = torch.linalg.norm(detached[:, 0] - targets['trajectory'], dim=-1)[:, :4]
                return final[:, 0].mean(), final.amax(-1).mean(), final, l2.mean(), labels[:, 0]
            b, p, t = proposals.shape[:3]
            # Disabled legacy auxiliary heads do not consume these placeholders.
            states = proposals.new_zeros((b, p, t, 2, 4, 2))
            valid = torch.zeros((b, p, t, 2), dtype=torch.bool, device=proposals.device)
            areas = torch.as_tensor(np.stack([r['road_by_time'] for r in results]), device=proposals.device)
            areas = torch.stack([areas, areas], dim=-1)
            indices = [np.empty(0, dtype=np.int64) for _ in results]
            return final, final.amax(-1), labels, states, valid, areas, indices
        if self.training:
            metric_cache_paths = self.train_metric_cache_paths
        else:
            metric_cache_paths = self.test_metric_cache_paths

        target_trajectory = targets["trajectory"]
        proposals=proposals.detach()

        data_points = [
            {
                "token": metric_cache_paths[token],
                "poses": poses,
                "test": test
            }
            for token, poses in zip(targets["token"], proposals.float().cpu().numpy())
        ]

        if self.ray:
            all_res = self.worker_map(self.worker, self.get_scores, data_points)
        else:
            all_res = self.get_scores(data_points)

        target_scores = torch.FloatTensor(np.stack([res[0] for res in all_res])).to(proposals.device)

        final_scores = target_scores[:, :, -1]

        best_scores = torch.amax(final_scores, dim=-1)
        scores_index = [res[-1] for res in all_res]

        if test:
            l2_2s = torch.linalg.norm(proposals[:, 0] - target_trajectory, dim=-1)[:, :4]

            return final_scores[:, 0].mean(), best_scores.mean(), final_scores, l2_2s.mean(), target_scores[:, 0]
        else:
            key_agent_corners = torch.FloatTensor(np.stack([res[1] for res in all_res])).to(proposals.device)

            key_agent_labels = torch.BoolTensor(np.stack([res[2] for res in all_res])).to(proposals.device)

            all_ego_areas = torch.BoolTensor(np.stack([res[3] for res in all_res])).to(proposals.device)

            return final_scores, best_scores, target_scores, key_agent_corners, key_agent_labels, all_ego_areas, scores_index

    def score_loss(self, pred_logit, pred_logit2,agents_state, pred_area_logits, target_scores, gt_states, gt_valid,
                   gt_ego_areas):

        if agents_state is not None:
            pred_states = agents_state[..., :-1].reshape(gt_states.shape)
            pred_logits = agents_state[..., -1:].reshape(gt_valid.shape)

            pred_l1_loss = F.l1_loss(pred_states, gt_states, reduction="none")[gt_valid]

            if len(pred_l1_loss):
                pred_l1_loss = pred_l1_loss.mean()
            else:
                pred_l1_loss = pred_states.mean() * 0

            pred_ce_loss = F.binary_cross_entropy_with_logits(pred_logits, gt_valid.to(torch.float32), reduction="mean")

        else:
            pred_ce_loss = 0
            pred_l1_loss = 0

        if pred_area_logits is not None:
            pred_area_logits = pred_area_logits.reshape(gt_ego_areas.shape)

            pred_area_loss = F.binary_cross_entropy_with_logits(pred_area_logits, gt_ego_areas.to(torch.float32),
                                                              reduction="mean")
        else:
            pred_area_loss = 0

        sub_score_loss = self.bce_logit_loss(pred_logit, target_scores[..., -pred_logit.shape[-1]:])  # .mean()[..., -6:]
        if self._config.b2d and self._config.b2d_expert_selection:
            sub_score_loss = self.bce_logit_loss(pred_logit[..., :5], target_scores[..., :5])

        final_score_loss = self.bce_logit_loss(pred_logit[..., -1], target_scores[..., -1])  # .mean()

        if pred_logit2 is not None:
            sub_score_loss2 = self.bce_logit_loss(pred_logit2, target_scores)  # .mean()[..., -6:-1][..., -6:-1]
            if self._config.b2d and self._config.b2d_expert_selection:
                sub_score_loss2 = self.bce_logit_loss(pred_logit2[..., :5], target_scores[..., :5])

            final_score_loss2 = self.bce_logit_loss(pred_logit2[..., -1], target_scores[..., -1])  # .mean()

            sub_score_loss=(sub_score_loss+sub_score_loss2)/2

            final_score_loss=(final_score_loss+final_score_loss2)/2

        return sub_score_loss, final_score_loss, pred_ce_loss, pred_l1_loss, pred_area_loss

    def diversity_loss(self, proposals):
        dist = torch.linalg.norm(proposals[:, :, None] - proposals[:, None], dim=-1, ord=1).mean(-1)

        dist = dist + (dist == 0)

        #dist[dist==0]=10000

        inter_loss = -dist.amin(1).amin(1).mean()

        return inter_loss
    
    def trajectory_loss_anchors(self, proposal_list, target_trajectory, config, scores_index): 
        trajectory_loss = 0

        min_loss_list = []
        inter_loss_list = []
        layers = proposal_list if config.b2d else proposal_list[:len(scores_index)]
        for proposals_i in layers:
            min_loss = (
                torch.linalg.norm(proposals_i - target_trajectory[:, None], dim=-1, ord=1)
                .mean(-1)
                .amin(1)
                .mean()
            )

            pseudo_min_loss = 0 
            # Use scores_index to build pseudo targets from anchors
            for i, idx_arr in enumerate(scores_index):
                if idx_arr.shape[0] == 0:
                    continue

                if idx_arr.shape[0] > 4:
                    sampled_idx = np.random.choice(idx_arr, size=4, replace=False)
                else:
                    sampled_idx = idx_arr

                # self.anchors: numpy; convert to torch on same device/dtype as proposals_i
                anchors_np = self.anchors[sampled_idx]
                pseudo_targets = torch.from_numpy(anchors_np).to(
                    device=proposals_i.device, dtype=proposals_i.dtype
                )

                # proposals_i: (B, P, T, D)
                # pseudo_targets: (K, T, D)
                diff = proposals_i[i, None] - pseudo_targets[:, None]  # (B, K, P, T, D)
                pseudo_min_loss += (
                    torch.linalg.norm(diff, dim=-1, ord=1)   # (B, K, P, T)
                    .mean(-1)                                # (B, K, P)
                    .amin(-1)                                # (B, K)
                    .mean()                                  # scalar
                )
            
            min_loss += 0.5 * pseudo_min_loss / len(scores_index) 

            inter_loss = self.diversity_loss(proposals_i)
            trajectory_loss = config.prev_weight * trajectory_loss + min_loss + inter_loss * config.inter_weight

            min_loss_list.append(min_loss)
            inter_loss_list.append(inter_loss)

        return trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list

    def _stage2_scene_seed(self, token: Any) -> int:
        digest = hashlib.sha256(str(token).encode("utf-8")).digest()
        return self._config.posttraj_stage2_seed ^ int.from_bytes(
            digest[:4], "little"
        )

    def posttraj_anchor_loss(
        self,
        targets: Dict[str, torch.Tensor],
        pred: Dict[str, torch.Tensor],
        target_scores: torch.Tensor,
    ):
        """Score true external anchors through trajectory-conditioned future."""
        proposals_np = pred["proposals"].detach().float().cpu().numpy()
        generated_final_np = (
            target_scores[..., 5].detach().float().cpu().numpy()
        )
        metric_paths = (
            self.train_metric_cache_paths
            if self.training
            else self.test_metric_cache_paths
        )
        sampled_trajectories = []
        sampled_score_targets = []
        sampled_distances = []
        sampled_gaps = []
        sampled_local_counts = []
        sampled_local_distances = []
        sampled_local_gaps = []
        sampled_high_safe_counts = []
        sampled_medium_counts = []
        sampled_noc_failure_counts = []
        sampled_dac_failure_counts = []
        sampled_ttc_only_counts = []
        sampled_nearest_proposals = []
        sampled_is_local_hard = []
        for batch_index, token in enumerate(targets["token"]):
            score_path = anchor_score_cache_path(
                Path(metric_paths[token]),
                self._anchor_metric_cache_root,
                self._anchor_score_root,
            )
            anchor_scores = load_anchor_scores(score_path)
            sample = self._stage2_sampler.sample(
                proposals_np[batch_index],
                generated_final_np[batch_index],
                anchor_scores,
                seed=self._stage2_scene_seed(token),
            )
            sampled_trajectories.append(self.anchors[sample.indices])
            sampled_score_targets.append(anchor_scores[sample.indices])
            sampled_distances.append(sample.distances)
            sampled_gaps.append(sample.score_gaps)
            sampled_local_counts.append(sample.local_hard_count)
            sampled_local_distances.append(
                sample.distances[sample.is_local_hard]
            )
            sampled_local_gaps.append(
                sample.score_gaps[sample.is_local_hard]
            )
            sampled_high_safe_counts.append(
                int(np.count_nonzero(sample.buckets == "high_safe"))
            )
            sampled_medium_counts.append(
                int(np.count_nonzero(sample.buckets == "medium"))
            )
            sampled_noc_failure_counts.append(
                int(np.count_nonzero(sample.buckets == "noc_failure"))
            )
            sampled_dac_failure_counts.append(
                int(np.count_nonzero(sample.buckets == "dac_failure"))
            )
            sampled_ttc_only_counts.append(
                int(np.count_nonzero(sample.buckets == "ttc_only"))
            )
            sampled_nearest_proposals.append(sample.nearest_proposals)
            sampled_is_local_hard.append(sample.is_local_hard)

        scene_map = pred["future_scene_map"]
        anchors = torch.as_tensor(
            np.stack(sampled_trajectories),
            device=scene_map.device,
            dtype=torch.float32 if self._config.posttraj_manifold_delta_enabled else scene_map.dtype,
        )
        anchor_targets = torch.as_tensor(
            np.stack(sampled_score_targets),
            device=scene_map.device,
            dtype=torch.float32,
        )
        nearest_proposals_tensor = torch.as_tensor(
            np.stack(sampled_nearest_proposals),
            device=scene_map.device,
            dtype=torch.long,
        )
        is_local_hard_tensor = torch.as_tensor(
            np.stack(sampled_is_local_hard),
            device=scene_map.device,
            dtype=torch.bool,
        )

        # Score anchors via manifold path or legacy path.
        manifold_enabled = self._config.posttraj_manifold_delta_enabled
        cf_weight = float(getattr(self._config, "posttraj_cf_delta_align_weight", 0.0))
        antisym_weight = float(getattr(self._config, "posttraj_cf_antisym_weight", 0.0))
        compute_cf = manifold_enabled and (cf_weight > 0 or antisym_weight > 0)
        compute_cf_reverse = manifold_enabled and antisym_weight > 0

        if manifold_enabled:
            anchor_score_out = self._pad_model.score_anchor_trajectories(
                anchors,
                nearest_proposals_tensor,
                pred,
                compute_cf=compute_cf,
                compute_cf_reverse=compute_cf_reverse,
            )
            anchor_logits = anchor_score_out.logits
        else:
            anchor_logits = self._pad_model.score_external_trajectories(
                anchors, scene_map
            )
            anchor_score_out = None
        anchor_final_loss = F.binary_cross_entropy_with_logits(
            anchor_logits[..., 5].float(), anchor_targets[..., 5]
        )

        # Manifold cf / distill metrics.
        cf_delta_loss = None
        cf_antisym_loss = None
        cf_safety_flip_rate = None
        delta_z_norm_local_hard = None
        delta_z_norm_balanced = None
        if anchor_score_out is not None:
            if cf_weight > 0 and anchor_score_out.cf_pred is not None:
                from .posttraj_future.manifold_losses import cf_delta_alignment_loss
                cf_out = cf_delta_alignment_loss(
                    anchor_score_out.cf_pred,
                    target_scores,
                    anchor_targets,
                    nearest_proposals_tensor,
                    is_local_hard_tensor,
                    safety_threshold=self._config.posttraj_safety_threshold,
                    safety_flip_weight=self._config.posttraj_cf_delta_safety_flip_weight,
                    cf_pred_reverse=(
                        anchor_score_out.cf_pred_reverse
                        if antisym_weight > 0 else None
                    ),
                )
                cf_delta_loss = cf_out.loss
                cf_antisym_loss = cf_out.antisym_loss
                cf_safety_flip_rate = cf_out.flip_rate

            # delta_z_norm by is_local_hard grouping.
            d_norm = anchor_score_out.delta_norm  # [B,A]
            if is_local_hard_tensor.any():
                delta_z_norm_local_hard = d_norm[is_local_hard_tensor].mean()
            else:
                delta_z_norm_local_hard = d_norm.new_zeros(())
            if (~is_local_hard_tensor).any():
                delta_z_norm_balanced = d_norm[~is_local_hard_tensor].mean()
            else:
                delta_z_norm_balanced = d_norm.new_zeros(())

        def metric(values):
            array = np.asarray(values, dtype=np.float32)
            if array.size == 0:
                return anchor_final_loss.detach() * 0.0
            return torch.as_tensor(array, device=scene_map.device).mean()

        return PostTrajAnchorLossOutput(
            final_loss=anchor_final_loss,
            logits=anchor_logits,
            target_scores=anchor_targets,
            distance=metric(np.concatenate(sampled_distances)),
            score_gap=metric(np.concatenate(sampled_gaps)),
            local_hard_count=metric(sampled_local_counts),
            local_distance=metric(np.concatenate(sampled_local_distances)),
            local_score_gap=metric(np.concatenate(sampled_local_gaps)),
            high_safe_count=metric(sampled_high_safe_counts),
            medium_count=metric(sampled_medium_counts),
            noc_failure_count=metric(sampled_noc_failure_counts),
            dac_failure_count=metric(sampled_dac_failure_counts),
            ttc_only_count=metric(sampled_ttc_only_counts),
            cf_delta_loss=cf_delta_loss,
            cf_antisym_loss=cf_antisym_loss,
            cf_safety_flip_rate=cf_safety_flip_rate,
            delta_z_norm_local_hard=delta_z_norm_local_hard,
            delta_z_norm_balanced=delta_z_norm_balanced,
        )

    def posttraj_stage2_loss(
        self,
        targets: Dict[str, torch.Tensor],
        pred: Dict[str, torch.Tensor],
        final_scores: torch.Tensor,
        best_scores: torch.Tensor,
        target_scores: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Frozen-generator scorer calibration with optional anchors/rank."""
        generated_final_loss = F.binary_cross_entropy_with_logits(
            pred["pred_logit"][..., 5].float(),
            target_scores[..., 5].float(),
        )
        zero = generated_final_loss * 0.0
        unsafe_final_weight = float(getattr(
            self,
            "_posttraj_stage2_unsafe_final_weight",
            self._config.posttraj_safety_unsafe_final_weight,
        ))
        safety_rank_weight = float(getattr(
            self,
            "_posttraj_stage2_safety_rank_weight",
            self._config.posttraj_safety_rank_weight,
        ))
        safe_final_rank_weight = float(getattr(
            self,
            "_posttraj_stage2_safe_final_rank_weight",
            self._config.posttraj_safe_final_rank_weight,
        ))
        stage2_lr = float(getattr(
            self,
            "_posttraj_stage2_lr",
            self._lr if hasattr(self, "_lr") else 0.0,
        ))
        anchor_output = None
        if self._config.posttraj_stage2_use_anchors:
            anchor_output = self.posttraj_anchor_loss(
                targets, pred, target_scores
            )
            anchor_final_loss = anchor_output.final_loss
            anchor_distance = anchor_output.distance
            anchor_score_gap = anchor_output.score_gap
            anchor_local_hard_count = anchor_output.local_hard_count
            anchor_local_distance = anchor_output.local_distance
            anchor_local_score_gap = anchor_output.local_score_gap
            anchor_high_safe_count = anchor_output.high_safe_count
            anchor_medium_count = anchor_output.medium_count
            anchor_noc_failure_count = anchor_output.noc_failure_count
            anchor_dac_failure_count = anchor_output.dac_failure_count
            anchor_ttc_only_count = anchor_output.ttc_only_count
        else:
            anchor_final_loss = zero
            anchor_distance = zero.detach()
            anchor_score_gap = zero.detach()
            anchor_local_hard_count = zero.detach()
            anchor_local_distance = zero.detach()
            anchor_local_score_gap = zero.detach()
            anchor_high_safe_count = zero.detach()
            anchor_medium_count = zero.detach()
            anchor_noc_failure_count = zero.detach()
            anchor_dac_failure_count = zero.detach()
            anchor_ttc_only_count = zero.detach()

        rank_weight = float(
            self._config.posttraj_final_topk_rank_weight
        )
        if rank_weight > 0.0:
            rank_output = final_topk_hard_ranking_loss(
                torch.sigmoid(pred["pred_logit"][..., 5].float()),
                target_scores,
                topk=self._config.posttraj_final_topk_rank_k,
                score_gap=(
                    self._config.posttraj_final_topk_rank_score_gap
                ),
                margin_cap=(
                    self._config.posttraj_final_topk_rank_margin_cap
                ),
                false_topk_weight=(
                    self._config
                    .posttraj_final_topk_rank_false_topk_weight
                ),
                safety_pair_weight=(
                    self._config.posttraj_final_topk_rank_safety_weight
                ),
                safety_threshold=(
                    self._config
                    .posttraj_final_topk_rank_safety_threshold
                ),
            )
        else:
            rank_output = FinalTopKRankingOutput(
                loss=zero,
                pair_count=zero.detach(),
                accuracy=zero.detach(),
                topk_overlap=zero.detach(),
                true_best_in_pred_topk=zero.detach(),
                unsafe_in_pred_topk=zero.detach(),
                safety_pair_count=zero.detach(),
                safety_pair_accuracy=zero.detach(),
            )
        if self._config.posttraj_safety_hard_enabled:
            generated_safety = safety_hard_loss(
                pred["pred_logit"],
                target_scores,
                safety_threshold=self._config.posttraj_safety_threshold,
                unsafe_final_weight=unsafe_final_weight,
                topk=self._config.posttraj_safety_rank_topk,
                margin=self._config.posttraj_safety_rank_margin,
            )
            if anchor_output is not None:
                anchor_safety = safety_hard_loss(
                    anchor_output.logits,
                    anchor_output.target_scores,
                    safety_threshold=(
                        self._config.posttraj_safety_threshold
                    ),
                    unsafe_final_weight=unsafe_final_weight,
                    topk=self._config.posttraj_safety_rank_topk,
                    margin=self._config.posttraj_safety_rank_margin,
                )
            else:
                anchor_safety = zero_safety_hard_output(zero)
        else:
            generated_safety = zero_safety_hard_output(zero)
            anchor_safety = zero_safety_hard_output(zero)

        anchor_weight = float(
            self._config.posttraj_stage2_anchor_loss_weight
        )
        if safe_final_rank_weight > 0.0:
            generated_safe_rank = safe_final_ranking_loss(
                pred["pred_logit"],
                target_scores,
                safety_threshold=self._config.posttraj_safety_threshold,
                topk=self._config.posttraj_safe_final_rank_topk,
                score_gap=self._config.posttraj_safe_final_rank_score_gap,
                margin_cap=(
                    self._config.posttraj_safe_final_rank_margin_cap
                ),
            )
            if anchor_output is not None:
                anchor_safe_rank = safe_final_ranking_loss(
                    anchor_output.logits,
                    anchor_output.target_scores,
                    safety_threshold=(
                        self._config.posttraj_safety_threshold
                    ),
                    topk=self._config.posttraj_safe_final_rank_topk,
                    score_gap=(
                        self._config.posttraj_safe_final_rank_score_gap
                    ),
                    margin_cap=(
                        self._config.posttraj_safe_final_rank_margin_cap
                    ),
                )
            else:
                anchor_safe_rank = zero_safe_final_ranking_output(zero)
        else:
            generated_safe_rank = zero_safe_final_ranking_output(zero)
            anchor_safe_rank = zero_safe_final_ranking_output(zero)
        safe_final_rank_loss = (
            generated_safe_rank.loss
            + anchor_weight * anchor_safe_rank.loss
        )
        if self._config.posttraj_safety_hard_enabled:
            generated_final_objective = generated_safety.weighted_final_loss
            anchor_final_objective = anchor_safety.weighted_final_loss
        else:
            generated_final_objective = generated_final_loss
            anchor_final_objective = anchor_final_loss
        safety_weighted_final_loss = (
            generated_final_objective
            + anchor_weight * anchor_final_objective
        )
        safety_rank_loss = (
            generated_safety.rank_loss
            + anchor_weight * anchor_safety.rank_loss
        )
        loss = (
            self._config.final_score_weight * generated_final_objective
            + anchor_weight * anchor_final_objective
            + rank_weight * rank_output.loss
            + safety_rank_weight * safety_rank_loss
            + safe_final_rank_weight * safe_final_rank_loss
        )

        # Manifold losses in Stage 2.
        bi_anchor_enabled = self._config.posttraj_bi_anchor_jepa_enabled
        distill_weight = float(getattr(self._config, "posttraj_manifold_distill_weight", 0.0))

        s2_bi_anchor_jepa_loss = zero
        s2_bi_anchor_path_loss = zero
        s2_bi_anchor_horizon_losses = []
        s2_bi_anchor_radius1 = zero
        s2_bi_anchor_radius2 = zero
        s2_bi_anchor_synthetic_rate = zero
        s2_bi_anchor_opposite_rate = zero
        s2_distill_loss = zero
        if bi_anchor_enabled:
            if "future_camera_features" not in targets:
                raise RuntimeError(
                    "posttraj bi-anchor in Stage 2 requires "
                    "cached future_camera_features"
                )
            requested_offsets = tuple(
                int(v) for v in self._config.posttraj_future_frame_offsets
            )
            future_cameras = select_future_camera_features(targets, requested_offsets)
            if bi_anchor_enabled:
                from .posttraj_future.multihorizon import (
                    encode_multihorizon_targets,
                    bi_anchor_multihorizon_loss,
                )
                encoded_targets = encode_multihorizon_targets(
                    self._pad_model, pred, future_cameras, requested_offsets
                )
                bi_out = bi_anchor_multihorizon_loss(
                    self._pad_model,
                    pred,
                    targets["trajectory"].to(pred["future_scene_map"].device),
                    encoded_targets,
                    requested_offsets,
                    r1=(self._config.posttraj_bi_anchor_r1_min, self._config.posttraj_bi_anchor_r1_max),
                    r2=(self._config.posttraj_bi_anchor_r2_min, self._config.posttraj_bi_anchor_r2_max),
                    normalize=self._config.posttraj_future_layernorm_target,
                )
                s2_bi_anchor_jepa_loss = bi_out.jepa_loss
                s2_bi_anchor_path_loss = bi_out.path_loss
                s2_bi_anchor_horizon_losses = bi_out.horizon_losses
                s2_bi_anchor_radius1 = bi_out.radius[0]
                s2_bi_anchor_radius2 = bi_out.radius[1]
                s2_bi_anchor_synthetic_rate = bi_out.synthetic_rate
                s2_bi_anchor_opposite_rate = bi_out.opposite_rate
                loss = (
                    loss
                    + self._config.posttraj_bi_anchor_jepa_weight * s2_bi_anchor_jepa_loss
                    + self._config.posttraj_bi_anchor_path_weight * s2_bi_anchor_path_loss
                )

        if distill_weight > 0 and "manifold_teacher_tokens" in pred:
            from .posttraj_future.manifold_losses import manifold_distill_loss
            state = pred.get("manifold_state")
            if state is not None:
                s2_distill_loss = manifold_distill_loss(
                    pred["candidate_future_tokens"],
                    pred["manifold_teacher_tokens"],
                    state.rollout.kmedoids.is_medoid,
                )
                loss = loss + distill_weight * s2_distill_loss

        # M2 tangent scorer distillation loss (teacher = legacy P_base scorer).
        s2_tangent_distill_weight = float(getattr(self._config, "posttraj_tangent_scorer_distill_weight", 0.0))
        s2_tangent_distill_loss = zero
        if s2_tangent_distill_weight > 0 and "tangent_teacher_logits" in pred:
            teacher_logits = pred["tangent_teacher_logits"].float()
            student_logit = pred["pred_logit"].float()
            s2_tangent_distill_loss = F.binary_cross_entropy_with_logits(
                student_logit,
                torch.sigmoid(teacher_logits).detach(),
                reduction="mean",
            )
            loss = loss + s2_tangent_distill_weight * s2_tangent_distill_loss

        # Manifold cf losses.
        s2_cf_loss = zero
        s2_cf_antisym_loss = zero
        cf_weight = float(getattr(self._config, "posttraj_cf_delta_align_weight", 0.0))
        antisym_weight = float(getattr(self._config, "posttraj_cf_antisym_weight", 0.0))
        if anchor_output is not None:
            if cf_weight > 0 and anchor_output.cf_delta_loss is not None:
                s2_cf_loss = anchor_output.cf_delta_loss
                loss = loss + cf_weight * s2_cf_loss
            if antisym_weight > 0 and anchor_output.cf_antisym_loss is not None:
                s2_cf_antisym_loss = anchor_output.cf_antisym_loss
                loss = loss + antisym_weight * s2_cf_antisym_loss
        pdm_score = pred["pdm_score"].detach()
        selected = torch.argmax(pdm_score, dim=1)
        batch_index = torch.arange(
            len(final_scores), device=final_scores.device
        )
        score = final_scores[batch_index, selected].mean()
        metric_zero = generated_final_loss.detach() * 0.0
        result = {
            "loss": loss,
            "trajectory_loss": metric_zero,
            "sub_score_loss": metric_zero,
            "final_score_loss": generated_final_objective,
            "generated_final_loss": generated_final_objective,
            "generated_final_bce": generated_final_loss,
            "anchor_final_loss": anchor_final_objective,
            "anchor_final_bce": anchor_final_loss,
            "anchor_distance": anchor_distance,
            "anchor_score_gap": anchor_score_gap,
            "anchor_local_hard_count": anchor_local_hard_count,
            "anchor_local_distance": anchor_local_distance,
            "anchor_local_score_gap": anchor_local_score_gap,
            "anchor_high_safe_count": anchor_high_safe_count,
            "anchor_medium_count": anchor_medium_count,
            "anchor_noc_failure_count": anchor_noc_failure_count,
            "anchor_dac_failure_count": anchor_dac_failure_count,
            "anchor_ttc_only_count": anchor_ttc_only_count,
            "final_topk_rank_weight": metric_zero.new_tensor(rank_weight),
            "final_topk_rank_loss": rank_output.loss,
            "final_topk_rank_pair_count": rank_output.pair_count,
            "final_topk_rank_accuracy": rank_output.accuracy,
            "final_topk_overlap": rank_output.topk_overlap,
            "true_best_in_pred_topk": rank_output.true_best_in_pred_topk,
            "unsafe_in_pred_topk": rank_output.unsafe_in_pred_topk,
            "safety_rank_pair_count": rank_output.safety_pair_count,
            "safety_rank_accuracy": rank_output.safety_pair_accuracy,
            "safety_hard_weighted_final_loss": safety_weighted_final_loss,
            "safety_hard_rank_loss": safety_rank_loss,
            "stage2_unsafe_final_weight": metric_zero.new_tensor(
                unsafe_final_weight
            ),
            "stage2_safety_rank_weight": metric_zero.new_tensor(
                safety_rank_weight
            ),
            "stage2_safe_final_rank_weight": metric_zero.new_tensor(
                safe_final_rank_weight
            ),
            "stage2_lr": metric_zero.new_tensor(stage2_lr),
            "safe_final_rank_loss": safe_final_rank_loss,
            "generated_safe_final_rank_pair_count": (
                generated_safe_rank.pair_count
            ),
            "generated_safe_final_rank_accuracy": (
                generated_safe_rank.accuracy
            ),
            "anchor_safe_final_rank_pair_count": (
                anchor_safe_rank.pair_count
            ),
            "anchor_safe_final_rank_accuracy": anchor_safe_rank.accuracy,
            "generated_safety_rank_pair_count": generated_safety.pair_count,
            "generated_safety_rank_accuracy": generated_safety.rank_accuracy,
            "generated_unsafe_fraction": generated_safety.unsafe_fraction,
            "generated_unsafe_in_pred_topk": (
                generated_safety.unsafe_in_pred_topk
            ),
            "generated_selected_unsafe_rate": (
                generated_safety.selected_unsafe_rate
            ),
            "generated_safe_available_rate": (
                generated_safety.safe_available_rate
            ),
            "generated_unsafe_overestimate_rate": (
                generated_safety.unsafe_overestimate_rate
            ),
            "generated_noc_failure_overestimate_rate": (
                generated_safety.noc_failure_overestimate_rate
            ),
            "generated_dac_failure_overestimate_rate": (
                generated_safety.dac_failure_overestimate_rate
            ),
            "generated_ttc_failure_overestimate_rate": (
                generated_safety.ttc_failure_overestimate_rate
            ),
            "anchor_safety_rank_pair_count": anchor_safety.pair_count,
            "anchor_safety_rank_accuracy": anchor_safety.rank_accuracy,
            "anchor_unsafe_fraction": anchor_safety.unsafe_fraction,
            "anchor_unsafe_in_pred_topk": anchor_safety.unsafe_in_pred_topk,
            "anchor_selected_unsafe_rate": (
                anchor_safety.selected_unsafe_rate
            ),
            "anchor_safe_available_rate": anchor_safety.safe_available_rate,
            "anchor_unsafe_overestimate_rate": (
                anchor_safety.unsafe_overestimate_rate
            ),
            "anchor_noc_failure_overestimate_rate": (
                anchor_safety.noc_failure_overestimate_rate
            ),
            "anchor_dac_failure_overestimate_rate": (
                anchor_safety.dac_failure_overestimate_rate
            ),
            "anchor_ttc_failure_overestimate_rate": (
                anchor_safety.ttc_failure_overestimate_rate
            ),
            "pred_ce_loss": metric_zero,
            "pred_l1_loss": metric_zero,
            "pred_area_loss": metric_zero,
            "inter_loss0": metric_zero,
            "inter_loss": metric_zero,
            "min_loss0": metric_zero,
            "min_loss": metric_zero,
            "future_loss": metric_zero,
            "future_matched_distance": metric_zero,
            "score": score,
            "best_score": best_scores.mean(),
        }
        # Manifold-specific Stage-2 log keys (only when features enabled).
        if bi_anchor_enabled:
            result["bi_anchor_jepa_loss"] = s2_bi_anchor_jepa_loss
            result["bi_anchor_path_loss"] = s2_bi_anchor_path_loss
            for j, hl in enumerate(s2_bi_anchor_horizon_losses):
                result[f"bi_anchor_jepa_loss_h{j + 1}"] = hl
            result["bi_anchor_radius1"] = s2_bi_anchor_radius1
            result["bi_anchor_radius2"] = s2_bi_anchor_radius2
            result["bi_anchor_synthetic_rate"] = s2_bi_anchor_synthetic_rate
            result["bi_anchor_opposite_rate"] = s2_bi_anchor_opposite_rate
        if distill_weight > 0:
            result["manifold_distill_loss"] = s2_distill_loss
        if s2_tangent_distill_weight > 0:
            result["tangent_scorer_distill_loss"] = s2_tangent_distill_loss
        if anchor_output is not None:
            if cf_weight > 0:
                result["cf_delta_loss"] = s2_cf_loss
            if antisym_weight > 0:
                result["cf_antisym_loss"] = s2_cf_antisym_loss
            if anchor_output.cf_safety_flip_rate is not None:
                result["cf_safety_flip_rate"] = anchor_output.cf_safety_flip_rate
            if anchor_output.delta_z_norm_local_hard is not None:
                result["delta_z_norm_local_hard"] = anchor_output.delta_z_norm_local_hard
            if anchor_output.delta_z_norm_balanced is not None:
                result["delta_z_norm_balanced"] = anchor_output.delta_z_norm_balanced
        # M1/M3 diagnostics shared with Stage 1 (§4).
        result.update(self._manifold_diag_keys(pred, self._config, loss))
        return result

    # ------------------------------------------------------------------
    # Shared M1/M3 diagnostic helper (§4: Stage 1 and Stage 2).
    # ------------------------------------------------------------------
    @staticmethod
    def _manifold_diag_keys(pred, config, loss_ref):
        """Return dict of M1/M3 diagnostic log keys; empty dict when disabled."""
        extra = {}
        if not getattr(config, "posttraj_manifold_delta_enabled", False):
            return extra
        state = pred.get("manifold_state")
        if state is None:
            return extra
        # M1 diagnostics.
        delta_norm_prop = (
            state.rollout.delta_prop.float()
            .norm(dim=-1)
            .mean(dim=-1)
            .detach()
            .mean()
        )
        K = state.rollout.kmedoids.medoid_idx.shape[1]
        cluster_id = state.rollout.kmedoids.cluster_id  # [B,P]
        B_dim, _ = cluster_id.shape
        # Per-sample max cluster size, then mean over batch.
        per_sample_max = []
        for b in range(B_dim):
            bc = torch.bincount(cluster_id[b], minlength=K)
            per_sample_max.append(bc.float().max())
        cluster_size_max = torch.stack(per_sample_max).mean()
        extra["delta_z_norm_prop"] = delta_norm_prop
        extra["manifold_cluster_size_max"] = cluster_size_max
        # M3 diagnostic.
        if getattr(config, "posttraj_tangent_diff_scorer_enabled", False):
            tang = state.tangent
            if tang is not None:
                from .posttraj_future import gather_rows as _gr
                base_g = _gr(tang.base_logits, state.rollout.kmedoids.cluster_id)
                delta_l = pred["pred_logit"].float() - base_g.float()
                non_med = ~state.rollout.kmedoids.is_medoid
                if non_med.any():
                    extra["tangent_delta_logit_abs"] = (
                        delta_l[..., -1][non_med].abs().mean().detach()
                    )
        return extra

    def pad_loss(self, targets: Dict[str, torch.Tensor], pred: Dict[str, torch.Tensor], config  ):

        proposals = pred["proposals"]
        proposal_list = pred["proposal_list"]
        target_trajectory = targets["trajectory"]

        # §3A red-line assertion: online compute_score must only receive 32 proposals.
        if proposals.shape[1] != config.proposal_num:
            raise RuntimeError(
                f"proposal_num mismatch in pad_loss: got {proposals.shape[1]}, "
                f"expected {config.proposal_num}. Anchors and hybrid pool must "
                f"not enter compute_score."
            )

        final_scores, best_scores, target_scores, gt_states, gt_valid, gt_ego_areas, scores_index = self.compute_score(
            targets, proposals, test=False)

        if config.posttraj_stage2_enabled:
            return self.posttraj_stage2_loss(
                targets, pred, final_scores, best_scores, target_scores
            )
        
        trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list = self.trajectory_loss_anchors(proposal_list, target_trajectory, config, scores_index)

        min_loss0 = min_loss_list[0]
        inter_loss0 = inter_loss_list[0]
        # min_loss1 = min_loss_list[1]
        # inter_loss1 = inter_loss_list[1]

        if "pred_logit" in pred.keys():
            sub_score_loss, final_score_loss, pred_ce_loss, pred_l1_loss, pred_area_loss = self.score_loss(
                pred["pred_logit"],pred["pred_logit2"],
                pred["pred_agents_states"], pred["pred_area_logit"]
                , target_scores, gt_states, gt_valid, gt_ego_areas)
        else:
            sub_score_loss = final_score_loss = pred_ce_loss = pred_l1_loss = pred_area_loss = 0

        safety_reference = final_score_loss
        if not torch.is_tensor(safety_reference):
            safety_reference = proposals.sum() * 0.0
        joint_unsafe_final_weight = float(getattr(
            self,
            "_posttraj_joint_unsafe_final_weight",
            config.posttraj_safety_unsafe_final_weight,
        ))
        joint_safety_rank_weight = float(getattr(
            self,
            "_posttraj_joint_safety_rank_weight",
            config.posttraj_safety_rank_weight,
        ))
        joint_safe_final_rank_weight = float(getattr(
            self,
            "_posttraj_joint_safe_final_rank_weight",
            config.posttraj_safe_final_rank_weight,
        ))
        generated_safety = zero_safety_hard_output(safety_reference)
        generated_safe_rank = zero_safe_final_ranking_output(
            safety_reference
        )
        joint_safety_scale = safety_reference.detach() * 0.0
        generated_final_objective = final_score_loss
        if config.posttraj_safety_hard_enabled:
            if "pred_logit" not in pred:
                raise RuntimeError(
                    "final-only safety training requires pred_logit"
                )
            generated_safety = safety_hard_loss(
                pred["pred_logit"],
                target_scores,
                safety_threshold=config.posttraj_safety_threshold,
                unsafe_final_weight=joint_unsafe_final_weight,
                topk=config.posttraj_safety_rank_topk,
                margin=config.posttraj_safety_rank_margin,
            )
            if config.posttraj_joint_enabled:
                scale = posttraj_joint_safety_scale(
                    self._posttraj_joint_anchor_weight,
                    config.posttraj_joint_anchor_loss_weight,
                )
            else:
                scale = 1.0
            joint_safety_scale = safety_reference.new_tensor(scale)
            generated_final_objective = (
                final_score_loss
                + joint_safety_scale
                * (
                    generated_safety.weighted_final_loss
                    - final_score_loss
                )
            )
        if joint_safe_final_rank_weight > 0.0:
            if "pred_logit" not in pred:
                raise RuntimeError(
                    "safe final ranking requires pred_logit"
                )
            generated_safe_rank = safe_final_ranking_loss(
                pred["pred_logit"],
                target_scores,
                safety_threshold=config.posttraj_safety_threshold,
                topk=config.posttraj_safe_final_rank_topk,
                score_gap=config.posttraj_safe_final_rank_score_gap,
                margin_cap=config.posttraj_safe_final_rank_margin_cap,
            )

        if pred["agent_states"] is not None:
            agent_class_loss, agent_box_loss = _agent_loss(targets, pred, config)
        else:
            agent_class_loss = 0
            agent_box_loss = 0

        if pred["bev_semantic_map"] is not None:
            bev_semantic_loss = F.cross_entropy(pred["bev_semantic_map"], targets["bev_semantic_map"].long())
        else:
            bev_semantic_loss = 0

        loss = (
                config.trajectory_weight * trajectory_loss
                + config.sub_score_weight * sub_score_loss
                + config.final_score_weight * generated_final_objective
                + config.pred_ce_weight * pred_ce_loss
                + config.pred_l1_weight * pred_l1_loss
                + config.pred_area_weight * pred_area_loss
                + config.agent_class_weight * agent_class_loss
                + config.agent_box_weight * agent_box_loss
                + config.bev_semantic_weight * bev_semantic_loss

        )

        future_loss = loss.new_zeros(())
        future_matched_distance = loss.new_zeros(())
        horizon_losses = []
        encoded_targets_shared = None  # shared across future_loss and bi-anchor
        if config.posttraj_future_enabled:
            if "future_camera_features" not in targets:
                raise RuntimeError(
                    "posttraj future training requires cached "
                    "future_camera_features"
                )
            requested_offsets = tuple(
                int(value)
                for value in config.posttraj_future_frame_offsets
            )
            future_cameras = select_future_camera_features(targets, requested_offsets)

            # Encode EMA targets once; reuse for future_loss and bi-anchor.
            bi_anchor_enabled = getattr(config, "posttraj_bi_anchor_jepa_enabled", False)
            if bi_anchor_enabled:
                from .posttraj_future.multihorizon import (
                    encode_multihorizon_targets,
                    multihorizon_loss,
                )
                encoded_targets_shared = encode_multihorizon_targets(
                    self._pad_model, pred, future_cameras, requested_offsets
                )
                future_loss, future_matched_index, matched_distance, horizon_losses = multihorizon_loss(
                    self._pad_model, pred, proposals, target_trajectory,
                    future_cameras, requested_offsets,
                    config.posttraj_future_layernorm_target,
                    encoded_targets=encoded_targets_shared,
                )
            else:
                from .posttraj_future.multihorizon import multihorizon_loss
                future_loss, future_matched_index, matched_distance, horizon_losses = multihorizon_loss(
                    self._pad_model, pred, proposals, target_trajectory,
                    future_cameras, requested_offsets,
                    config.posttraj_future_layernorm_target,
                )
            future_matched_distance = matched_distance.detach().mean()
            pred["future_matched_index"] = future_matched_index
            loss = loss + config.posttraj_future_loss_weight * future_loss

        # Bi-anchor JEPA loss (M2-A, Stage 1 / joint).
        bi_anchor_jepa_loss = loss.new_zeros(())
        bi_anchor_path_loss = loss.new_zeros(())
        bi_anchor_horizon_losses = []
        bi_anchor_radius1 = loss.new_zeros(())
        bi_anchor_radius2 = loss.new_zeros(())
        bi_anchor_synthetic_rate = loss.new_zeros(())
        bi_anchor_opposite_rate = loss.new_zeros(())
        if getattr(config, "posttraj_bi_anchor_jepa_enabled", False):
            if encoded_targets_shared is None:
                raise RuntimeError(
                    "bi-anchor JEPA requires posttraj_future_enabled and "
                    "future_camera_features"
                )
            from .posttraj_future.multihorizon import bi_anchor_multihorizon_loss
            bi_out = bi_anchor_multihorizon_loss(
                self._pad_model,
                pred,
                target_trajectory.to(pred["future_scene_map"].device),
                encoded_targets_shared,
                requested_offsets,
                r1=(config.posttraj_bi_anchor_r1_min, config.posttraj_bi_anchor_r1_max),
                r2=(config.posttraj_bi_anchor_r2_min, config.posttraj_bi_anchor_r2_max),
                normalize=config.posttraj_future_layernorm_target,
            )
            bi_anchor_jepa_loss = bi_out.jepa_loss
            bi_anchor_path_loss = bi_out.path_loss
            bi_anchor_horizon_losses = bi_out.horizon_losses
            bi_anchor_radius1 = bi_out.radius[0]
            bi_anchor_radius2 = bi_out.radius[1]
            bi_anchor_synthetic_rate = bi_out.synthetic_rate
            bi_anchor_opposite_rate = bi_out.opposite_rate
            loss = (
                loss
                + config.posttraj_bi_anchor_jepa_weight * bi_anchor_jepa_loss
                + config.posttraj_bi_anchor_path_weight * bi_anchor_path_loss
            )

        # Manifold distillation loss (M1).
        distill_loss = loss.new_zeros(())
        distill_weight = float(getattr(config, "posttraj_manifold_distill_weight", 0.0))
        if distill_weight > 0 and "manifold_teacher_tokens" in pred:
            from .posttraj_future.manifold_losses import manifold_distill_loss
            state = pred.get("manifold_state")
            if state is not None:
                distill_loss = manifold_distill_loss(
                    pred["candidate_future_tokens"],
                    pred["manifold_teacher_tokens"],
                    state.rollout.kmedoids.is_medoid,
                )
                loss = loss + distill_weight * distill_loss

        # M2 tangent scorer distillation loss (teacher = legacy P_base scorer).
        tangent_distill_weight = float(getattr(config, "posttraj_tangent_scorer_distill_weight", 0.0))
        tangent_distill_loss = loss.new_zeros(())
        if tangent_distill_weight > 0 and "tangent_teacher_logits" in pred:
            teacher_logits = pred["tangent_teacher_logits"].float()
            student_logit = pred["pred_logit"].float()
            tangent_distill_loss = F.binary_cross_entropy_with_logits(
                student_logit,
                torch.sigmoid(teacher_logits).detach(),
                reduction="mean",
            )
            loss = loss + tangent_distill_weight * tangent_distill_loss

        anchor_final_loss = loss.new_zeros(())
        anchor_distance = loss.new_zeros(())
        anchor_score_gap = loss.new_zeros(())
        anchor_local_hard_count = loss.new_zeros(())
        anchor_local_distance = loss.new_zeros(())
        anchor_local_score_gap = loss.new_zeros(())
        anchor_high_safe_count = loss.new_zeros(())
        anchor_medium_count = loss.new_zeros(())
        anchor_noc_failure_count = loss.new_zeros(())
        anchor_dac_failure_count = loss.new_zeros(())
        anchor_ttc_only_count = loss.new_zeros(())
        anchor_final_bce = loss.new_zeros(())
        anchor_safety = zero_safety_hard_output(loss.new_zeros(()))
        anchor_safe_rank = zero_safe_final_ranking_output(
            loss.new_zeros(())
        )
        joint_anchor_weight = loss.new_tensor(
            self._posttraj_joint_anchor_weight
        )
        # Manifold cf / delta-norm log keys.
        pad_cf_loss = loss.new_zeros(())
        pad_cf_antisym_loss = loss.new_zeros(())
        pad_cf_flip_rate = loss.new_zeros(())
        pad_dz_local = loss.new_zeros(())
        pad_dz_balanced = loss.new_zeros(())
        if config.posttraj_joint_enabled and self._posttraj_joint_anchor_weight > 0:
            anchor_output = self.posttraj_anchor_loss(
                targets, pred, target_scores
            )
            anchor_final_loss = anchor_output.final_loss
            anchor_distance = anchor_output.distance
            anchor_score_gap = anchor_output.score_gap
            anchor_local_hard_count = anchor_output.local_hard_count
            anchor_local_distance = anchor_output.local_distance
            anchor_local_score_gap = anchor_output.local_score_gap
            anchor_high_safe_count = anchor_output.high_safe_count
            anchor_medium_count = anchor_output.medium_count
            anchor_noc_failure_count = anchor_output.noc_failure_count
            anchor_dac_failure_count = anchor_output.dac_failure_count
            anchor_ttc_only_count = anchor_output.ttc_only_count
            anchor_final_bce = anchor_final_loss

            # Manifold cf losses.
            cf_weight = float(getattr(config, "posttraj_cf_delta_align_weight", 0.0))
            antisym_weight = float(getattr(config, "posttraj_cf_antisym_weight", 0.0))
            if cf_weight > 0 and anchor_output.cf_delta_loss is not None:
                pad_cf_loss = anchor_output.cf_delta_loss
                loss = loss + cf_weight * pad_cf_loss
            if antisym_weight > 0 and anchor_output.cf_antisym_loss is not None:
                pad_cf_antisym_loss = anchor_output.cf_antisym_loss
                loss = loss + antisym_weight * pad_cf_antisym_loss
            if anchor_output.cf_safety_flip_rate is not None:
                pad_cf_flip_rate = anchor_output.cf_safety_flip_rate
            if anchor_output.delta_z_norm_local_hard is not None:
                pad_dz_local = anchor_output.delta_z_norm_local_hard
            if anchor_output.delta_z_norm_balanced is not None:
                pad_dz_balanced = anchor_output.delta_z_norm_balanced
            if config.posttraj_safety_hard_enabled:
                anchor_safety = safety_hard_loss(
                    anchor_output.logits,
                    anchor_output.target_scores,
                    safety_threshold=config.posttraj_safety_threshold,
                    unsafe_final_weight=joint_unsafe_final_weight,
                    topk=config.posttraj_safety_rank_topk,
                    margin=config.posttraj_safety_rank_margin,
                )
                anchor_final_loss = anchor_safety.weighted_final_loss
            if joint_safe_final_rank_weight > 0.0:
                anchor_safe_rank = safe_final_ranking_loss(
                    anchor_output.logits,
                    anchor_output.target_scores,
                    safety_threshold=config.posttraj_safety_threshold,
                    topk=config.posttraj_safe_final_rank_topk,
                    score_gap=config.posttraj_safe_final_rank_score_gap,
                    margin_cap=config.posttraj_safe_final_rank_margin_cap,
                )
            loss = loss + joint_anchor_weight * anchor_final_loss

        safety_rank_loss = (
            joint_safety_scale * generated_safety.rank_loss
            + joint_anchor_weight * anchor_safety.rank_loss
        )
        safe_final_rank_loss = (
            joint_safety_scale * generated_safe_rank.loss
            + joint_anchor_weight * anchor_safe_rank.loss
        )
        loss = (
            loss
            + joint_safety_rank_weight * safety_rank_loss
            + joint_safe_final_rank_weight * safe_final_rank_loss
        )

        pdm_score = pred["pdm_score"].detach()
        top_proposals = torch.argmax(pdm_score, dim=1)
        score = final_scores[np.arange(len(final_scores)), top_proposals].mean()
        best_score = best_scores.mean()

        loss_dict = {
            "loss": loss,
            "trajectory_loss": trajectory_loss,
            'sub_score_loss': sub_score_loss,
            "sub_score_loss_contribution": (
                config.sub_score_weight * sub_score_loss
            ),
            'final_score_loss': generated_final_objective,
            "generated_final_bce": final_score_loss,
            'pred_ce_loss': pred_ce_loss,
            'pred_l1_loss': pred_l1_loss,
            'pred_area_loss': pred_area_loss,
            "inter_loss0": inter_loss0,
            # "inter_loss1": inter_loss1,
            "inter_loss": inter_loss,
            "min_loss0": min_loss0,
            # "min_loss1": min_loss1,
            "min_loss": min_loss,
            "score": score,
            "best_score": best_score,
            "future_loss": future_loss,
            **{f"future_loss_h{j+1}": value for j, value in enumerate(horizon_losses)},
            "future_matched_distance": future_matched_distance,
            "joint_anchor_weight": joint_anchor_weight,
            "joint_safety_scale": joint_safety_scale,
            "joint_unsafe_final_weight": loss.new_tensor(
                joint_unsafe_final_weight
            ),
            "joint_safety_rank_weight": loss.new_tensor(
                joint_safety_rank_weight
            ),
            "joint_safe_final_rank_weight": loss.new_tensor(
                joint_safe_final_rank_weight
            ),
            "anchor_final_loss": anchor_final_loss,
            "anchor_final_bce": anchor_final_bce,
            "anchor_distance": anchor_distance,
            "anchor_score_gap": anchor_score_gap,
            "anchor_local_hard_count": anchor_local_hard_count,
            "anchor_local_distance": anchor_local_distance,
            "anchor_local_score_gap": anchor_local_score_gap,
            "anchor_high_safe_count": anchor_high_safe_count,
            "anchor_medium_count": anchor_medium_count,
            "anchor_noc_failure_count": anchor_noc_failure_count,
            "anchor_dac_failure_count": anchor_dac_failure_count,
            "anchor_ttc_only_count": anchor_ttc_only_count,
            "safety_hard_rank_loss": safety_rank_loss,
            "safe_final_rank_loss": safe_final_rank_loss,
            "generated_safe_final_rank_pair_count": (
                generated_safe_rank.pair_count
            ),
            "generated_safe_final_rank_accuracy": (
                generated_safe_rank.accuracy
            ),
            "anchor_safe_final_rank_pair_count": (
                anchor_safe_rank.pair_count
            ),
            "anchor_safe_final_rank_accuracy": anchor_safe_rank.accuracy,
            "generated_safety_rank_pair_count": generated_safety.pair_count,
            "generated_safety_rank_accuracy": generated_safety.rank_accuracy,
            "generated_unsafe_fraction": generated_safety.unsafe_fraction,
            "generated_unsafe_in_pred_topk": (
                generated_safety.unsafe_in_pred_topk
            ),
            "generated_selected_unsafe_rate": (
                generated_safety.selected_unsafe_rate
            ),
            "anchor_safety_rank_pair_count": anchor_safety.pair_count,
            "anchor_safety_rank_accuracy": anchor_safety.rank_accuracy,
            "anchor_unsafe_fraction": anchor_safety.unsafe_fraction,
            "anchor_unsafe_in_pred_topk": anchor_safety.unsafe_in_pred_topk,
            "anchor_selected_unsafe_rate": (
                anchor_safety.selected_unsafe_rate
            ),
        }

        # Manifold-specific log keys (only when features enabled).
        loss_dict.update(self._manifold_diag_keys(pred, config, loss))
        if getattr(config, "posttraj_bi_anchor_jepa_enabled", False):
            loss_dict["bi_anchor_jepa_loss"] = bi_anchor_jepa_loss
            loss_dict["bi_anchor_path_loss"] = bi_anchor_path_loss
            for j, hl in enumerate(bi_anchor_horizon_losses):
                loss_dict[f"bi_anchor_jepa_loss_h{j + 1}"] = hl
            loss_dict["bi_anchor_radius1"] = bi_anchor_radius1
            loss_dict["bi_anchor_radius2"] = bi_anchor_radius2
            loss_dict["bi_anchor_synthetic_rate"] = bi_anchor_synthetic_rate
            loss_dict["bi_anchor_opposite_rate"] = bi_anchor_opposite_rate
        if distill_weight > 0:
            loss_dict["manifold_distill_loss"] = distill_loss
        if tangent_distill_weight > 0:
            loss_dict["tangent_scorer_distill_loss"] = tangent_distill_loss
        cf_weight_p = float(getattr(config, "posttraj_cf_delta_align_weight", 0.0))
        antisym_weight_p = float(getattr(config, "posttraj_cf_antisym_weight", 0.0))
        if cf_weight_p > 0:
            loss_dict["cf_delta_loss"] = pad_cf_loss
            loss_dict["cf_safety_flip_rate"] = pad_cf_flip_rate
            loss_dict["delta_z_norm_local_hard"] = pad_dz_local
            loss_dict["delta_z_norm_balanced"] = pad_dz_balanced
        if antisym_weight_p > 0:
            loss_dict["cf_antisym_loss"] = pad_cf_antisym_loss

        if config.b2d and config.b2d_expert_selection:
            from .score_module.b2d_expert_objective import matching_classification_loss
            matching_ce = matching_classification_loss(pred['pred_logit'][..., -1], final_scores)
            if pred['pred_logit2'] is not None:
                matching_ce = .5 * (matching_ce + matching_classification_loss(pred['pred_logit2'][..., -1], final_scores))
            loss_dict['matching_ce_loss'] = matching_ce
            loss_dict['loss'] = loss_dict['loss'] + config.b2d_matching_ce_weight * matching_ce
        return loss_dict

    def compute_loss(
            self,
            features: Dict[str, torch.Tensor],
            targets: Dict[str, torch.Tensor],
            pred: Dict[str, torch.Tensor],
    ) -> Dict:
        return self.pad_loss(targets, pred, self._config)

    def get_optimizers(self):
        # Collect manifold parameter ids for splitting.
        manifold_params = []
        manifold_param_ids = set()
        for name, param in self._pad_model.named_parameters():
            if any(name.startswith(px) for px in MANIFOLD_PARAM_PREFIXES):
                manifold_params.append(param)
                manifold_param_ids.add(id(param))

        lr_scale = float(getattr(self._config, "posttraj_manifold_lr_scale", 1.0))
        if self._config.freeze_encoder or self._config.use_lora:
            non_manifold_trainable = [
                p for p in self._pad_model.parameters()
                if p.requires_grad and id(p) not in manifold_param_ids
            ]
            groups = [
                {'params': non_manifold_trainable, 'lr': self._lr},
            ]
            if manifold_params:
                groups.append({
                    'params': manifold_params,
                    'lr': self._lr * lr_scale,
                    'lr_scale': lr_scale,
                })
            return torch.optim.Adam(groups, lr=self._lr)

        # E2E: backbone with encoder_lr_scale, rest with full lr.
        backbone_params = list(self._pad_model._backbone.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        non_backbone_non_manifold = [
            p for n, p in self._pad_model.named_parameters()
            if 'backbone' not in n and id(p) not in manifold_param_ids
        ]
        groups = [
            {
                'params': backbone_params,
                'lr': self._config.encoder_lr_scale * self._lr,
            },
            {
                'params': non_backbone_non_manifold,
                'lr': self._lr,
            },
        ]
        if manifold_params:
            groups.append({
                'params': manifold_params,
                'lr': self._lr * lr_scale,
                'lr_scale': lr_scale,
            })
        return torch.optim.Adam(groups, lr=self._lr)

    def update_future_target_ema(self) -> None:
        if not self._cache_data:
            self._pad_model.update_future_target_ema()

    def get_training_callbacks(self):
        callbacks = []
        if (
            self._config.posttraj_future_enabled
            and not self._config.posttraj_stage2_enabled
        ):
            callbacks.append(FutureTargetEMACallback())
        if self._config.posttraj_joint_enabled:
            callbacks.append(PostTrajJointWeightCallback())
        if (
            self._config.posttraj_stage2_enabled
            and self._config.posttraj_stage2_schedule_enabled
        ):
            callbacks.append(PostTrajStage2ScheduleCallback())
        return callbacks
