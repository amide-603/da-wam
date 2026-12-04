import copy
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from .score_module.scorer import Scorer
from .traj_refiner import Traj_refiner
from .bevformer.simple_image_encoder import ImgEncoder
from .bevformer.transformer_decoder import MLP
from .drive_jepa_config import DriveJEPAConfig
from .posttraj_future import PostTrajectoryFutureHead, PostTrajectoryScorer
from .rz_deltawam import (
    QuotaAndLatentAggregator,
    RZJEPADenseDecoder,
    RiskZoneDecoder,
    Stage2HolisticArbitrator,
    SweptTubeRouter,
    ZoneLocalManifoldWorldModel,
)


class DriveJEPAModel(nn.Module):
    def __init__(self, config: DriveJEPAConfig):
        super().__init__()
        self._config = config
        self.poses_num=config.num_poses
        self.state_size=3

        if config.posttraj_future_enabled:
            offsets = tuple(
                int(value)
                for value in config.posttraj_future_frame_offsets
            )
            if offsets not in ((1,), (1, 2), (1, 2, 3), (1, 2, 3, 4)):
                raise ValueError(
                    "post-trajectory horizons must be contiguous offsets 1..H, H<=4"
                )
            if config.posttraj_scorer_temporal_layers <= 0:
                raise ValueError(
                    "posttraj_scorer_temporal_layers must be positive"
                )
            if (
                config.posttraj_full_candidate_latent
                and offsets != (1,)
            ):
                raise ValueError(
                    "full-candidate latent mode currently requires the "
                    "single [t,t+0.5] target"
                )

        self._backbone = ImgEncoder(config)

        if config.posttraj_future_enabled:
            self._ema_target_backbone = copy.deepcopy(self._backbone)
            self._freeze_future_target_ema()

        self.command_num=config.command_num

        self.hist_encoding = nn.Linear(7 + config.command_num if config.b2d else 11, config.tf_d_model)

        self.init_feature = nn.Embedding(self.poses_num * config.proposal_num, config.tf_d_model)

        ref_num=config.ref_num

        shared_refiner=Traj_refiner(config)

        self._trajectory_head=nn.ModuleList([shared_refiner for _ in range(ref_num) ] )

        if config.rz_deltawam_enabled:
            self._future_predictor = RZJEPADenseDecoder(
                dim=config.tf_d_model,
                num_poses=config.num_poses,
                spatial_hw=(16, 32),
                num_heads=config.tf_num_head,
                ffn_dim=config.tf_d_ffn,
                full_decoder_layers=config.posttraj_future_full_decoder_layers,
                dropout=config.tf_dropout,
                enable_future_decoder=config.posttraj_future_enabled,
            )
            self.rz_zone_decoder = RiskZoneDecoder(config)
            self.rz_router = SweptTubeRouter(config)
            self.rz_wm = ZoneLocalManifoldWorldModel(config)
            self.rz_aggregator = QuotaAndLatentAggregator(config)
            self.rz_stage2 = Stage2HolisticArbitrator(config)
            if config.agent_pred and not config.rz_freeze_generator:
                self.rz_pred_col_agent = MLP(
                    config.tf_d_model, config.tf_d_ffn, 2 * (6 if config.b2d else 40) * 9
                )
            if config.area_pred and not config.rz_freeze_generator:
                self.rz_pred_area = MLP(config.tf_d_model, config.tf_d_ffn, 2 if config.b2d else 5 * 2)
            if config.rz_freeze_backbone_all:
                self._backbone.use_grid_mask = False
                self._backbone.requires_grad_(False).eval()
            if config.rz_freeze_generator:
                for generator_module in (self.hist_encoding, self.init_feature, self._trajectory_head):
                    generator_module.requires_grad_(False).eval()
        elif config.posttraj_future_enabled:
            self._future_predictor = PostTrajectoryFutureHead(
                dim=config.tf_d_model,
                num_poses=config.num_poses,
                spatial_hw=(16, 32),
                num_heads=config.tf_num_head,
                ffn_dim=config.tf_d_ffn,
                candidate_layers=config.posttraj_future_candidate_layers,
                full_decoder_layers=(
                    config.posttraj_future_full_decoder_layers
                ),
                decode_all_candidates=(
                    config.posttraj_full_candidate_latent
                ),
                dropout=config.tf_dropout,
            )
            self.scorer = PostTrajectoryScorer(config)
        else:
            self.scorer = Scorer(config)

        self.b2d=config.b2d
        self.transform = self.make_transform()

    def make_transform(self):
        normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        return transforms.Compose([normalize])

    @staticmethod
    def _image_feature_to_map(image_feature: tuple) -> torch.Tensor:
        """Recover ``[B,D,16,32]`` from PB-G's BEVFormer tuple."""
        flat_feature = image_feature[0]
        if flat_feature.ndim != 4 or flat_feature.shape[0] != 1:
            raise ValueError(
                "PB-G image feature must be [1,HW,B,D], got "
                f"{tuple(flat_feature.shape)}"
            )
        tokens = flat_feature[0]  # [HW,B,D]
        if tokens.shape[0] != 16 * 32:
            raise ValueError(
                f"expected 512 image tokens, got {tokens.shape[0]}"
            )
        return tokens.permute(1, 2, 0).reshape(
            tokens.shape[1], tokens.shape[2], 16, 32
        )

    def has_future_target_ema(self) -> bool:
        return hasattr(self, "_ema_target_backbone")

    def _freeze_future_target_ema(self) -> None:
        if self._config.rz_deltawam_enabled:
            self._ema_target_backbone.use_grid_mask = False
        for parameter in self._ema_target_backbone.parameters():
            parameter.requires_grad = False
        self._ema_target_backbone.eval()

    @torch.no_grad()
    def update_future_target_ema(self) -> None:
        if not self.has_future_target_ema():
            return
        decay = float(self._config.posttraj_future_ema_decay)
        online_parameters = dict(self._backbone.named_parameters())
        for name, target_parameter in self._ema_target_backbone.named_parameters():
            target_parameter.mul_(decay).add_(
                online_parameters[name], alpha=1.0 - decay
            )
        online_buffers = dict(self._backbone.named_buffers())
        for name, target_buffer in self._ema_target_backbone.named_buffers():
            if name in online_buffers:
                target_buffer.copy_(online_buffers[name])
        self._ema_target_backbone.eval()

    @torch.no_grad()
    def encode_future_target(self, camera_pair: torch.Tensor) -> torch.Tensor:
        if not self.has_future_target_ema():
            raise RuntimeError("post-trajectory EMA target is disabled")
        self._ema_target_backbone.eval()
        target_feature = self._ema_target_backbone(
            camera_pair, img_metas={}
        )
        return self._image_feature_to_map(target_feature)

    def predict_matched_future_latent(
        self,
        scene_map: torch.Tensor,
        candidate_future_tokens: torch.Tensor,
        proposals: torch.Tensor,
        target_trajectory: torch.Tensor,
        horizon_offset: int = 1,
    ):
        return self._future_predictor.decode_matched_latent(
            scene_map,
            candidate_future_tokens,
            proposals,
            target_trajectory,
            horizon_offset=horizon_offset,
        )

    def score_external_trajectories(
        self,
        trajectories: torch.Tensor,
        scene_map: torch.Tensor,
        ego_status: torch.Tensor = None,
    ) -> torch.Tensor:
        """Counterfactual-ready scorer path with no generator gradients."""
        if self._config.rz_deltawam_enabled:
            trajectories, scene_map = trajectories.detach(), scene_map.detach()
            if ego_status is None:
                ego_status = scene_map.new_zeros(scene_map.shape[0], self.hist_encoding.in_features)
            scene_tokens = self._future_predictor._scene_tokens(scene_map)
            _, _, _, aggregated = self._run_rz_rollouts(
                trajectories, scene_map, scene_tokens, ego_status.detach()
            )
            return self.rz_stage2.score_external(
                trajectories, scene_map, scene_tokens, aggregated["z_bar_all"],
                aggregated["stage1_utility_logit"], aggregated["stage1_bottleneck"],
            )
        if not self._config.posttraj_future_enabled:
            raise RuntimeError("post-trajectory future path is disabled")
        trajectories = trajectories.detach()
        scene_map = scene_map.detach()
        pose_tokens = self.scorer.external_pose_tokens(
            trajectories, scene_map
        )
        future_tokens = self._future_predictor.predict_candidate_tokens(
            scene_map, trajectories, pose_tokens
        )
        full_latents = None
        if self._config.posttraj_full_candidate_latent:
            full_latents = self._future_predictor.decode_all_latents(
                scene_map, future_tokens
            )
        return self.scorer.score_external(
            trajectories, scene_map, future_tokens, full_latents
        )

    def load_rz_warmstart_checkpoint(self, ckpt_path: str) -> None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_sd = ckpt.get("state_dict", ckpt)
        sd = {}
        for k, v in raw_sd.items():
            if k.startswith("agent._pad_model."):
                sd[k[len("agent._pad_model."):]] = v
            elif k.startswith("_pad_model."):
                sd[k[len("_pad_model."):]] = v
            else:
                sd[k] = v

        target_P = self._config.proposal_num
        poses_num = self.poses_num
        gen = torch.Generator(device="cpu").manual_seed(20260815)

        # 1. Expand init_feature.weight: [32*8, 256] -> [256*8, 256]
        if "init_feature.weight" in sd and sd["init_feature.weight"].shape[0] != target_P * poses_num:
            w_old = sd["init_feature.weight"].reshape(-1, poses_num, self._config.tf_d_model)  # [32, 8, 256]
            old_P = w_old.shape[0]
            rep = (target_P + old_P - 1) // old_P
            w_new = w_old.repeat(rep, 1, 1)[:target_P].clone()
            if target_P > old_P:
                noise = torch.randn(w_new[old_P:].shape, generator=gen, dtype=w_new.dtype)
                w_new[old_P:] = w_new[old_P:] + noise * (0.15 * w_old.std().clamp(min=1e-4))
            sd["init_feature.weight"] = w_new.reshape(target_P * poses_num, self._config.tf_d_model)

        # 2. Expand shared Bev_refiner.positional_encoding.row_embed.weight: [32, 128] -> [256, 128]
        row_keys = [k for k in sd.keys() if k.endswith("Bev_refiner.positional_encoding.row_embed.weight")]
        if row_keys and sd[row_keys[0]].shape[0] != target_P:
            r_old = sd[row_keys[0]]  # [32, 128]
            old_P = r_old.shape[0]
            rep = (target_P + old_P - 1) // old_P
            r_new = r_old.repeat(rep, 1)[:target_P].clone()
            if target_P > old_P:
                noise = torch.randn(r_new[old_P:].shape, generator=gen, dtype=r_new.dtype)
                r_new[old_P:] = r_new[old_P:] + noise * (0.15 * r_old.std().clamp(min=1e-4))
            for rk in row_keys:
                sd[rk] = r_new.clone()

        # 3. Filter strictly to matching shapes in current model (skips legacy scorer.* & candidate_decoder.*)
        own_sd = self.state_dict()
        filtered = {
            k: v for k, v in sd.items()
            if k in own_sd and own_sd[k].shape == v.shape
        }
        backbone_keys = [k for k in own_sd.keys() if k.startswith("_backbone.")]
        missing_backbone = [k for k in backbone_keys if k not in filtered]
        if missing_backbone:
            raise RuntimeError(f"Warm-start missed {len(missing_backbone)} _backbone keys: {missing_backbone[:5]}")
        # Pre-RZ checkpoints may predate the EMA teacher. Fill any absent
        # EMA weights from the corresponding loaded online weights.
        for key in own_sd:
            if key.startswith("_ema_target_backbone.") and key not in filtered:
                online_key = key.replace("_ema_target_backbone.", "_backbone.", 1)
                filtered[key] = filtered[online_key]
        self.load_state_dict(filtered, strict=False)

    def recompute_expert_non_zero_delta(
        self,
        proposals: torch.Tensor,
        kv_mem: torch.Tensor,
        primary_group_idx: torch.Tensor,
        i_exp: torch.Tensor,
        min_delta_m: float = 0.15,
    ) -> torch.Tensor:
        return self.rz_wm.recompute_expert_non_zero_delta(
            proposals, kv_mem, primary_group_idx, i_exp, min_delta_m
        )

    def _run_rz_rollouts(self, proposals, scene_map, scene_tokens, ego_status):
        zones = self.rz_zone_decoder(scene_map, scene_tokens, ego_status)
        route = self.rz_router(
            proposals, zones["R_static"], zones["pi_static"], zones["R_dyn"], zones["pi_dyn"]
        )
        wm = self.rz_wm(
            proposals, zones["kv_mem"], zones["r_zone_all"], route["group_traj_idx"],
            route["group_valid_mask"], route["is_hard_neg_anchor"],
        )
        aggregated = self.rz_aggregator(
            wm["z_full"], wm["z_base"], wm["delta_xy_norm"], wm["stage1_logits"],
            wm["s_stage1_raw"], route["phi_risk"], route["route_mask"], route["primary_group_idx"],
            route["group_traj_idx"], route["group_valid_mask"], route["is_hard_neg_anchor"],
            route["evaluated_in_group"],
        )
        return zones, route, wm, aggregated

    def _forward_rz(self, output, bev_feature, scene_map, ego_status, current_frame):
        proposals = output["proposals"]
        batch, count, poses = proposals.shape[:3]
        scene_tokens = self._future_predictor._scene_tokens(scene_map)
        zones, route, wm, aggregated = self._run_rz_rollouts(proposals, scene_map, scene_tokens, ego_status)
        pose_tokens = bev_feature.reshape(batch, count, poses, self._config.tf_d_model)
        trajectory_inputs = proposals.detach() if self._config.posttraj_detach_trajectory_inputs else proposals
        elite_logits, pred_logit, pdm_score = self.rz_stage2(
            trajectory_inputs, pose_tokens, scene_tokens, aggregated["z_bar_all"],
            aggregated["elite_idx"], aggregated["elite_s1_logit"], aggregated["elite_s1_min_prob"],
        )
        pred_agents_states = None
        pred_area_logit = None
        if self.training and not self._config.rz_freeze_generator:
            if self._config.agent_pred:
                collision_steps = 6 if self.b2d else 40
                pred_agents_states = self.rz_pred_col_agent(pose_tokens.amax(dim=2)).reshape(
                    batch, count, collision_steps, 2, 9
                )
            if self._config.area_pred:
                pred_area_logit = self.rz_pred_area(bev_feature).reshape(batch, count, -1, 2)
        batch_idx = torch.arange(batch, device=proposals.device)
        output.update(
            pred_logit=pred_logit,
            pred_logit2=None,
            pred_agents_states=pred_agents_states,
            pred_area_logit=pred_area_logit,
            bev_semantic_map=None,
            agent_states=None,
            agent_labels=None,
            pdm_score=pdm_score,
            trajectory=proposals[batch_idx, pdm_score.argmax(dim=1)],
            rz_kv_mem=zones["kv_mem"],
            rz_primary_group=route["primary_group_idx"],
            rz_evaluated_mask=aggregated["evaluated_mask"],
            rz_delta_eff=aggregated["delta_eff"],
            rz_zone_dec=zones,
            rz_route=route,
            rz_stage1_logits=wm["stage1_logits"],
            rz_elite_idx=aggregated["elite_idx"],
            rz_elite_logits=elite_logits,
        )
        if self._config.posttraj_future_enabled:
            output.update(
                candidate_future_tokens=aggregated["z_bar_all"],
                future_scene_map=scene_map,
                future_target_current_frame=current_frame.detach(),
            )
        if self._config.posttraj_joint_enabled:
            output.update(future_scene_map=scene_map, rz_ego_status=ego_status)
        return output

    def configure_posttraj_stage2_trainable(self) -> None:
        """Freeze Stage A and open only scorer/candidate-future parameters."""
        if not self._config.posttraj_future_enabled:
            raise RuntimeError("PostTraj Stage 2 requires the future path")
        for parameter in self.parameters():
            parameter.requires_grad = False

        # The final scorer is the deployment head. Agent/area auxiliaries are
        # intentionally excluded from Stage 2 supervision and optimization.
        for name, parameter in self.scorer.named_parameters():
            if not name.startswith(("pred_col_agent.", "pred_area.")):
                parameter.requires_grad = True

        candidate_prefixes = (
            "scene_norm.",
            "scene_pos",
            "native_query_norm.",
            "trajectory_embed.",
            "query_fuse.",
            "temporal_pos",
            "candidate_decoder.",
            "candidate_norm.",
        )
        for name, parameter in self._future_predictor.named_parameters():
            if name.startswith(candidate_prefixes):
                parameter.requires_grad = True

        trainable = [name for name, p in self.named_parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("PostTraj Stage 2 has no trainable parameters")
        if any(
            name.startswith(
                ("_backbone.", "_ema_target_backbone.", "_trajectory_head.")
            )
            for name in trainable
        ):
            raise AssertionError("Stage 2 opened a frozen generator parameter")
        if any("_future_predictor.full_" in name for name in trainable):
            raise AssertionError("Stage 2 opened the full latent decoder")

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        features['lidar2img'] = features['lidar2img'][:, 1:2]
        ego_status: torch.Tensor = features["ego_status"][:,-1]
        
        cam_f_2 = features['camera_feature_2']
        cam_f_1 = features['camera_feature_1']
        cam_f_2 = self.transform(cam_f_2)
        cam_f_1 = self.transform(cam_f_1)
        camera_feature = torch.cat([cam_f_2[:, None], cam_f_1[:, None]], dim=1)

        batch_size = ego_status.shape[0]

        if self.b2d and not self._config.b2d_expert_selection:
            ego_status = ego_status.clone()
            ego_status[:,1:3]=0

        image_feature = self._backbone(camera_feature,img_metas=features)  # b,64,64,64
        scene_map = None
        if self._config.posttraj_future_enabled or self._config.rz_deltawam_enabled:
            scene_map = self._image_feature_to_map(image_feature)

        output={}

        ego_feature=self.hist_encoding(ego_status)[:,None]

        bev_feature =ego_feature+self.init_feature.weight[None]

        proposal_list = []

        for i, refine in enumerate(self._trajectory_head):
            bev_feature, proposal_list = refine(bev_feature, proposal_list,image_feature)

        proposals=proposal_list[-1]

        output["proposals"] = proposals
        output["proposal_list"] = proposal_list

        if self._config.rz_deltawam_enabled:
            return self._forward_rz(output, bev_feature, scene_map, ego_status, cam_f_1)

        if self._config.posttraj_future_enabled:
            proposal_inputs = (
                proposals.detach()
                if self._config.posttraj_detach_trajectory_inputs
                else proposals
            )
            pose_tokens = bev_feature.reshape(
                batch_size,
                self._config.proposal_num,
                self._config.num_poses,
                self._config.tf_d_model,
            )
            candidate_future_tokens = (
                self._future_predictor.predict_candidate_tokens(
                    scene_map,
                    proposal_inputs,
                    pose_tokens,
                )
            )
            output["candidate_future_tokens"] = candidate_future_tokens
            candidate_full_latents = None
            if self._config.posttraj_full_candidate_latent:
                candidate_full_latents = (
                    self._future_predictor.decode_all_latents(
                        scene_map, candidate_future_tokens
                    )
                )
                output["candidate_full_latents"] = candidate_full_latents
            output["future_scene_map"] = scene_map
            output["future_target_current_frame"] = cam_f_1.detach()
            scorer_output = self.scorer(
                proposal_inputs,
                bev_feature,
                scene_map,
                candidate_future_tokens,
                candidate_full_latents,
            )
        else:
            scorer_output = self.scorer(proposals, bev_feature)

        (
            pred_logit,
            pred_logit2,
            pred_agents_states,
            pred_area_logit,
            bev_semantic_map,
            agent_states,
            agent_labels,
        ) = scorer_output

        output["pred_logit"]=pred_logit
        output["pred_logit2"]=pred_logit2
        output["pred_agents_states"]=pred_agents_states
        output["pred_area_logit"]=pred_area_logit
        output["bev_semantic_map"]=bev_semantic_map
        output["agent_states"]=agent_states
        output["agent_labels"]=agent_labels

        if pred_logit2 is not None:
            pdm_score=(torch.sigmoid(pred_logit)+torch.sigmoid(pred_logit2))[:,:,-1]/2
        else:
            pdm_score=torch.sigmoid(pred_logit)[:,:,-1]

        token = torch.argmax(pdm_score, dim=1)
        trajectory = proposals[torch.arange(batch_size), token]

        output["trajectory"] = trajectory
        output["pdm_score"] = pdm_score

        return output

    def train(self, mode: bool = True):
        super().train(mode)
        if self.has_future_target_ema():
            self._ema_target_backbone.eval()
        if mode and self._config.rz_deltawam_enabled:
            if self._config.rz_freeze_backbone_all:
                self._backbone.eval()
            if self._config.rz_freeze_generator:
                self._trajectory_head.eval()
        if mode and self._config.posttraj_stage2_enabled and not self._config.rz_deltawam_enabled:
            self._backbone.eval()
            self._trajectory_head.eval()
            self._future_predictor.full_decoder.eval()
            self._future_predictor.full_norm.eval()
        return self
