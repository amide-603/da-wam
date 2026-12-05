import copy
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from .score_module.scorer import Scorer
from .traj_refiner import Traj_refiner
from .bevformer.simple_image_encoder import ImgEncoder
from .bevformer.transformer_decoder import MLP
from .drive_jepa_config import DriveJEPAConfig, validate_manifold_config
from .posttraj_future import (
    PostTrajectoryFutureHead,
    PostTrajectoryScorer,
    MANIFOLD_PARAM_PREFIXES,
    AnchorScoreOutput,
    ManifoldState,
    gather_rows,
)


class DriveJEPAModel(nn.Module):
    def __init__(self, config: DriveJEPAConfig):
        super().__init__()
        # Validate manifold config upfront – raises ValueError on illegal combos.
        validate_manifold_config(config)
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
            # §1 rule 5: full-candidate + non-trivial offsets requires manifold.
            # validate_manifold_config already enforces this; keep check for
            # clarity when manifold is off.
            if (
                config.posttraj_full_candidate_latent
                and offsets != (1,)
                and not config.posttraj_manifold_delta_enabled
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

        if config.posttraj_future_enabled:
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
                # Manifold-delta world model (M1) kwargs.  All default to
                # disabled so the legacy path is bit-exact when off.
                manifold_enabled=config.posttraj_manifold_delta_enabled,
                num_medoids=config.posttraj_manifold_num_medoids,
                delta_layers=config.posttraj_manifold_delta_layers,
                lowrank_dim=config.posttraj_manifold_lowrank_dim,
                kmedoids_iters=config.posttraj_manifold_kmedoids_iters,
                yaw_weight=config.posttraj_stage2_yaw_weight,
            )
            self.scorer = PostTrajectoryScorer(config)
        else:
            self.scorer = Scorer(config)

        # Hybrid anchor pool.  Built only when the switch is on; it carries no
        # parameters and no persistent buffers so it cannot affect ckpt loading.
        if (
            config.posttraj_future_enabled
            and config.posttraj_hybrid_infer_enabled
        ):
            from .posttraj_future.hybrid_anchor_pool import (
                HybridAnchorPool,
                load_anchor_bank,
            )
            anchor_path = config.anchor_trajectory_path or "./data/8192.npy"
            anchor_bank = load_anchor_bank(anchor_path, num_poses=config.num_poses)
            self._hybrid_pool = HybridAnchorPool(
                anchor_bank,
                num_anchors=config.posttraj_hybrid_infer_num_anchors,
                num_global=config.posttraj_hybrid_infer_num_global,
                yaw_weight=config.posttraj_stage2_yaw_weight,
            )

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
    ) -> torch.Tensor:
        """Counterfactual-ready scorer path with no generator gradients."""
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

    # ------------------------------------------------------------------
    # Manifold-delta scoring helpers (M1/M3).
    # ------------------------------------------------------------------

    def _score_anchor_logits(
        self,
        anchors: torch.Tensor,
        nearest: torch.Tensor,
        state: ManifoldState,
    ) -> Tuple[torch.Tensor, Optional[Any]]:
        """Score anchors through the manifold path.

        Training: no chunking, returns ``(logits [B,A,6], AnchorRollout)``.
        Eval: chunked by ``posttraj_hybrid_infer_chunk_size``, returns ``(logits, None)``.
        ``anchors`` must NOT be detached when refinement is desired (the
        gradient boundary lives inside ``manifold_anchor_rollout``).
        """
        FH = self._future_predictor
        config = self._config

        def _score_chunk(chunk_anchors, chunk_nearest, arol_chunk):
            if config.posttraj_tangent_diff_scorer_enabled:
                return self.scorer.score_anchors_tangent(arol_chunk, state.tangent)
            # Legacy anchor scorer (folded scene attention).
            scene_sg = state.scene_map.detach()
            if config.posttraj_manifold_anchor_pose_source == "external":
                # Iter2: the anchor's own adapter pose tokens instead of the
                # nearest proposal's native q (no score inheritance).
                ref_pose = self.scorer.external_pose_tokens(
                    chunk_anchors, scene_sg
                )
            else:
                q_sg = state.pose_tokens.detach()
                ref_pose = gather_rows(
                    q_sg, chunk_nearest.to(device=q_sg.device, dtype=torch.long)
                )
            F_ext = None
            if config.posttraj_full_candidate_latent:
                F_ext = FH.compose_full_latents(
                    state.rollout.full_base.detach(),
                    arol_chunk.cluster_id,
                    arol_chunk.dz_base,
                    FH.scene_tokens(scene_sg).detach(),
                )
            return self.scorer.score_anchors_legacy(
                chunk_anchors, ref_pose, scene_sg, arol_chunk.z_ext, F_ext
            )

        if not self.training:
            # Eval: chunk over anchor dimension.
            chunk_size = config.posttraj_hybrid_infer_chunk_size
            N = anchors.shape[1]
            logit_chunks = []
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                ca = anchors[:, start:end]
                cn = nearest[:, start:end]
                arol_chunk = FH.manifold_anchor_rollout(
                    state.scene_map, ca, cn, state.proposals, state.rollout
                )
                logit_chunks.append(_score_chunk(ca, cn, arol_chunk))
            return torch.cat(logit_chunks, dim=1), None

        # Training: full batch, return arol for cf computation.
        arol = FH.manifold_anchor_rollout(
            state.scene_map, anchors, nearest, state.proposals, state.rollout
        )
        logits = _score_chunk(anchors, nearest, arol)
        return logits, arol

    def score_anchor_trajectories(
        self,
        anchors: torch.Tensor,
        nearest_proposals: torch.Tensor,
        pred: Dict[str, Any],
        compute_cf: bool = False,
        compute_cf_reverse: bool = False,
    ) -> AnchorScoreOutput:
        """Full anchor scoring including optional cf probes.

        Requires ``pred['manifold_state']``; raises if manifold is disabled.
        ``compute_cf``/``compute_cf_reverse`` require training mode.
        """
        if not self._config.posttraj_manifold_delta_enabled:
            raise RuntimeError(
                "score_anchor_trajectories requires posttraj_manifold_delta_enabled"
            )
        state = pred["manifold_state"]
        logits, arol = self._score_anchor_logits(anchors, nearest_proposals, state)

        if arol is not None:
            delta_ext = arol.delta_ext
            delta_norm = (
                delta_ext.float()
                .norm(dim=-1)
                .mean(dim=-1)
                .detach()
            )
        else:
            # Eval chunked path: no arol available.
            B, A = anchors.shape[:2]
            delta_ext = anchors.new_zeros(
                B, A, self._config.num_poses, self._config.tf_d_model
            )
            delta_norm = anchors.new_zeros(B, A)

        cf_pred = None
        if compute_cf:
            if arol is None:
                raise RuntimeError(
                    "compute_cf requires training mode (arol unavailable in chunked eval)"
                )
            cf_pred = self._future_predictor.cf_delta(arol.delta_ext)

        cf_pred_reverse = None
        if compute_cf_reverse:
            if arol is None:
                raise RuntimeError(
                    "compute_cf_reverse requires training mode"
                )
            FH = self._future_predictor
            scene_sg = state.scene_map.detach()
            st_sg = FH.scene_tokens(scene_sg).detach()
            B, A = anchors.shape[:2]
            # Nearest online proposals as target trajectories.
            traj_reverse = gather_rows(
                state.proposals,
                nearest_proposals.to(state.proposals.device, dtype=torch.long),
            )
            ref_index = torch.arange(A, device=anchors.device).expand(B, A)
            delta_reverse, _ = FH.tangent_delta(
                traj_reverse,
                anchors,
                arol.z_ext.detach(),
                ref_index,
                st_sg,
                None,
            )
            cf_pred_reverse = FH.cf_delta(delta_reverse)

        return AnchorScoreOutput(
            logits=logits,
            delta_ext=delta_ext,
            delta_norm=delta_norm,
            cf_pred=cf_pred,
            cf_pred_reverse=cf_pred_reverse,
        )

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
            # Manifold delta modules (M1/M2/M3).  Empty match when disabled.
            "delta_",
            "tangent_",
            "lowrank_",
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
        if any("_future_predictor.all_candidate_" in name for name in trainable):
            raise AssertionError("Stage 2 opened the all-candidate decoder")

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        hybrid_inference: bool = False,
    ) -> Dict[str, torch.Tensor]:
        # §3A guard: hybrid forward is only allowed in eval mode.
        if hybrid_inference and self.training:
            raise RuntimeError(
                "hybrid_inference=True is not valid in training mode"
            )
        if hybrid_inference and not self._config.posttraj_hybrid_infer_enabled:
            raise RuntimeError(
                "hybrid_inference=True requires posttraj_hybrid_infer_enabled=True"
            )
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
        if self._config.posttraj_future_enabled:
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

            if self._config.posttraj_manifold_delta_enabled:
                # §3A manifold path ------------------------------------------
                FH = self._future_predictor
                roll = FH.manifold_rollout(scene_map, proposal_inputs, pose_tokens)
                output["candidate_future_tokens"] = roll.z_prop

                candidate_full_latents = None
                if self._config.posttraj_full_candidate_latent:
                    # Low-rank full latents: F_base[cluster] + ΔF.
                    # Medoid rows get zero_mask so they remain exactly F_base.
                    candidate_full_latents = FH.compose_full_latents(
                        roll.full_base,
                        roll.kmedoids.cluster_id,
                        roll.delta_prop,
                        FH.scene_tokens(scene_map),
                        zero_mask=roll.kmedoids.is_medoid,
                    )
                    output["candidate_full_latents"] = candidate_full_latents

                output["future_scene_map"] = scene_map
                output["future_target_current_frame"] = cam_f_1.detach()

                if self._config.posttraj_tangent_diff_scorer_enabled:
                    scorer_output, tangent_state = self.scorer.forward_tangent(
                        proposal_inputs, bev_feature, scene_map, roll
                    )
                else:
                    scorer_output = self.scorer(
                        proposal_inputs,
                        bev_feature,
                        scene_map,
                        roll.z_prop,
                        candidate_full_latents,
                    )
                    tangent_state = None

                output["manifold_state"] = ManifoldState(
                    proposals=proposal_inputs,
                    pose_tokens=pose_tokens,
                    scene_map=scene_map,
                    rollout=roll,
                    tangent=tangent_state,
                )
                output["manifold_medoid_idx"] = roll.kmedoids.medoid_idx
                output["manifold_cluster_id"] = roll.kmedoids.cluster_id

                # Teacher distillation tokens (training only, no teacher needed
                # during hybrid eval inference).
                if (
                    not hybrid_inference
                    and self._config.posttraj_manifold_distill_weight > 0
                ):
                    with torch.no_grad():
                        output["manifold_teacher_tokens"] = (
                            FH.predict_candidate_tokens(
                                scene_map, proposal_inputs, pose_tokens
                            )
                        )

                # M2 tangent scorer distillation teacher logits (training only).
                _tangent_distill_w = float(getattr(
                    self._config, "posttraj_tangent_scorer_distill_weight", 0.0
                ))
                if (
                    self.training
                    and not hybrid_inference
                    and _tangent_distill_w > 0
                    and self._config.posttraj_tangent_diff_scorer_enabled
                ):
                    with torch.no_grad():
                        _teacher_tokens = output.get("manifold_teacher_tokens")
                        if _teacher_tokens is None:
                            _teacher_tokens = FH.predict_candidate_tokens(
                                scene_map, proposal_inputs, pose_tokens
                            )
                        _teacher_out = self.scorer(
                            proposal_inputs, bev_feature, scene_map,
                            _teacher_tokens, None
                        )
                    output["tangent_teacher_logits"] = _teacher_out[0]

            else:
                # §3A legacy posttraj path (unchanged, bit-exact with main) --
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

        # PDM scores for the online 32 proposals.
        if pred_logit2 is not None:
            pdm_score=(torch.sigmoid(pred_logit)+torch.sigmoid(pred_logit2))[:,:,-1]/2
        else:
            pdm_score=torch.sigmoid(pred_logit)[:,:,-1]

        # -------------------------------------------------------------------
        # §3C: Hybrid inference – extend proposals with anchor pool.
        # -------------------------------------------------------------------
        if hybrid_inference:
            pool = self._hybrid_pool(proposals.detach().float())
            if self._config.posttraj_manifold_delta_enabled:
                anchor_logits, _ = self._score_anchor_logits(
                    pool.anchors, pool.nearest_proposal_idx,
                    output["manifold_state"],
                )
            else:
                # E0 baseline: standard external trajectory scorer.
                anchor_logits = self.score_external_trajectories(
                    pool.anchors.to(scene_map.dtype), scene_map
                )

            anchor_pdm = torch.sigmoid(anchor_logits.float())[..., -1]

            # Pool assembly.
            pool_traj = torch.cat(
                [proposals, pool.anchors.to(proposals.dtype)], dim=1
            )
            pool_logits = torch.cat([pred_logit, anchor_logits], dim=1)
            pool_pdm = torch.cat([pdm_score, anchor_pdm], dim=1)
            online_count = proposals.shape[1]
            pool_ref = torch.cat(
                [
                    torch.arange(
                        online_count, device=proposals.device
                    ).expand(batch_size, online_count),
                    pool.nearest_proposal_idx,
                ],
                dim=1,
            )

            # Optional tangent refinement (manifold only).
            refine_mode = self._config.posttraj_tangent_refine_mode
            if refine_mode != "none" and self._config.posttraj_manifold_delta_enabled:
                from .posttraj_future.tangent_refine import (
                    RefineConfig,
                    refine_pool,
                )
                refine_cfg = RefineConfig.from_model_config(self._config)
                _state_ref = output["manifold_state"]

                def _score_fn(t, r):
                    return self._score_anchor_logits(t, r, _state_ref)[0]

                result = refine_pool(
                    _score_fn,
                    pool_traj,
                    pool_logits,
                    pool_pdm,
                    pool_ref,
                    refine_cfg,
                )
                pool_traj = result.trajectories
                pool_logits = result.logits
                pool_pdm = result.pdm_score
                output["refine_accepted"] = result.accepted
                output["refine_slot"] = result.slot
                output["refine_gain"] = result.gain
                output["refine_delta"] = result.delta

            # Diagnostic keys that mirror the online-only outputs.
            output["online_proposals"] = proposals
            output["online_pred_logit"] = pred_logit
            output["online_pdm_score"] = pdm_score
            output["hybrid_anchor_indices"] = pool.bank_indices
            output["hybrid_nearest_proposal_idx"] = pool.nearest_proposal_idx
            output["hybrid_is_global"] = pool.is_global

            # Overwrite the main output tensors with the extended pool.
            # proposal_list keeps the original 32 entries (refiner output).
            output["proposals"] = pool_traj
            output["pred_logit"] = pool_logits
            output["pdm_score"] = pool_pdm
            token = torch.argmax(pool_pdm, dim=1)
            output["trajectory"] = pool_traj[torch.arange(batch_size), token]
        else:
            token = torch.argmax(pdm_score, dim=1)
            output["trajectory"] = proposals[torch.arange(batch_size), token]
            output["pdm_score"] = pdm_score

        return output

    def train(self, mode: bool = True):
        super().train(mode)
        if self.has_future_target_ema():
            self._ema_target_backbone.eval()
        if mode and self._config.posttraj_stage2_enabled:
            self._backbone.eval()
            self._trajectory_head.eval()
            self._future_predictor.full_decoder.eval()
            self._future_predictor.full_norm.eval()
        return self
