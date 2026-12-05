from dataclasses import dataclass
from typing import Tuple

import numpy as np
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.common.maps.abstract_map import SemanticMapLayer


@dataclass
class DriveJEPAConfig:
    b2d: bool = False
    b2d_scorer_version: str = ''
    b2d_expert_selection: bool = False
    b2d_navigation_input: str = 'legacy_zero_pose'
    b2d_expert_scale_m: float = 1.0
    b2d_expert_yaw_weight_m: float = 0.5
    b2d_matching_ce_weight: float = 1.0
    b2d_train_scorer_cache_path: str = ''
    b2d_val_scorer_cache_path: str = ''
    b2d_road_python: str = '/home/myuser/miniconda3/envs/bench2drive/bin/python'
    b2d_carla_root: str = '/mnt/c2-worldmodel/2639639/Bench2Drive/CARLA_0.9.15'
    b2d_raw_root: str = '/mnt/c2-worldmodel/training_data/Bench2Drive'
    b2d_metadata_root: str = '/tmp/posttraj_b2d_v2_metadata'

    ref_num: int=4

    traj_bev: bool=True
    traj_proposal_query: bool=True

    double_score: bool=False

    agent_pred: bool=True
    area_pred: bool=True

    bev_map: bool=False
    bev_agent: bool=False

    proposal_num: int = 32
    point_cloud_range = [-32, -32, -2.0, 32, 32, 6.0]
    num_points_in_pillar: int=4

    half_length: float= 2.588 +0.25 #small buffer for safety
    half_width: float =1.1485 +0.1
    rear_axle_to_center: float = 1.461
    lidar_height: float = 0

    num_poses: int=8
    command_num: int=4

    # Transformer
    tf_d_model: int = 256
    tf_d_ffn: int = 1024
    tf_num_layers: int = 3
    tf_num_head: int = 8
    tf_dropout: float = 0
    num_bev_layers: int=1
    image_architecture: str = "vit_large"

    # V-JEPA backbone
    vjepa_version: str = "2.0"
    pretrain_pt_path: str = "/mnt/downloads-1/models/vjepa2/vitl.pt"
    freeze_encoder: bool = False
    use_lora: bool = False
    lora_rank: int = 32
    encoder_lr_scale: float = 0.1

    # PB-G post-trajectory future ablation.  Defaults remain disabled so the
    # source PB-G path stays reproducible unless the dedicated runner opts in.
    posttraj_future_enabled: bool = False
    posttraj_future_loss_weight: float = 0.1
    posttraj_future_ema_decay: float = 0.99925
    posttraj_future_frame_offsets: Tuple[int, ...] = (1,)
    posttraj_future_candidate_layers: int = 2
    posttraj_future_full_decoder_layers: int = 2
    # Decode one complete [D,H,W] future latent for every candidate and let
    # the scorer attend to it.  Kept opt-in for legacy checkpoint fidelity.
    posttraj_full_candidate_latent: bool = False
    posttraj_scorer_temporal_layers: int = 1
    posttraj_future_layernorm_target: bool = True
    posttraj_detach_trajectory_inputs: bool = True
    anchor_trajectory_path: str = ""

    # Stage 2: short scorer/candidate-future calibration from a Stage A
    # checkpoint.  This is deliberately opt-in and keeps the Stage A defaults
    # unchanged.
    posttraj_stage2_enabled: bool = False
    posttraj_stage2_anchor_cache_root: str = ""
    posttraj_stage2_num_local_hard: int = 64
    posttraj_stage2_num_balanced: int = 64
    posttraj_stage2_nearest_per_proposal: int = 64
    posttraj_stage2_min_score_gap: float = 0.2
    posttraj_stage2_yaw_weight: float = 0.5
    posttraj_stage2_anchor_loss_weight: float = 0.5
    posttraj_stage2_seed: int = 20260815
    posttraj_stage2_use_anchors: bool = True
    posttraj_stage2_sampling_profile: str = "balanced"

    # Selection-focused scorer continuation.  The default is disabled so all
    # existing Stage A, Stage 2, and joint checkpoints retain their behavior.
    posttraj_final_topk_rank_weight: float = 0.0
    posttraj_final_topk_rank_k: int = 8
    posttraj_final_topk_rank_score_gap: float = 0.01
    posttraj_final_topk_rank_margin_cap: float = 0.05
    posttraj_final_topk_rank_false_topk_weight: float = 2.0
    posttraj_final_topk_rank_safety_weight: float = 3.0
    posttraj_final_topk_rank_safety_threshold: float = 0.95

    # Safety-focused scorer continuation.  Unlike the legacy Top-8 rank,
    # safe-vs-unsafe pairs do not depend on an official-final target gap.
    posttraj_safety_hard_enabled: bool = False
    posttraj_safety_rank_weight: float = 0.0
    posttraj_safety_threshold: float = 0.95
    posttraj_safety_rank_topk: int = 8
    posttraj_safety_rank_margin: float = 0.05
    posttraj_safety_unsafe_final_weight: float = 4.0

    # Safe-vs-safe final-score ranking.  This is separate from the safety-hard
    # term: it only compares candidates that already satisfy NC/DAC/TTC.
    posttraj_safe_final_rank_weight: float = 0.0
    posttraj_safe_final_rank_topk: int = 8
    posttraj_safe_final_rank_score_gap: float = 0.01
    posttraj_safe_final_rank_margin_cap: float = 0.05

    # Optional Stage-2-only epoch schedule.  Empty tuples preserve every
    # existing recipe exactly; the dedicated SafetyBundle6 runner opts in.
    posttraj_stage2_schedule_enabled: bool = False
    posttraj_stage2_unsafe_final_weight_schedule: Tuple[float, ...] = ()
    posttraj_stage2_safety_rank_weight_schedule: Tuple[float, ...] = ()
    posttraj_stage2_safe_final_rank_weight_schedule: Tuple[float, ...] = ()
    posttraj_stage2_lr_schedule: Tuple[float, ...] = ()

    # Joint Stage A + counterfactual training.  External anchors use the same
    # Stage 2 sampler, but their gradients stay inside the scorer-owned
    # trajectory-conditioned future path.
    posttraj_joint_enabled: bool = False
    posttraj_joint_warmup_epochs: int = 5
    posttraj_joint_ramp_epochs: int = 5
    posttraj_joint_anchor_loss_weight: float = 0.25
    posttraj_joint_safety_schedule_enabled: bool = False
    posttraj_joint_unsafe_final_weight_schedule: Tuple[float, ...] = ()
    posttraj_joint_safety_rank_weight_schedule: Tuple[float, ...] = ()
    posttraj_joint_safe_final_rank_weight_schedule: Tuple[float, ...] = ()

    # Manifold Delta M1/M2/M3 architecture (Idea 3).
    # M1: K-Medoids manifold with tangent-space delta networks.
    # M2-A: Bi-anchor JEPA losses. M2-B: Counterfactual delta alignment.
    # M3: Tangent-space scorer with delta logits.
    posttraj_manifold_delta_enabled: bool = False
    posttraj_manifold_num_medoids: int = 8
    posttraj_manifold_delta_layers: int = 1
    posttraj_manifold_lowrank_dim: int = 8
    posttraj_manifold_kmedoids_iters: int = 3
    posttraj_manifold_lr_scale: float = 1.0
    posttraj_manifold_distill_weight: float = 0.0
    # Iter2: pose tokens of manifold anchors on the legacy scorer path.
    # 'nearest' = gather the nearest online proposal's native q (default);
    # 'external' = scorer.external_pose_tokens(anchor, scene) (no q borrowing).
    posttraj_manifold_anchor_pose_source: str = "nearest"
    posttraj_bi_anchor_jepa_enabled: bool = False
    posttraj_bi_anchor_jepa_weight: float = 0.1
    posttraj_bi_anchor_path_weight: float = 0.05
    posttraj_bi_anchor_r1_min: float = 0.2
    posttraj_bi_anchor_r1_max: float = 1.0
    posttraj_bi_anchor_r2_min: float = 1.0
    posttraj_bi_anchor_r2_max: float = 2.5
    posttraj_cf_delta_align_weight: float = 0.0
    posttraj_cf_delta_safety_flip_weight: float = 3.0
    posttraj_cf_antisym_weight: float = 0.0
    posttraj_tangent_diff_scorer_enabled: bool = False
    posttraj_intra_sa_layers: int = 1
    posttraj_hybrid_infer_enabled: bool = False
    posttraj_hybrid_infer_num_anchors: int = 224
    posttraj_hybrid_infer_num_global: int = 96
    posttraj_hybrid_infer_chunk_size: int = 256
    posttraj_tangent_refine_mode: str = "none"
    posttraj_tangent_refine_topk: int = 4
    posttraj_tangent_refine_steps: int = 2
    posttraj_tangent_refine_lr: float = 0.08
    posttraj_tangent_refine_max_shift_m: float = 0.6
    posttraj_tangent_refine_max_yaw_rad: float = 0.15
    posttraj_tangent_refine_tr_weight: float = 0.5
    posttraj_tangent_refine_jerk_weight: float = 0.2
    posttraj_tangent_refine_safety_weight: float = 2.0
    posttraj_tangent_refine_safety_tol: float = 0.01
    posttraj_tangent_refine_min_gain: float = 0.0
    posttraj_tangent_scorer_distill_weight: float = 0.0

    # loss weights
    trajectory_weight: float = 1
    inter_weight: float =  0
    sub_score_weight: int = 0
    final_score_weight: int = 1
    pred_ce_weight: int = 1
    pred_l1_weight: int = 0.1
    pred_area_weight: int = 2
    prev_weight: int = 0.1
    agent_class_weight: float = 1.0
    agent_box_weight: float = 0.1
    bev_semantic_weight: float = 1.0

    #others
    trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5)

    lidar_architecture: str = "resnet34"

    latent: bool = False
    latent_rad_thresh: float = 4 * np.pi / 9

    max_height_lidar: float = 100.0
    pixels_per_meter: float = 4.0
    hist_max_per_pixel: int = 5

    lidar_min_x: float = -32
    lidar_max_x: float = 32
    lidar_min_y: float = -32
    lidar_max_y: float = 32

    lidar_split_height: float = 0.2
    use_ground_plane: bool = False

    # new
    lidar_seq_len: int = 1

    camera_width: int = 1024
    camera_height: int = 256
    lidar_resolution_width = 256
    lidar_resolution_height = 256

    img_vert_anchors: int = 256 // 32
    img_horz_anchors: int = 1024 // 32
    lidar_vert_anchors: int = 256 // 32
    lidar_horz_anchors: int = 256 // 32

    block_exp = 4
    n_layer = 2  # Number of transformer layers used in the vision backbone
    n_head = 4
    n_scale = 4
    embd_pdrop = 0.1
    resid_pdrop = 0.1
    attn_pdrop = 0.1
    # Mean of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_mean = 0.0
    # Std of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_std = 0.02
    # Initial weight of the layer norms in the gpt.
    gpt_layer_norm_init_weight = 1.0

    perspective_downsample_factor = 1
    transformer_decoder_join = True
    detect_boxes = True
    use_bev_semantic = True
    use_semantic = False
    use_depth = False
    add_features = True

    # detection
    num_bounding_boxes: int = 30

    # BEV mapping
    bev_semantic_classes = {
        1: ("polygon", [SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION]),  # road
        2: ("polygon", [SemanticMapLayer.WALKWAYS]),  # walkways
        3: ("linestring", [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]),  # centerline
        4: (
            "box",
            [
                TrackedObjectType.CZONE_SIGN,
                TrackedObjectType.BARRIER,
                TrackedObjectType.TRAFFIC_CONE,
                TrackedObjectType.GENERIC_OBJECT,
            ],
        ),  # static_objects
        5: ("box", [TrackedObjectType.VEHICLE]),  # vehicles
        6: ("box", [TrackedObjectType.PEDESTRIAN]),  # pedestrians
    }

    bev_pixel_width: int = lidar_resolution_width
    bev_pixel_height: int = lidar_resolution_height // 2
    bev_pixel_size: float = 0.25

    num_bev_classes = 7
    bev_features_channels: int = 64
    bev_down_sample_factor: int = 4
    bev_upsample_factor: int = 2

    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_radius(self) -> float:
        values = [self.lidar_min_x, self.lidar_max_x, self.lidar_min_y, self.lidar_max_y]
        return max([abs(value) for value in values])


def validate_manifold_config(config) -> None:
    """Validate manifold delta configuration per DESIGN_manifold_delta.md §1.

    Raises ValueError if any constraint is violated.
    """
    # Trigger set: any manifold feature enabled
    trigger_set = (
        getattr(config, 'posttraj_manifold_delta_enabled', False) or
        getattr(config, 'posttraj_tangent_diff_scorer_enabled', False) or
        getattr(config, 'posttraj_hybrid_infer_enabled', False) or
        getattr(config, 'posttraj_bi_anchor_jepa_enabled', False) or
        getattr(config, 'posttraj_cf_delta_align_weight', 0.0) > 0 or
        getattr(config, 'posttraj_cf_antisym_weight', 0.0) > 0 or
        getattr(config, 'posttraj_manifold_distill_weight', 0.0) > 0 or
        getattr(config, 'posttraj_tangent_refine_mode', 'none') != 'none'
    )

    # Rule 1: If any trigger enabled, require posttraj_future_enabled=True and b2d=False
    if trigger_set:
        if not getattr(config, 'posttraj_future_enabled', False):
            raise ValueError('Any manifold feature requires posttraj_future_enabled=True')
        if getattr(config, 'b2d', False):
            raise ValueError('Manifold features incompatible with b2d=True')

        # Rule 3: Value ranges (gated on trigger_set)
        num_medoids = getattr(config, 'posttraj_manifold_num_medoids', 8)
        proposal_num = getattr(config, 'proposal_num', 32)
        if not (1 <= num_medoids <= proposal_num):
            raise ValueError(f'1 <= posttraj_manifold_num_medoids ({num_medoids}) <= proposal_num ({proposal_num})')

        delta_layers = getattr(config, 'posttraj_manifold_delta_layers', 1)
        if delta_layers < 0:
            raise ValueError(f'posttraj_manifold_delta_layers >= 0, got {delta_layers}')

        lowrank_dim = getattr(config, 'posttraj_manifold_lowrank_dim', 8)
        if lowrank_dim < 1:
            raise ValueError(f'posttraj_manifold_lowrank_dim >= 1, got {lowrank_dim}')

        kmedoids_iters = getattr(config, 'posttraj_manifold_kmedoids_iters', 3)
        if kmedoids_iters < 0:
            raise ValueError(f'posttraj_manifold_kmedoids_iters >= 0, got {kmedoids_iters}')

        lr_scale = getattr(config, 'posttraj_manifold_lr_scale', 1.0)
        if lr_scale <= 0:
            raise ValueError(f'posttraj_manifold_lr_scale > 0, got {lr_scale}')

        intra_sa_layers = getattr(config, 'posttraj_intra_sa_layers', 1)
        if intra_sa_layers < 1:
            raise ValueError(f'posttraj_intra_sa_layers >= 1, got {intra_sa_layers}')

        r1_min = getattr(config, 'posttraj_bi_anchor_r1_min', 0.2)
        r1_max = getattr(config, 'posttraj_bi_anchor_r1_max', 1.0)
        r2_min = getattr(config, 'posttraj_bi_anchor_r2_min', 1.0)
        r2_max = getattr(config, 'posttraj_bi_anchor_r2_max', 2.5)
        if not (0 <= r1_min < r1_max <= r2_min < r2_max):
            raise ValueError(
                f'0 <= r1_min ({r1_min}) < r1_max ({r1_max}) <= r2_min ({r2_min}) < r2_max ({r2_max})')

        safety_flip_weight = getattr(config, 'posttraj_cf_delta_safety_flip_weight', 3.0)
        if safety_flip_weight < 1:
            raise ValueError(f'posttraj_cf_delta_safety_flip_weight >= 1, got {safety_flip_weight}')

        # Rule 4: Hybrid inference and refine modes (gated on trigger_set)
        num_anchors = getattr(config, 'posttraj_hybrid_infer_num_anchors', 224)
        num_global = getattr(config, 'posttraj_hybrid_infer_num_global', 96)
        chunk_size = getattr(config, 'posttraj_hybrid_infer_chunk_size', 256)

        if num_anchors < 1:
            raise ValueError(f'posttraj_hybrid_infer_num_anchors >= 1, got {num_anchors}')
        if not (0 <= num_global <= num_anchors):
            raise ValueError(f'0 <= posttraj_hybrid_infer_num_global ({num_global}) <= num_anchors ({num_anchors})')
        if chunk_size < 1:
            raise ValueError(f'posttraj_hybrid_infer_chunk_size >= 1, got {chunk_size}')

        # Refine constraints
        refine_mode = getattr(config, 'posttraj_tangent_refine_mode', 'none')
        if refine_mode not in ('none', 'grad', 'fanout'):
            raise ValueError(f'posttraj_tangent_refine_mode must be in {{none, grad, fanout}}, got {refine_mode}')

        if refine_mode != 'none':
            if not getattr(config, 'posttraj_hybrid_infer_enabled', False):
                raise ValueError('posttraj_tangent_refine_mode != "none" requires hybrid_infer_enabled=True')
            if not getattr(config, 'posttraj_manifold_delta_enabled', False):
                raise ValueError('posttraj_tangent_refine_mode != "none" requires manifold_delta_enabled=True')

            topk = getattr(config, 'posttraj_tangent_refine_topk', 4)
            steps = getattr(config, 'posttraj_tangent_refine_steps', 2)
            refine_lr = getattr(config, 'posttraj_tangent_refine_lr', 0.08)
            max_shift = getattr(config, 'posttraj_tangent_refine_max_shift_m', 0.6)
            max_yaw = getattr(config, 'posttraj_tangent_refine_max_yaw_rad', 0.15)
            tr_weight = getattr(config, 'posttraj_tangent_refine_tr_weight', 0.5)
            jerk_weight = getattr(config, 'posttraj_tangent_refine_jerk_weight', 0.2)
            safety_weight = getattr(config, 'posttraj_tangent_refine_safety_weight', 2.0)

            if topk < 1:
                raise ValueError(f'posttraj_tangent_refine_topk >= 1, got {topk}')
            if steps < 1:
                raise ValueError(f'posttraj_tangent_refine_steps >= 1, got {steps}')
            if refine_lr <= 0:
                raise ValueError(f'posttraj_tangent_refine_lr > 0, got {refine_lr}')
            if max_shift <= 0:
                raise ValueError(f'posttraj_tangent_refine_max_shift_m > 0, got {max_shift}')
            if max_yaw <= 0:
                raise ValueError(f'posttraj_tangent_refine_max_yaw_rad > 0, got {max_yaw}')
            if tr_weight < 0:
                raise ValueError(f'posttraj_tangent_refine_tr_weight >= 0, got {tr_weight}')
            if jerk_weight < 0:
                raise ValueError(f'posttraj_tangent_refine_jerk_weight >= 0, got {jerk_weight}')
            if safety_weight < 0:
                raise ValueError(f'posttraj_tangent_refine_safety_weight >= 0, got {safety_weight}')

    # Rule 2: tangent_diff_scorer, bi_anchor, cf_*>0, distill>0 require manifold_delta_enabled
    # and bi_anchor, cf_*>0, distill>0 also require delta_layers>=1
    manifold_enabled = getattr(config, 'posttraj_manifold_delta_enabled', False)

    if getattr(config, 'posttraj_tangent_diff_scorer_enabled', False):
        if not manifold_enabled:
            raise ValueError('tangent_diff_scorer requires posttraj_manifold_delta_enabled=True')

    cf_align = getattr(config, 'posttraj_cf_delta_align_weight', 0.0) > 0
    cf_antisym = getattr(config, 'posttraj_cf_antisym_weight', 0.0) > 0
    distill = getattr(config, 'posttraj_manifold_distill_weight', 0.0) > 0
    bi_anchor = getattr(config, 'posttraj_bi_anchor_jepa_enabled', False)

    if cf_align or cf_antisym or distill or bi_anchor:
        if not manifold_enabled:
            raise ValueError('cf_delta_align/cf_antisym/manifold_distill/bi_anchor require manifold_delta_enabled=True')
        delta_layers = getattr(config, 'posttraj_manifold_delta_layers', 1)
        if delta_layers < 1:
            raise ValueError('cf_delta_align/cf_antisym/manifold_distill/bi_anchor require delta_layers>=1')

    # Iter2: anchor pose-token source of the legacy-scorer manifold anchor path.
    anchor_pose_source = getattr(config, 'posttraj_manifold_anchor_pose_source', 'nearest')
    if anchor_pose_source not in ('nearest', 'external'):
        raise ValueError(
            f'posttraj_manifold_anchor_pose_source must be in {{nearest, external}}, got {anchor_pose_source!r}')
    if anchor_pose_source == 'external':
        if not manifold_enabled:
            raise ValueError(
                "posttraj_manifold_anchor_pose_source='external' requires posttraj_manifold_delta_enabled=True")
        if getattr(config, 'posttraj_tangent_diff_scorer_enabled', False):
            raise ValueError(
                "posttraj_manifold_anchor_pose_source='external' is incompatible with "
                "posttraj_tangent_diff_scorer_enabled=True (tangent anchor scoring consumes no pose tokens)")
        if getattr(config, 'posttraj_tangent_refine_mode', 'none') != 'none':
            raise ValueError(
                "posttraj_manifold_anchor_pose_source='external' is incompatible with "
                "posttraj_tangent_refine_mode != 'none' (refined copies of online proposals would no longer "
                "reproduce their native-q pool scores at zero offset)")

    # Rule 5: full_candidate_latent with offsets != (1,) only allowed when manifold enabled
    full_candidate_latent = getattr(config, 'posttraj_full_candidate_latent', False)
    # Hydra passes ListConfig/list values; normalize exactly like DriveJEPAModel.
    offsets = tuple(int(value) for value in getattr(config, 'posttraj_future_frame_offsets', (1,)))
    if full_candidate_latent and offsets != (1,):
        if not getattr(config, 'posttraj_manifold_delta_enabled', False):
            raise ValueError('full_candidate_latent with offsets != (1,) requires manifold_delta_enabled=True')

    # Standalone safety_tol validation (always enforced).
    safety_tol = getattr(config, 'posttraj_tangent_refine_safety_tol', 0.01)
    if safety_tol < 0:
        raise ValueError(f'posttraj_tangent_refine_safety_tol >= 0, got {safety_tol}')

    # New field validations.
    min_gain = getattr(config, 'posttraj_tangent_refine_min_gain', 0.0)
    if min_gain < 0:
        raise ValueError(f'posttraj_tangent_refine_min_gain >= 0, got {min_gain}')

    distill_weight_t = getattr(config, 'posttraj_tangent_scorer_distill_weight', 0.0)
    if distill_weight_t < 0:
        raise ValueError(f'posttraj_tangent_scorer_distill_weight >= 0, got {distill_weight_t}')
    if distill_weight_t > 0:
        if not getattr(config, 'posttraj_tangent_diff_scorer_enabled', False):
            raise ValueError(
                'posttraj_tangent_scorer_distill_weight > 0 requires '
                'posttraj_tangent_diff_scorer_enabled=True'
            )
        if getattr(config, 'posttraj_full_candidate_latent', False):
            raise ValueError(
                'posttraj_tangent_scorer_distill_weight > 0 is incompatible with '
                'posttraj_full_candidate_latent=True'
            )
