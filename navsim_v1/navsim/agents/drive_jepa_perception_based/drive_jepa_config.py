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

    # ================= RZ-DeltaWAM Configuration =================
    rz_deltawam_enabled: bool = False
    rz_warmstart_ckpt_path: str = ""          # Optional path to navsim_final.ckpt for 32->256 warm-start
    rz_freeze_backbone_all: bool = False      # False = Stage-A LoRA+EMA joint training; True = frozen backbone fast mode
    rz_freeze_generator: bool = False         # True only for frozen-generator Stage-2-style calibration

    # Heterogeneous Risk Zones (3 Static Grids + 7 Dynamic Tubes + G_0 = 11 Groups)
    rz_num_static_zones: int = 3              # 0: Left/Oncoming, 1: Right Curb, 2: Static Obstacle/Stop-Line
    rz_num_dynamic_zones: int = 7             # Up to 7 dynamic threatening agents
    rz_bev_x_min: float = 0.0                 # Ego rear-axle forward [0.0, 80.0] m
    rz_bev_x_max: float = 80.0
    rz_bev_y_min: float = -32.0               # Ego rear-axle left [-32.0, +32.0] m
    rz_bev_y_max: float = 32.0
    rz_bev_h: int = 80                        # 1.0 m/cell along +x
    rz_bev_w: int = 64                        # 1.0 m/cell along +y
    rz_decoder_layers: int = 2
    rz_spotlight_topk: int = 32               # Top-32 scene tokens per risk zone

    # Continuous-Time Swept-Segment Routing & L=96 Truncation
    rz_zone_active_thresh: float = 0.30       # Sleep threshold on pi_static / pi_dyn
    rz_route_risk_thresh: float = 0.20        # Max risk < 0.20 across all 10 zones -> G_0 (Group 0)
    rz_max_zones_per_traj: int = 3            # Top-3 active risk zones per non-free trajectory
    rz_max_group_cap: int = 96                # Max trajectories L entering P_delta per group
    rz_boundary_keep: int = 80                # Lowest-phi boundary candidates kept when C_g > 96 (96-80=16 hard-neg)

    # Local-Manifold World Model (P_base + P_delta) & PostRolloutSA
    rz_p_base_layers: int = 2                 # Depth of Medoid-Anchor P_base decoder
    rz_p_delta_layers: int = 1                # Depth of candidate-isolated P_delta decoder
    rz_post_sa_layers: int = 1                # Depth of pure-residual PostRolloutSA in Stage 1
    rz_softmin_beta: float = 4.0              # Risk-weighted Softmin temperature for z_bar_all fusion
    rz_min_expert_delta_m: float = 0.15       # Minimum xy ADE (m) for non-degenerate i_exp anchor in pad_loss

    # Wooden-Barrel Veto, Dynamic 48-Slot Quota, & Stage-2 Holistic Arbitrator
    rz_veto_power: float = 0.50               # Exponent in sqrt(s_{i,g} * s_i^min)
    rz_pass_score_thresh: float = 0.30        # Stage-1 survival floor for quota eligibility
    rz_max_zone_survival_ratio: float = 0.50  # Per-risk-zone cap: ceil(0.50 * count_eval_non_hn)
    rz_stage2_budget: int = 48                # Deduplicated finalist count M_stage2
    rz_stage2_layers: int = 2                 # Quality-Biased SA + 512-token full-scene CA layers
    rz_stage2_quality_gamma: float = 0.50     # Log-survival quality bias scale in Stage-2 SA
    rz_stage1_residual_alpha: float = 0.30    # Stage-1 logit bypass weight into Stage-2 utility logit

    # Loss Weights (Minimal Closed-Loop: NO inverse-dynamics or clearance probe heads)
    rz_loss_static_weight: float = 1.0
    rz_loss_dyn_weight: float = 1.0
    rz_loss_halo_weight: float = 0.5
    rz_loss_stage1_weight: float = 1.0
    rz_loss_stage1_rank_weight: float = 0.2

    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_radius(self) -> float:
        values = [self.lidar_min_x, self.lidar_max_x, self.lidar_min_y, self.lidar_max_y]
        return max([abs(value) for value in values])
