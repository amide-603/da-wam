"""Post-trajectory candidate future prediction and scoring."""

from .manifold_geometry import (
    TANGENT_DIM,
    TANGENT_FEATURE_SCALES,
    KMedoidsResult,
    encode_relative_delta,
    gather_rows,
    kmedoids_trajectories,
    pairwise_trajectory_distance,
    wrap_angle,
)
from .modules import (
    MANIFOLD_PARAM_PREFIXES,
    AnchorRollout,
    AnchorScoreOutput,
    IntraClusterSALayer,
    ManifoldRollout,
    ManifoldState,
    PostTrajectoryFutureHead,
    PostTrajectoryScorer,
    TangentDeltaBlock,
    TangentScoreState,
)
from .target_pair import build_current_future_pair

# hybrid_anchor_pool is intentionally not imported here; the model imports it
# directly (it is owned and developed separately).
__all__ = [
    "MANIFOLD_PARAM_PREFIXES",
    "TANGENT_DIM",
    "TANGENT_FEATURE_SCALES",
    "AnchorRollout",
    "AnchorScoreOutput",
    "IntraClusterSALayer",
    "KMedoidsResult",
    "ManifoldRollout",
    "ManifoldState",
    "PostTrajectoryFutureHead",
    "PostTrajectoryScorer",
    "TangentDeltaBlock",
    "TangentScoreState",
    "build_current_future_pair",
    "encode_relative_delta",
    "gather_rows",
    "kmedoids_trajectories",
    "pairwise_trajectory_distance",
    "wrap_angle",
]
