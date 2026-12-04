from typing import Dict

import shapely
from shapely.ops import substring
from scipy.ndimage import distance_transform_edt
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType

from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.planning.simulation.planner.pdm_planner.simulation_v2.pdm_simulator import PDMSimulator
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
import lzma
import pickle
from navsim.evaluate.pdm_score import fast_transform_trajectory
from navsim.common.dataclasses import Trajectory
from navsim.common.utils import mean_time_every_5_calls
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    MultiMetricIndex,
    WeightedMetricIndex,
)
import numpy as np
from .train_pdm_scorer import PDMScorerConfig, PDMScorer

# metric_cache_loader = MetricCacheLoader(Path(os.getenv("NAVSIM_EXP_ROOT") + "/metric_cache"))
proposal_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
simulator = PDMSimulator(proposal_sampling)
config = PDMScorerConfig( )
scorer = PDMScorer(proposal_sampling, config)

def get_scores(args):
    return [
        get_sub_score(
            a["token"], a["poses"], a["test"],
            load_anchor_indices=a.get("load_anchor_indices", True),
            include_rz=a.get("include_rz", False),
        )
        for a in args
    ]

def load_metric_cache(metric_cache_path) -> MetricCache:
    with lzma.open(metric_cache_path, "rb") as f:
        metric_cache = pickle.load(f)
    return metric_cache

def before_score(metric_cache: MetricCache, poses):
    initial_ego_state = metric_cache.ego_state

    trajectory_states = []
    for model_trajectory in poses:
        pred_states_2 = fast_transform_trajectory(Trajectory(model_trajectory), simulator.proposal_sampling, initial_ego_state)
        trajectory_states.append(pred_states_2)

    trajectory_states = np.stack(trajectory_states, axis=0)
    extended = np.zeros((*trajectory_states.shape[:-1], 11), dtype=trajectory_states.dtype)
    extended[:, :, :3] = trajectory_states
    
    simulated_states = simulator.simulate_proposals(extended, initial_ego_state)#32,41,11
    return simulated_states


def extract_rz_targets(metric_cache: MetricCache, scorer: PDMScorer) -> Dict[str, np.ndarray]:
    """Rasterize scene supervision from the existing NAVSIM v1 metric cache."""
    rear = metric_cache.ego_state.rear_axle
    origin = np.array((rear.x, rear.y))
    c, s = np.cos(rear.heading), np.sin(rear.heading)
    world_to_ego = np.array(((c, -s), (s, c)))
    x, y = np.meshgrid(0.5 + np.arange(80), -31.5 + np.arange(64), indexing="ij")
    xy_world = np.stack((x, y), axis=-1) @ world_to_ego.T + origin
    points = shapely.points(xy_world.reshape(-1, 2))
    point_indices, _ = metric_cache.drivable_area_map.query(points, predicate="within")
    drivable = np.zeros(points.shape, dtype=bool)
    drivable[point_indices] = True
    drivable = drivable.reshape(x.shape)

    centerline = getattr(metric_cache.centerline, "linestring", metric_cache.centerline)
    progress = shapely.line_locate_point(centerline, points)
    route_xy = shapely.get_coordinates(shapely.line_interpolate_point(centerline, progress))
    lo, hi = np.clip(progress - 0.25, 0, centerline.length), np.clip(progress + 0.25, 0, centerline.length)
    tangent = shapely.get_coordinates(shapely.line_interpolate_point(centerline, hi))
    tangent -= shapely.get_coordinates(shapely.line_interpolate_point(centerline, lo))
    delta = xy_world.reshape(-1, 2) - route_xy
    signed_lat = (tangent[:, 0] * delta[:, 1] - tangent[:, 1] * delta[:, 0]).reshape(x.shape)

    observation = scorer._observation
    occupancy = observation[0]
    obstacles = np.zeros(points.shape, dtype=bool)
    stat_types = {TrackedObjectType.BARRIER, TrackedObjectType.TRAFFIC_CONE,
                  TrackedObjectType.CZONE_SIGN, TrackedObjectType.GENERIC_OBJECT}
    dyn_types = {TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE}
    tracks = []
    future_maps = [observation[step] for step in range(5, 41, 5)]
    ego_progress = centerline.project(shapely.Point(origin))
    future_line = substring(centerline, ego_progress, centerline.length)

    for token in occupancy.tokens:
        obj = observation.unique_objects.get(token)
        if obj is None:
            continue
        if obj.tracked_object_type in stat_types:
            obstacles |= shapely.contains(occupancy[token], points)
        if obj.tracked_object_type not in dyn_types:
            continue

        # Cached future observations contain ordered box polygons, not SE2
        # records. Follow the same edge from the original box to recover yaw.
        initial_polygon = occupancy[token]
        initial_edge = _polygon_edge_heading(initial_polygon)
        pose = _tube_pose(initial_polygon, obj, initial_edge, rear.heading, origin, world_to_ego)
        poses = []
        for frame in future_maps:
            if token in frame.token_to_idx:
                pose = _tube_pose(frame[token], obj, initial_edge, rear.heading, origin, world_to_ego)
            poses.append(pose)
        tube = np.asarray(poses, dtype=np.float32)
        in_roi = (tube[:, 0] >= -8.0) & (tube[:, 0] <= 80.0) & (np.abs(tube[:, 1]) <= 32.0)
        if in_roi.any():
            world_points = tube[:, :2].astype(np.float64) @ world_to_ego.T + origin
            distance = shapely.distance(future_line, shapely.points(world_points)).min()
            tracks.append((distance, token, tube))

    violations = (~drivable & (signed_lat >= 0), ~drivable & (signed_lat < 0), obstacles.reshape(x.shape))
    static = np.zeros((3, 80, 64), dtype=np.float32)
    for zone, violation in enumerate(violations):
        if violation.any():
            distance = distance_transform_edt(~violation)
            static[zone] = np.exp(-distance ** 2 / (2 * 1.2 ** 2))

    tubes = np.zeros((7, 8, 5), dtype=np.float32)
    valid = np.zeros(7, dtype=bool)
    for i, (_, _, tube) in enumerate(sorted(tracks, key=lambda item: item[:2])[:7]):
        tubes[i] = tube
        valid[i] = True
    return {"gt_static_risk": static, "gt_dyn_tubes": tubes, "gt_dyn_valid": valid}


def _polygon_edge_heading(polygon) -> float:
    vertices = np.asarray(polygon.exterior.coords)
    edge = vertices[1] - vertices[0]
    return np.arctan2(edge[1], edge[0])


def _tube_pose(polygon, obj, initial_edge, ego_heading, origin, rotation):
    center = np.asarray(polygon.centroid.coords)[0]
    x, y = (center - origin) @ rotation
    yaw = obj.center.heading + _polygon_edge_heading(polygon) - initial_edge - ego_heading
    return x, y, np.arctan2(np.sin(yaw), np.cos(yaw)), obj.box.length, obj.box.width


def get_sub_score(metric_cache_path, poses, test, *, load_anchor_indices=True, include_rz=False):
    metric_cache: MetricCache = load_metric_cache(metric_cache_path)
    scores_index = np.empty(0, dtype=np.int64)
    if load_anchor_indices:
        scores_index_path = str(metric_cache_path).replace('train_metric_cache', 'anchors_scores_index')
        scores_index = np.load(scores_index_path + '.npy')
    simulated_states = before_score(metric_cache, poses)

    initial_ego_state = metric_cache.ego_state

    final_scores=scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
        metric_cache.pdm_progress
    )

    num_col=2

    key_agent_corners = np.zeros([len(final_scores), scorer.proposal_sampling.num_poses ,num_col, 4, 2])
    key_agent_labels = np.zeros([len(final_scores), scorer.proposal_sampling.num_poses ,num_col],dtype=bool)
    ego_areas = scorer._ego_areas[:,1:,1:]

    no_at_fault_collisions = scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, :]
    drivable_area_compliance = scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, :]
    #driving_direction_compliance = scorer._multi_metrics[MultiMetricIndex.DRIVING_DIRECTION, :  ]

    ego_progress = scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, :]
    time_to_collision_within_bound = scorer._weighted_metrics[WeightedMetricIndex.TTC, :]
    comfort = scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, :]


    scores=np.stack([no_at_fault_collisions,drivable_area_compliance,#driving_direction_compliance,
                     ego_progress,time_to_collision_within_bound,comfort,final_scores
                     ],axis=-1)#[:,None]

    rz_gt = None
    if not test:
        if include_rz:
            rz_gt = extract_rz_targets(metric_cache, scorer)
        for i in range(len(scores)):
            # proposal_collided_track_ids=scorer.proposal_collided_track_ids[i]
            proposal_fault_collided_track_ids = scorer.proposal_fault_collided_track_ids[i]
            # temp_collided_track_ids=scorer.temp_collided_track_ids[i]

            if len(proposal_fault_collided_track_ids):
                col_token=proposal_fault_collided_track_ids[0]
                collision_time_idcs = int(scorer._collision_time_idcs[i])+1

                for time_idx in range(1,collision_time_idcs):
                    if  col_token in scorer._observation[time_idx].tokens:
                        key_agent_labels[i][time_idx-1,0] = True
                        key_agent_corners[i][time_idx-1,0]=np.array(scorer._observation[time_idx][col_token].boundary.xy).T[:4]

            ttc_collided_track_ids = scorer.ttc_collided_track_ids[i]

            if len(ttc_collided_track_ids):
                ttc_token=ttc_collided_track_ids[0]
                ttc_time_idcs = int(scorer._ttc_time_idcs[i])+1

                for time_idx in range(1,ttc_time_idcs):
                    if  ttc_token in scorer._observation[time_idx].tokens:
                        key_agent_labels[i][time_idx-1,1] = True
                        key_agent_corners[i][time_idx-1,1]=np.array(scorer._observation[time_idx][ttc_token].boundary.xy).T[:4]

        theta = initial_ego_state.rear_axle.heading
        origin_x = initial_ego_state.rear_axle.x
        origin_y = initial_ego_state.rear_axle.y

        c, s = np.cos(theta), np.sin(theta)
        mat = np.array([[c, -s],
                        [s, c]])

        key_agent_corners[...,0]-=origin_x
        key_agent_corners[...,1]-=origin_y

        key_agent_corners=key_agent_corners.dot(mat)

    if rz_gt is not None:
        return scores, key_agent_corners, key_agent_labels, ego_areas, rz_gt, scores_index
    return scores, key_agent_corners, key_agent_labels, ego_areas, scores_index
