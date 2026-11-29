"""Site ENU source trajectories -> node-local Cartesian + listener-frame polar samples.

Frames (see ``object_render/types.py``):

* site: ENU metres (+X east, +Y north, +Z up), the tracker frame.
* node-local: the tetra body frame; site positions rotate into it through
  ``world_to_node_local`` (``core/cross_node_beamform.py``) and back through
  ``sensor_world_position_m``. Pose maths is never re-implemented here, so the
  extractor's steering (built from node-local mic offsets and the node-local
  source position) and the tracker's site geometry cannot drift apart.
* listener: AmbiX frame (+X front, +Y left, +Z up; azimuth CCW from +X). A
  single-node render listens from the node itself (listener frame == node-local
  frame); multi-node renders (R11) choose a reference node or a site point with
  a compass heading via :class:`ListenerPose`.

A single tetra observes bearing, not range: bearing-only inputs are placed at
``ObjectRecordingConfig.single_node_nominal_distance_m`` along the bearing and
every sample carries ``distance_observed=False``.

Block-time resampling and activity fades live in
``object_render/listener_frame_trajectory_resampling.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from minimappr.core.cross_node_beamform import world_to_node_local
from minimappr.core.object_recording_config import ObjectRecordingConfig
from minimappr.core.sensor_world_position import sensor_world_position_m
from minimappr.core.source_trajectory import SourceTrajectoryPoint
from minimappr.models import NodeOrientation, NodeSpec
from minimappr.object_render.types import (
    ActivityInterval,
    SourceDirectionSample,
    SourceTrajectory,
    TrajectoryOrigin,
)
from minimappr.spatial_audio.ambisonic_convention import (
    azimuth_elevation_from_unit_direction,
    unit_direction_from_azimuth_elevation,
)

# A source closer than this to the listener/node has no defined direction;
# raising beats encoding an arbitrary azimuth.
MINIMUM_RESOLVABLE_SOURCE_DISTANCE_M: float = 1e-9

Vector3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class NodePose:
    """Where a node sits in the site frame and how its body frame is rotated."""

    node_id: str
    position_site_m: Vector3
    orientation: NodeOrientation | None


@dataclass(frozen=True, slots=True)
class ListenerPose:
    """Origin and orientation of the AmbiX listener frame in the site frame.

    ``orientation`` uses the node convention (``orientation_rotation_matrix``):
    listener +X (front) is body +X after the yaw/pitch/roll rotation.
    """

    listener_id: str
    position_site_m: Vector3
    orientation: NodeOrientation | None


@dataclass(frozen=True, slots=True)
class TimedSitePosition:
    """A source position in site ENU at a packet audio time."""

    time_ns: int
    position_site_m: Vector3
    # False when the range came from a nominal / far-field default, not a solve.
    distance_observed: bool = True


@dataclass(frozen=True, slots=True)
class TimedNodeLocalBearing:
    """A bearing in the node-local frame (azimuth CCW from body +X, elevation up)."""

    time_ns: int
    azimuth_deg: float
    elevation_deg: float


@dataclass(frozen=True, slots=True)
class TimedSiteBearing:
    """A bearing expressed as a site ENU direction vector from the node (any length > 0)."""

    time_ns: int
    direction_site: Vector3


def node_pose_from_node_spec(spec: NodeSpec) -> NodePose:
    """Pose of a registered node (``NodeRuntime.spec`` already carries operator overrides)."""
    if spec.position_m is None:
        raise ValueError(f"node {spec.id!r} has no site position_m; register it in the site frame first")
    return NodePose(
        node_id=spec.id,
        position_site_m=_as_vector3(spec.position_m),
        orientation=spec.orientation,
    )


def listener_pose_for_node(node_pose: NodePose) -> ListenerPose:
    """Single-node render: the listener is the node, so listener frame == node-local frame."""
    return ListenerPose(
        listener_id=node_pose.node_id,
        position_site_m=node_pose.position_site_m,
        orientation=node_pose.orientation,
    )


def listener_pose_at_site_point(
    listener_id: str,
    position_site_m: Sequence[float],
    compass_heading_deg: float,
) -> ListenerPose:
    """Level listener at a site point facing a compass heading (0 = north, 90 = east).

    ``orientation_rotation_matrix`` measures yaw CCW from east, so yaw = 90 - heading.
    """
    yaw_deg = math.remainder(90.0 - float(compass_heading_deg), 360.0)
    return ListenerPose(
        listener_id=listener_id,
        position_site_m=_as_vector3(position_site_m),
        orientation=NodeOrientation(yaw_deg=yaw_deg),
    )


def site_position_to_node_local(position_site_m: Sequence[float], node_pose: NodePose) -> NDArray[np.float64]:
    return np.asarray(
        world_to_node_local(_as_vector3(position_site_m), np.asarray(node_pose.position_site_m), node_pose.orientation),
        dtype=np.float64,
    )


def node_local_position_to_site(position_node_local_m: Sequence[float], node_pose: NodePose) -> NDArray[np.float64]:
    return sensor_world_position_m(node_pose.position_site_m, node_pose.orientation, position_node_local_m)


def site_position_to_listener_frame(position_site_m: Sequence[float], listener_pose: ListenerPose) -> NDArray[np.float64]:
    # The listener frame is a rigid body frame like a node's, so the same transform applies.
    return np.asarray(
        world_to_node_local(
            _as_vector3(position_site_m), np.asarray(listener_pose.position_site_m), listener_pose.orientation
        ),
        dtype=np.float64,
    )


def node_local_bearing_from_site_direction(direction_site: Sequence[float], node_pose: NodePose) -> NDArray[np.float64]:
    """Unit node-local direction of a site ENU direction vector (rotation only)."""
    tip_site = np.asarray(node_pose.position_site_m, dtype=np.float64) + np.asarray(direction_site, dtype=np.float64)
    local = site_position_to_node_local(tip_site, node_pose)
    return local / _checked_norm(local, "site bearing direction")


def polar_from_cartesian(position_m: Sequence[float]) -> tuple[float, float, float]:
    """(azimuth_deg in (-180, 180], elevation_deg, distance_m) in the AmbiX convention."""
    vector = np.asarray(position_m, dtype=np.float64)
    distance_m = _checked_norm(vector, "source position")
    azimuth_rad, elevation_rad = azimuth_elevation_from_unit_direction(vector)
    return float(np.degrees(azimuth_rad)), float(np.degrees(elevation_rad)), distance_m


def cartesian_from_polar(azimuth_deg: float, elevation_deg: float, distance_m: float) -> NDArray[np.float64]:
    unit = unit_direction_from_azimuth_elevation(math.radians(azimuth_deg), math.radians(elevation_deg))
    return np.asarray(unit, dtype=np.float64) * float(distance_m)


def direction_sample_from_site_position(
    timed_position: TimedSitePosition,
    node_pose: NodePose,
    listener_pose: ListenerPose,
) -> SourceDirectionSample:
    node_local = site_position_to_node_local(timed_position.position_site_m, node_pose)
    listener_local = site_position_to_listener_frame(timed_position.position_site_m, listener_pose)
    return _direction_sample(timed_position.time_ns, node_local, listener_local, timed_position.distance_observed)


def direction_sample_from_node_local_bearing(
    bearing: TimedNodeLocalBearing,
    node_pose: NodePose,
    listener_pose: ListenerPose,
    nominal_distance_m: float,
) -> SourceDirectionSample:
    """Bearing-only sample: placed at the nominal distance, ``distance_observed=False``."""
    if not (math.isfinite(nominal_distance_m) and nominal_distance_m > 0.0):
        raise ValueError(f"nominal_distance_m must be positive and finite, got {nominal_distance_m!r}")
    node_local = cartesian_from_polar(bearing.azimuth_deg, bearing.elevation_deg, nominal_distance_m)
    position_site = node_local_position_to_site(node_local, node_pose)
    listener_local = site_position_to_listener_frame(position_site, listener_pose)
    return _direction_sample(bearing.time_ns, node_local, listener_local, distance_observed=False)


def node_local_bearings_from_site_bearings(
    site_bearings: Sequence[TimedSiteBearing],
    node_pose: NodePose,
) -> tuple[TimedNodeLocalBearing, ...]:
    """Rotate site-frame bearings (e.g. a single-tetra offline solve in site axes) into the node frame."""
    bearings: list[TimedNodeLocalBearing] = []
    for site_bearing in site_bearings:
        azimuth_deg, elevation_deg, _ = polar_from_cartesian(
            node_local_bearing_from_site_direction(site_bearing.direction_site, node_pose)
        )
        bearings.append(TimedNodeLocalBearing(site_bearing.time_ns, azimuth_deg, elevation_deg))
    return tuple(bearings)


def timed_site_positions_from_trajectory_points(
    points: Sequence[SourceTrajectoryPoint],
    *,
    distance_observed: bool,
) -> tuple[TimedSitePosition, ...]:
    """Adapt C2 ``source_trajectory_points`` rows; the caller states whether range was solved."""
    return tuple(
        TimedSitePosition(
            time_ns=int(point.time_ns),
            position_site_m=(float(point.x_m), float(point.y_m), float(point.z_m)),
            distance_observed=distance_observed,
        )
        for point in points
    )


def source_trajectory_from_site_positions(
    *,
    source_id: str,
    track_id: str | None,
    origin: TrajectoryOrigin,
    positions: Sequence[TimedSitePosition],
    activity_intervals: Sequence[ActivityInterval],
    node_pose: NodePose,
    listener_pose: ListenerPose | None = None,
    label: str | None = None,
    label_category: str | None = None,
) -> SourceTrajectory:
    """Trajectory from site positions; ``listener_pose`` defaults to the node itself."""
    resolved_listener = listener_pose if listener_pose is not None else listener_pose_for_node(node_pose)
    ordered = _sorted_unique_by_time(positions)
    samples = tuple(direction_sample_from_site_position(item, node_pose, resolved_listener) for item in ordered)
    return SourceTrajectory(
        source_id=source_id,
        track_id=track_id,
        node_id=node_pose.node_id,
        origin=origin,
        samples=samples,
        activity_intervals=tuple(activity_intervals),
        label=label,
        label_category=label_category,
    )


def source_trajectory_from_node_local_bearings(
    *,
    source_id: str,
    track_id: str | None,
    origin: TrajectoryOrigin,
    bearings: Sequence[TimedNodeLocalBearing],
    activity_intervals: Sequence[ActivityInterval],
    node_pose: NodePose,
    object_recording_config: ObjectRecordingConfig,
    listener_pose: ListenerPose | None = None,
    label: str | None = None,
    label_category: str | None = None,
) -> SourceTrajectory:
    """Bearing-only trajectory (single tetra) at the configured nominal distance, flagged unobserved."""
    resolved_listener = listener_pose if listener_pose is not None else listener_pose_for_node(node_pose)
    nominal_distance_m = float(object_recording_config.single_node_nominal_distance_m)
    ordered = _sorted_unique_by_time(bearings)
    samples = tuple(
        direction_sample_from_node_local_bearing(item, node_pose, resolved_listener, nominal_distance_m)
        for item in ordered
    )
    return SourceTrajectory(
        source_id=source_id,
        track_id=track_id,
        node_id=node_pose.node_id,
        origin=origin,
        samples=samples,
        activity_intervals=tuple(activity_intervals),
        label=label,
        label_category=label_category,
    )


def node_local_position_of_sample(sample: SourceDirectionSample) -> NDArray[np.float64]:
    """Node-local Cartesian source position (the extractor's near-field steering point)."""
    return cartesian_from_polar(
        sample.node_local_azimuth_deg, sample.node_local_elevation_deg, sample.node_local_distance_m
    )


def listener_position_of_sample(sample: SourceDirectionSample) -> NDArray[np.float64]:
    return cartesian_from_polar(sample.listener_azimuth_deg, sample.listener_elevation_deg, sample.listener_distance_m)


def _direction_sample(
    time_ns: int,
    node_local_m: NDArray[np.float64],
    listener_local_m: NDArray[np.float64],
    distance_observed: bool,
) -> SourceDirectionSample:
    node_azimuth_deg, node_elevation_deg, node_distance_m = polar_from_cartesian(node_local_m)
    listener_azimuth_deg, listener_elevation_deg, listener_distance_m = polar_from_cartesian(listener_local_m)
    return SourceDirectionSample(
        time_ns=int(time_ns),
        node_local_azimuth_deg=node_azimuth_deg,
        node_local_elevation_deg=node_elevation_deg,
        node_local_distance_m=node_distance_m,
        listener_azimuth_deg=listener_azimuth_deg,
        listener_elevation_deg=listener_elevation_deg,
        listener_distance_m=listener_distance_m,
        distance_observed=bool(distance_observed),
    )


def _sorted_unique_by_time(items: Sequence) -> list:
    if not items:
        raise ValueError("a source trajectory needs at least one timed sample")
    ordered = sorted(items, key=lambda item: item.time_ns)
    for previous, current in zip(ordered, ordered[1:]):
        if current.time_ns == previous.time_ns:
            raise ValueError(f"duplicate trajectory sample time {current.time_ns} ns")
    return ordered


def _checked_norm(vector: NDArray[np.float64], what: str) -> float:
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{what} is not finite: {vector.tolist()}")
    norm = float(np.linalg.norm(vector))
    if norm <= MINIMUM_RESOLVABLE_SOURCE_DISTANCE_M:
        raise ValueError(f"{what} coincides with the frame origin; direction is undefined")
    return norm


def _as_vector3(values: Sequence[float]) -> Vector3:
    if len(values) != 3:
        raise ValueError(f"expected a 3-vector, got {len(values)} components")
    return (float(values[0]), float(values[1]), float(values[2]))
