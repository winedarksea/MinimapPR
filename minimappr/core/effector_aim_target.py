"""Whether a detection says where to point a camera, and where that is.

Many detections carry a position that is not where the sound came from: the
microphone node's own position, or a point at an assumed distance along a
bearing. ``spatial_display_mode`` and the solve's range mode tell these apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Awaitable, Callable

from minimappr.core.effectors.automatic_aim import AutomaticAimConfig, target_age_refusal
from minimappr.core.entity_canonical_row_position import RAW_FIX_POSITION_FEATURE_KEY
from minimappr.core.handoff_spatial_status import LOCALIZATION_SOLVE_BEARING_FEATURE_KEY
from minimappr.core.position_observation import TRACKER_LOCALIZABLE_CAPABILITY_TIERS
from minimappr.core.range_projection import range_mode_is_unobservable
from minimappr.models import DetectionEvent, TrackState, Vec3

NodePositionLookup = Callable[[str], Awaitable[Vec3 | None]]

PLACED_AT_NODE_REASON = "placed_at_node"


@dataclass(frozen=True, slots=True)
class AimTarget:
    position_m: Vec3
    heard_ns: int


async def aim_target_for(
    *,
    detection: DetectionEvent | None,
    track: TrackState | None,
    camera_position_m: Vec3 | None,
    node_position: NodePositionLookup,
    config: AutomaticAimConfig,
    now_ns: int,
) -> AimTarget | str:
    """The point to aim at, or the reason there is none worth aiming at."""
    if detection is not None:
        position = await _detection_target(detection, track, camera_position_m, node_position, config)
        # A call without a position of its own can be placed at an earlier report of the
        # same animal (``entity_rule_evidence``). ``toa_ns`` then stays the report's.
        heard_ns = min(detection.timestamp_ns, detection.toa_ns)
    elif track is not None:
        position = _vec3(track.position_m) if track_is_located(track) else PLACED_AT_NODE_REASON
        heard_ns = track.last_seen_ns
    else:
        return "no_target_position"
    if isinstance(position, str):
        return position
    age_refusal = target_age_refusal(heard_ns, now_ns=now_ns, max_age_seconds=config.max_target_age_seconds)
    return age_refusal or AimTarget(position_m=position, heard_ns=heard_ns)


async def _detection_target(
    detection: DetectionEvent,
    track: TrackState | None,
    camera_position_m: Vec3 | None,
    node_position: NodePositionLookup,
    config: AutomaticAimConfig,
) -> Vec3 | str:
    if detection.spatial_display_mode == "node_only":
        return PLACED_AT_NODE_REASON
    if not detection_is_direction_only(detection):
        use_track = track is not None and track_is_located(track)
        return _vec3(track.position_m if use_track else detection.position_m)
    if camera_position_m is None:
        return "camera_position_unknown"
    bearing_origin = await _bearing_origin(detection, node_position)
    if bearing_origin is None:
        return "bearing_origin_unknown"
    if math.dist(camera_position_m, bearing_origin) > config.bearing_only_max_node_distance_m:
        return "bearing_only_camera_far"
    # A stored position can be the track's; only the raw fix lies on the bearing just measured.
    # Without a track, a raw fix here is left over from the row this detection replaced.
    raw_fix = detection.feature_summary.get(RAW_FIX_POSITION_FEATURE_KEY) if detection.track_id is not None else None
    return _vec3(raw_fix or detection.position_m)


def detection_is_direction_only(detection: DetectionEvent) -> bool:
    # The map draws "range_bearing_projected" as localized, but its distance is assumed too.
    return detection.spatial_display_mode == "bearing_only" or range_mode_is_unobservable(
        detection.feature_summary.get("localization_range_projection_mode")
    )


async def _bearing_origin(detection: DetectionEvent, node_position: NodePositionLookup) -> Vec3 | None:
    """Where the bearing starts: the middle of the microphones that measured it."""
    bearing = detection.feature_summary.get(LOCALIZATION_SOLVE_BEARING_FEATURE_KEY)
    if bearing is not None:
        return _vec3(bearing["origin_position_m"])
    if detection.source_node_id is None:
        return None
    return await node_position(detection.source_node_id)


def track_is_located(track: TrackState) -> bool:
    return track.capability_tier in TRACKER_LOCALIZABLE_CAPABILITY_TIERS


def _vec3(position: Vec3 | list[float]) -> Vec3:
    return (float(position[0]), float(position[1]), float(position[2]))
