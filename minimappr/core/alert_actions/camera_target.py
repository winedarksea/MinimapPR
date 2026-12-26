"""Where a camera may point for an alert: its live track, or where its sound was heard.

Same rules as automatic aim (``effector_aim_target.py``), except that a person may ask
about an old sound. A position counts as located only when its record says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from minimappr.core.alert_actions.contract import AlertSubject
from minimappr.core.effector_aim_target import (
    PLACED_AT_NODE_REASON,
    detection_is_direction_only,
    track_is_located,
)
from minimappr.core.effectors.automatic_aim import AutomaticAimConfig, target_age_refusal
from minimappr.core.effectors.follow_endings import (
    NO_TRACK,
    TRACK_DIRECTION_ONLY,
    TRACK_HEARD_ONLY,
    TRACK_LOST,
    TRACK_NOT_MEASURED,
)
from minimappr.core.federation import ACTIVE_TRACK_STATUSES
from minimappr.core.heard_call_evidence import direction_of_position
from minimappr.core.range_projection import RANGE_REFINED, normalize_range_mode, range_mode_is_unobservable
from minimappr.models import Vec3

LIVE_TRACK = "live_track"
WHERE_HEARD = "where_heard"
DIRECTION_HEARD = "direction_heard"

_NANOSECONDS = 1_000_000_000
# No site is larger than the Earth, and SQLite holds no larger time. Damaged numbers beyond
# these overflow in later arithmetic.
_FARTHEST_COORDINATE_M = 13_000_000
_LATEST_TIME_NS = 2**63 - 1


@dataclass(frozen=True, slots=True)
class CameraTarget:
    # For ``direction_heard`` it is a point at an assumed distance: good to aim at, not to show.
    basis: str
    position_m: Vec3
    heard_ns: int
    label: str | None
    track_id: str | None = None
    # For ``direction_heard``: the microphone node, and the compass bearing from it.
    heard_from_node_id: str | None = None
    bearing_deg: float | None = None

    def described(self, *, now_ns: int) -> dict[str, Any]:
        return {
            "basis": self.basis,
            "label": self.label,
            "track_id": self.track_id,
            "position_m": list(self.position_m) if self.basis != DIRECTION_HEARD else None,
            "heard_from_node_id": self.heard_from_node_id,
            "bearing_deg": self.bearing_deg,
            "heard_ns": self.heard_ns,
            "age_seconds": round(max(0.0, (now_ns - self.heard_ns) / _NANOSECONDS), 1),
        }


async def camera_target_for_alert(
    alert: AlertSubject, *, storage: Any, camera_position_m: Vec3 | None, config: AutomaticAimConfig, now_ns: int
) -> CameraTarget | str:
    """The point to aim at, or the reason there is none."""
    target = await _live_track_target(alert, storage=storage, config=config, now_ns=now_ns)
    if target is None:
        target = await _heard_target(
            alert, storage=storage, camera_position_m=camera_position_m, config=config, now_ns=now_ns
        )
    # The ONVIF driver would take an unknown position for the site origin.
    if isinstance(target, CameraTarget) and camera_position_m is None:
        return "camera_position_unknown"
    return target


async def _live_track_target(
    alert: AlertSubject, *, storage: Any, config: AutomaticAimConfig, now_ns: int
) -> CameraTarget | None:
    target = await live_track_target(alert, storage=storage, config=config, now_ns=now_ns)
    return target if isinstance(target, CameraTarget) else None


async def live_track_target(
    alert: AlertSubject, *, storage: Any, config: AutomaticAimConfig, now_ns: int
) -> CameraTarget | str:
    """Where the alert's track is now, or why that is not known. Never another track."""
    if alert.track_id is None:
        return NO_TRACK
    track = await storage.get_track(alert.track_id)
    if track is None or track.status not in ACTIVE_TRACK_STATUSES:
        return TRACK_LOST
    if track.first_seen_ns > alert.timestamp_ns:
        # Track numbers start again with the server: this is another track.
        return TRACK_LOST
    age_refusal = target_age_refusal(track.last_seen_ns, now_ns=now_ns, max_age_seconds=config.max_target_age_seconds)
    if age_refusal is not None:
        return TRACK_LOST if age_refusal == "target_too_old" else age_refusal
    if not track_is_located(track):
        return TRACK_HEARD_ONLY
    # Tracks also take positions with an assumed distance, and do not say so themselves. The
    # detection that placed it does; if something else moved it since, nobody can tell.
    placed_by = await storage.newest_detection_of_track(track.id)
    if placed_by is None or placed_by.timestamp_ns < track.last_seen_ns:
        return TRACK_NOT_MEASURED
    if placed_by.reporting_modality != "localized":
        return TRACK_HEARD_ONLY
    if detection_is_direction_only(placed_by):
        return TRACK_DIRECTION_ONLY
    range_mode = placed_by.feature_summary.get("localization_range_projection_mode")
    position_m = _position(track.position_m)
    if position_m is None or not _distance_was_measured(range_mode, placed_by.spatial_display_mode):
        return TRACK_NOT_MEASURED
    return CameraTarget(
        basis=LIVE_TRACK, position_m=position_m, heard_ns=track.last_seen_ns, label=track.label, track_id=track.id
    )


async def _heard_target(
    alert: AlertSubject, *, storage: Any, camera_position_m: Vec3 | None, config: AutomaticAimConfig, now_ns: int
) -> CameraTarget | str:
    evidence = alert.evidence
    if evidence is None:
        return "evidence_unreadable" if alert.evidence_is_unreadable else "no_position"
    display_mode = evidence.get("spatial_display_mode")
    if evidence.get("reporting_modality") != "localized" or display_mode == "node_only":
        return PLACED_AT_NODE_REASON
    position_m, heard_ns = _position(evidence.get("position_m")), evidence.get("event_time_ns")
    if position_m is None or type(heard_ns) is not int or not 0 <= heard_ns <= _LATEST_TIME_NS:
        return "evidence_unreadable"
    # Of the age rule only the future part applies: a person may ask about any old sound.
    age_refusal = target_age_refusal(heard_ns, now_ns=now_ns, max_age_seconds=config.max_target_age_seconds)
    if age_refusal == "target_time_in_future":
        return age_refusal
    label = evidence.get("label")
    target = CameraTarget(
        basis=WHERE_HEARD,
        position_m=position_m,
        heard_ns=heard_ns,
        label=label if isinstance(label, str) else None,
    )
    range_mode = evidence.get("range_projection_mode")
    if _distance_was_measured(range_mode, display_mode):
        return target
    direction = await _direction_heard(
        position_m,
        evidence.get("source_node_id"),
        storage=storage,
        camera_position_m=camera_position_m,
        config=config,
    )
    if isinstance(direction, _DirectionHeard):
        return replace(
            target, basis=DIRECTION_HEARD, heard_from_node_id=direction.node_id, bearing_deg=direction.bearing_deg
        )
    if direction in ("camera_position_unknown", PLACED_AT_NODE_REASON):
        return direction
    is_known_bearing = display_mode == "bearing_only" or (
        isinstance(range_mode, str) and range_mode_is_unobservable(range_mode)
    )
    return direction if is_known_bearing else "distance_not_recorded"


def _distance_was_measured(range_mode: Any, display_mode: Any) -> bool:
    """Only what says so counts: a missing or new mode is no evidence."""
    return (
        display_mode == "localized" and isinstance(range_mode, str) and normalize_range_mode(range_mode) == RANGE_REFINED
    )


@dataclass(frozen=True, slots=True)
class _DirectionHeard:
    node_id: str
    bearing_deg: float


async def _direction_heard(
    position_m: Vec3, source_node_id: Any, *, storage: Any, camera_position_m: Vec3 | None, config: AutomaticAimConfig
) -> _DirectionHeard | str:
    """Along a bearing a camera sees the source only from beside the microphones."""
    if camera_position_m is None:
        return "camera_position_unknown"
    node = await storage.get_node_by_id(source_node_id) if isinstance(source_node_id, str) else None
    node_position_m = _position(node["position_m"]) if node is not None else None
    # A node that moves may have stood elsewhere when it heard this.
    if node_position_m is None or node["mobility"] != "stationary":
        return "bearing_origin_unknown"
    if math.dist(camera_position_m, node_position_m) > config.bearing_only_max_node_distance_m:
        return "bearing_only_camera_far"
    direction = direction_of_position(position_m, node_position_m)
    if direction is None:
        return PLACED_AT_NODE_REASON
    return _DirectionHeard(node_id=source_node_id, bearing_deg=direction["bearing_deg"])


def _position(value: Any) -> Vec3 | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    # False for NaN too. Compared before any conversion: a long integer has no float.
    if not all(type(item) in (int, float) and abs(item) <= _FARTHEST_COORDINATE_M for item in value):
        return None
    return (float(value[0]), float(value[1]), float(value[2]))
