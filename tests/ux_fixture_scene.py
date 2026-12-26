"""The invented site the UX harness shows (``minimappr-frontend/tests/ux``).

Built from the server's own models, so a wrong field fails here. ``ux_fixture_recorder``
stores the scene in a real database and records what the API answers.

Everything is dated against ``SCENE_NOW_NS``, 2026-06-10 10:00 in Chicago (15:00 UTC), and all
times are whole milliseconds: JavaScript cannot hold nanoseconds exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from minimappr.models import (
    AlertStatus,
    BirdEntity,
    BirdEntityListResponse,
    DetectionEvent,
    DetectionSolveBearing,
    GeoPoint,
    NodeSpec,
    TimeQuality,
    TrackState,
    ZoneOccupancyState,
    ZoneSpec,
)

SCENE_NOW_NS = 1_781_103_600_000_000_000
SECOND_NS = 1_000_000_000
MINUTE_NS = 60 * SECOND_NS
HOUR_NS = 60 * MINUTE_NS
DAY_NS = 24 * HOUR_NS

SITE_ORIGIN = GeoPoint(lat=40.0, lon=-88.0, alt_m=220.0)
METRES_PER_DEGREE_LAT = 111_194.9
METRES_PER_DEGREE_LON = 85_180.2

NODE_POSITIONS_M = {"creek": (0.0, 0.0, 0.0), "orchard": (150.0, 40.0, 0.0), "ridge": (60.0, 170.0, 5.0)}
NODE_LAST_SEEN_AGO_NS = {"creek": SECOND_NS, "orchard": 2 * SECOND_NS, "ridge": 2 * HOUR_NS}

# The server has no separate status for a failed action at this base; package 0D adds one.
FAILED_ACTION_ALERT_STATUS = AlertStatus.ESCALATED.value


def geo_of(position_m: tuple[float, float, float]) -> GeoPoint:
    return GeoPoint(
        lat=round(SITE_ORIGIN.lat + position_m[1] / METRES_PER_DEGREE_LAT, 7),
        lon=round(SITE_ORIGIN.lon + position_m[0] / METRES_PER_DEGREE_LON, 7),
        alt_m=SITE_ORIGIN.alt_m + position_m[2],
    )


def scene_nodes() -> list[tuple[NodeSpec, int]]:
    """Creek and Orchard are online, Ridge has been silent for two hours."""
    return [
        (
            NodeSpec(
                id=node_id,
                node_type="sirith_tetra",
                position_m=position_m,
                position_geo=geo_of(position_m),
                sensor_offsets_m=[(0.05, 0.05, 0.05), (0.05, -0.05, -0.05), (-0.05, 0.05, -0.05), (-0.05, -0.05, 0.05)],
                capabilities=["audio"],
            ),
            SCENE_NOW_NS - NODE_LAST_SEEN_AGO_NS[node_id],
        )
        for node_id, position_m in NODE_POSITIONS_M.items()
    ]


def _detection(
    detection_id: str,
    label: str,
    node_id: str,
    *,
    heard_ago_ns: int,
    report_delay_ns: int = SECOND_NS,
    display_mode: str = "node_only",
    position_m: tuple[float, float, float] | None = None,
    label_confidence: float = 0.9,
    confidence: float = 0.8,
    winner: str = "birdnet",
    other_scores: dict[str, float] | None = None,
    feature_summary: dict[str, Any] | None = None,
    has_audio: bool = True,
    track_id: str | None = None,
) -> DetectionEvent:
    heard_ns = SCENE_NOW_NS - heard_ago_ns
    located = position_m or NODE_POSITIONS_M[node_id]
    has_solve = display_mode != "node_only"
    return DetectionEvent(
        id=detection_id,
        source_node_id=node_id,
        timestamp_ns=heard_ns,
        toa_ns=heard_ns,
        tor_ns=heard_ns + report_delay_ns,
        time_quality=TimeQuality.GPS_LOCKED,
        reporting_modality="localized" if has_solve else "omni",
        spatial_display_mode=display_mode,
        position_m=located,
        position_geo=geo_of(located),
        position_covariance_m2=[[9.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 16.0]] if display_mode == "localized" else None,
        confidence=confidence,
        gdop=2.0 if display_mode == "localized" else float("inf"),
        label=label,
        label_category="wildlife",
        label_confidence=label_confidence,
        received_level_db=-48.5,
        track_id=track_id,
        source_sensors=[f"{node_id}:0", f"{node_id}:1"],
        reference_sensor=f"{node_id}:0",
        classifier_scores={label: label_confidence, **(other_scores or {})},
        feature_summary={"spatial_display_mode": display_mode, "winner_member": winner, **(feature_summary or {})},
        snippet_path=f"snippets/{detection_id}.wav" if has_audio else None,
    )


def _blue_jay_bearing() -> dict[str, Any]:
    return DetectionSolveBearing(
        origin_node_id="orchard",
        origin_position_m=NODE_POSITIONS_M["orchard"],
        origin_geo=geo_of(NODE_POSITIONS_M["orchard"]),
        bearing_deg=60.0,
        half_width_deg=12.0,
        elevation_deg=8.0,
        range_projection_mode="range_boundary",
        range_observable=False,
    ).model_dump(mode="json")


def live_scene_detections() -> list[DetectionEvent]:
    """The calls in the live list, newest first by sound time except the delayed ``call-5``."""
    return [
        _detection(
            "call-0", "American Robin", "creek", heard_ago_ns=20 * SECOND_NS, display_mode="localized",
            position_m=(24.0, 18.0, 6.0), label_confidence=0.95, confidence=0.12,
            other_scores={"Wood Thrush": 0.31, "Veery": 0.08},
        ),
        # Another robin: only Orchard heard it, and it belongs to the bird ``entity-orchard-robin``.
        _detection("call-1", "American Robin", "orchard", heard_ago_ns=25 * SECOND_NS, label_confidence=0.81),
        _detection(
            "call-2", "Song Sparrow", "creek", heard_ago_ns=35 * SECOND_NS, display_mode="localized",
            position_m=(-30.0, 42.0, 2.0), label_confidence=0.88, confidence=0.74,
        ),
        _detection(
            "call-3", "Blue Jay", "orchard", heard_ago_ns=45 * SECOND_NS, display_mode="bearing_only",
            position_m=(193.3, 65.0, 7.0), label_confidence=0.86, confidence=0.4,
            feature_summary={
                "localization_range_projection_mode": "range_boundary",
                "localization_range_observability": 0.0,
                "localization_solve_bearing": _blue_jay_bearing(),
            },
        ),
        _detection("call-4", "Northern Cardinal", "creek", heard_ago_ns=55 * SECOND_NS, label_confidence=0.79, has_audio=False),
        _detection(
            "call-5", "Black-capped Chickadee", "orchard", heard_ago_ns=3 * MINUTE_NS,
            report_delay_ns=3 * MINUTE_NS - 2 * SECOND_NS, label_confidence=0.83,
        ),
    ]


@dataclass(frozen=True, slots=True)
class SceneReview:
    detection_id: str
    review_state: str
    review_label: str | None
    review_notes: str | None


SCENE_REVIEWS = [
    SceneReview("past-robin-0", "confirmed", None, None),
    SceneReview("past-robin-1", "confirmed", "Song Sparrow", "buzzy ending"),
    SceneReview("past-jay-0", "rejected", None, "hawk imitation"),
]


def past_scene_detections() -> list[DetectionEvent]:
    """Calls of the last days, too old for the live list; they fill the Analysis pages."""
    # label -> hours before now, one call each, at 43 minutes past that hour
    hours_ago_by_label = {
        ("past-robin", "American Robin"): (2, 2, 3, 4, 5, 26, 50, 122),
        ("past-sparrow", "Song Sparrow"): (3, 4, 12, 75),
        ("past-jay", "Blue Jay"): (2, 7),
        ("past-heron", "Black-crowned Night Heron"): (13,),
    }
    detections = []
    for (id_prefix, label), hours_ago in hours_ago_by_label.items():
        for index, hours in enumerate(hours_ago):
            located = index % 2 == 0
            detections.append(
                _detection(
                    f"{id_prefix}-{index}", label, "creek",
                    heard_ago_ns=hours * HOUR_NS - 43 * MINUTE_NS - index * SECOND_NS,
                    display_mode="localized" if located else "node_only",
                    position_m=(24.0 + index, 18.0, 6.0) if located else None,
                    winner="yamnet" if label == "Blue Jay" else "birdnet",
                )
            )
    return detections


def scene_tracks() -> list[TrackState]:
    return [
        TrackState(
            id="track-goose",
            first_seen_ns=SCENE_NOW_NS - 90 * SECOND_NS,
            last_seen_ns=SCENE_NOW_NS - 3 * SECOND_NS,
            position_m=(80.0, 95.0, 30.0),
            position_geo=geo_of((80.0, 95.0, 30.0)),
            position_covariance_m2=[[16.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 36.0]],
            velocity_mps=(6.0, 2.0, 0.0),
            label="Canada Goose",
            label_category="wildlife",
            confidence=0.77,
            update_count=9,
            status="confirmed",
            tqi=0.7,
        )
    ]


def scene_alerts() -> list[dict[str, Any]]:
    """One alert of each status, plus an old open one from a transcript rule: no detection, no track."""
    return [
        {
            "alert_id": "alert-open", "timestamp_ns": SCENE_NOW_NS - 20 * SECOND_NS, "rule_id": "robin-near-creek",
            "detection_id": "call-0", "track_id": None, "destination": "cop", "priority": "high",
            "status": AlertStatus.SENT.value, "payload": {"message": "American Robin near Creek"},
        },
        {
            "alert_id": "alert-failed", "timestamp_ns": SCENE_NOW_NS - 90 * SECOND_NS, "rule_id": "goose-camera",
            "detection_id": None, "track_id": "track-goose", "destination": "effector", "priority": "medium",
            "status": FAILED_ACTION_ALERT_STATUS,
            "payload": {"message": "Point camera at Canada Goose", "error": "camera offline", "delivered": False},
        },
        {
            "alert_id": "alert-dismissed", "timestamp_ns": SCENE_NOW_NS - 2 * MINUTE_NS, "rule_id": "jay-loud",
            "detection_id": "call-3", "track_id": None, "destination": "cop", "priority": "low",
            "status": AlertStatus.DISMISSED.value, "payload": {"message": "Blue Jay calling"},
        },
        {
            "alert_id": "alert-acknowledged", "timestamp_ns": SCENE_NOW_NS - 9 * MINUTE_NS, "rule_id": "goose-overhead",
            "detection_id": None, "track_id": "track-goose", "destination": "cop", "priority": "medium",
            "status": AlertStatus.ACKNOWLEDGED.value, "payload": {"message": "Canada Goose overhead"},
        },
        {
            "alert_id": "alert-transcript", "timestamp_ns": SCENE_NOW_NS - 20 * MINUTE_NS, "rule_id": "speech-help",
            "detection_id": None, "track_id": None, "destination": "cop", "priority": "high",
            "status": AlertStatus.SENT.value, "payload": {"message": "Speech transcript contained \"help me\""},
        },
    ]


def scene_zones() -> list[ZoneSpec]:
    return [
        ZoneSpec(
            id="zone-pond", name="Pond", zone_type="interest_zone",
            polygon_geo=[[40.0001, -88.0004], [40.0001, -87.9997], [40.0006, -87.9997], [40.0006, -88.0004]],
            properties={"note": "nesting"},
        ),
        ZoneSpec(
            id="zone-road", name="Road", zone_type="exclusion_zone",
            polygon_geo=[[39.9990, -88.0010], [39.9990, -87.9980], [39.9993, -87.9980], [39.9993, -88.0010]],
        ),
    ]


def scene_zone_occupancy() -> list[ZoneOccupancyState]:
    return [
        ZoneOccupancyState(
            zone_id=zone.id, zone_name=zone.name, zone_type=zone.zone_type, occupied=False, updated_ns=SCENE_NOW_NS
        )
        for zone in scene_zones()
    ]


def scene_entities() -> BirdEntityListResponse:
    """A robin that only Orchard heard. It is not the robin of ``call-0`` and has no position."""
    heard_ns = SCENE_NOW_NS - 25 * SECOND_NS
    return BirdEntityListResponse(
        enabled=True,
        generated_ns=SCENE_NOW_NS,
        entities=[
            BirdEntity(
                id="entity-orchard-robin", state="heard_nearby", label_category="wildlife",
                species_top_label="American Robin", species_top_probability=0.81,
                species_belief={"American Robin": 0.81}, reporting_node_id="orchard", reporting_node_ids=["orchard"],
                canonical_detection_id="call-1", first_heard_ns=heard_ns, last_heard_ns=heard_ns, last_pulse_ns=heard_ns,
                detection_count=1,
            )
        ],
    )
