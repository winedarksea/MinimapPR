"""Match server detections to logged clips and score the tetra array's bearings.

Pure functions over plain dicts (the JSONL clip records, the ``/api/v1/nodes``
entry and ``/api/v1/detections`` rows); no network or adb.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from tetra_bearing_math import (
    channel_index,
    circular_mean_deg,
    circular_std_deg,
    compass_bearing_deg,
    fit_plane_wave_direction,
    score_global_geometry,
    sensor_offsets_enu,
)

NANOSECONDS_PER_SECOND = 1e9
MICROSECONDS_PER_SECOND = 1e6
DEFAULT_WINDOW_PRE_S = 0.5
DEFAULT_WINDOW_POST_S = 2.0
# A 5 cm tetra's largest physical lag is ~146 us; past this a lag is unphysical.
IMPOSSIBLE_SAME_NODE_TDOA_S = 160e-6
# Every lag under this reads as "no direction" (correlation locked at zero lag).
ALL_ZERO_TDOA_S = 3e-6
# Placeholder positions within this of the node carry no direction.
MINIMUM_POSITION_BEARING_DISTANCE_M = 1e-3
SOLVE_BEARING_FEATURE_KEY = "localization_solve_bearing"
# tdoa_fit_clean: the fit over detections neither impossible nor all-zero.
BEARING_TYPES = ("solve_bearing", "position_bearing", "tdoa_fit_bearing", "tdoa_fit_clean_bearing")
ELEVATION_FIELD_BY_BEARING_TYPE = {
    "solve_bearing": "solve_elevation_deg",
    "position_bearing": "position_elevation_deg",
    "tdoa_fit_bearing": "tdoa_fit_elevation_deg",
    "tdoa_fit_clean_bearing": "tdoa_fit_clean_elevation_deg",
}
LOG_RECORD_CLIP = "clip"


@dataclass(frozen=True)
class MatchWindow:
    pre_s: float = DEFAULT_WINDOW_PRE_S
    post_s: float = DEFAULT_WINDOW_POST_S


def detection_time_s(detection: dict) -> float:
    return float(detection["timestamp_ns"]) / NANOSECONDS_PER_SECOND


def match_detections_to_clips(
    clips: list[dict], detections: list[dict], node_id: str, window: MatchWindow,
) -> list[tuple[dict, dict]]:
    """(clip, detection) pairs: this node's detections whose event time is in
    [start - pre, end + post]. A detection goes to the first clip that claims it."""
    seen_ids: set[str] = set()
    node_detections = []
    for detection in detections:
        identifier = str(detection.get("id"))
        if detection.get("source_node_id") != node_id or identifier in seen_ids or detection.get("timestamp_ns") is None:
            continue
        seen_ids.add(identifier)
        node_detections.append(detection)
    node_detections.sort(key=detection_time_s)
    claimed: set[str] = set()
    pairs = []
    for clip in sorted(clips, key=lambda record: record["mac_start_s"]):
        low = clip["mac_start_s"] - window.pre_s
        high = clip["mac_end_s"] + window.post_s
        for detection in node_detections:
            identifier = str(detection["id"])
            if identifier not in claimed and low <= detection_time_s(detection) <= high:
                claimed.add(identifier)
                pairs.append((clip, detection))
    return pairs


def _same_node_tdoas(detection: dict, node_id: str) -> tuple[dict[int, float], int | None]:
    tdoa_by_channel: dict[int, float] = {}
    for sensor_id, tdoa_s in (detection.get("tdoa_s") or {}).items():
        index = channel_index(sensor_id, node_id)
        if index is not None and tdoa_s is not None and math.isfinite(float(tdoa_s)):
            tdoa_by_channel[index] = float(tdoa_s)
    reference = detection.get("reference_sensor")
    reference_index = channel_index(reference, node_id) if isinstance(reference, str) else None
    return tdoa_by_channel, reference_index


def detection_bearings(detection: dict, node: dict, speed_of_sound_m_s: float) -> dict:
    """The three bearings (compass deg) a detection can state, plus TDOA flags."""
    node_id = node["id"]
    feature_summary = detection.get("feature_summary") or {}
    row: dict = {
        "id": detection.get("id"),
        "timestamp_s": detection_time_s(detection),
        "label": detection.get("label"),
        "label_confidence": detection.get("label_confidence"),
        "confidence": detection.get("confidence"),
        "spatial_display_mode": detection.get("spatial_display_mode"),
        "capability_tier": feature_summary.get("capability_tier"),
        "audio_degraded": (feature_summary.get("audio_quality") or {}).get("degraded"),
    }
    solve = feature_summary.get(SOLVE_BEARING_FEATURE_KEY)
    if isinstance(solve, dict) and solve.get("bearing_deg") is not None:
        row["solve_bearing_deg"] = float(solve["bearing_deg"]) % 360.0
        row["solve_elevation_deg"] = solve.get("elevation_deg")
        row["solve_range_observable"] = solve.get("range_observable")

    node_position = node.get("position_m")
    position = detection.get("position_m")
    if node_position and position:
        east = float(position[0]) - float(node_position[0])
        north = float(position[1]) - float(node_position[1])
        up = float(position[2]) - float(node_position[2]) if len(position) > 2 and len(node_position) > 2 else 0.0
        horizontal_m = math.hypot(east, north)
        row["position_offset_m"] = horizontal_m
        if horizontal_m > MINIMUM_POSITION_BEARING_DISTANCE_M:
            row["position_bearing_deg"] = compass_bearing_deg(east, north)
            row["position_elevation_deg"] = math.degrees(math.atan2(up, horizontal_m))

    tdoa_by_channel, reference_index = _same_node_tdoas(detection, node_id)
    row["tdoa_us"] = {f"ch{index}": value * MICROSECONDS_PER_SECOND for index, value in sorted(tdoa_by_channel.items())}
    row["reference_channel"] = reference_index
    non_reference = [value for index, value in tdoa_by_channel.items() if index != reference_index]
    row["tdoa_missing"] = not non_reference
    row["impossible"] = any(abs(value) > IMPOSSIBLE_SAME_NODE_TDOA_S for value in non_reference)
    row["all_zero"] = bool(non_reference) and all(abs(value) < ALL_ZERO_TDOA_S for value in non_reference)
    if reference_index is not None and node.get("sensor_offsets_m"):
        offsets = sensor_offsets_enu(node["sensor_offsets_m"], node.get("orientation"))
        fit = fit_plane_wave_direction(tdoa_by_channel, reference_index, offsets, speed_of_sound_m_s)
        if fit is not None:
            row["tdoa_fit_bearing_deg"] = fit.bearing_deg
            row["tdoa_fit_elevation_deg"] = fit.elevation_deg
            row["tdoa_fit_rms_residual_us"] = fit.rms_residual_s * MICROSECONDS_PER_SECOND
            row["tdoa_fit_measurement_count"] = fit.measurement_count
            row["tdoa_fit_ambiguous"] = fit.alternate_bearing_deg is not None
            row["tdoa_fit_alternate_bearing_deg"] = fit.alternate_bearing_deg
            row["tdoa_fit_alternate_elevation_deg"] = fit.alternate_elevation_deg
            if not row["impossible"] and not row["all_zero"]:
                row["tdoa_fit_clean_bearing_deg"] = fit.bearing_deg
                row["tdoa_fit_clean_elevation_deg"] = fit.elevation_deg
    return row


def _share(rows: list[dict], key: str) -> float | None:
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else None


def summarize_phone(phone: dict, rows: list[dict], clip_count: int) -> dict:
    summary: dict = {
        "phone": phone["phone"],
        "truth_bearing_deg": phone["truth_bearing_deg"],
        "clip_count": clip_count,
        "detection_count": len(rows),
        "impossible_share": _share(rows, "impossible"),
        "all_zero_share": _share(rows, "all_zero"),
        "tdoa_missing_share": _share(rows, "tdoa_missing"),
        "tdoa_fit_ambiguous_share": _share(rows, "tdoa_fit_ambiguous"),
        "mode_counts": dict(Counter(str(row.get("spatial_display_mode")) for row in rows)),
        "labels": dict(Counter(str(row.get("label")) for row in rows).most_common()),
    }
    for bearing_type in BEARING_TYPES:
        bearings = [row[f"{bearing_type}_deg"] for row in rows if row.get(f"{bearing_type}_deg") is not None]
        elevations = [float(row[ELEVATION_FIELD_BY_BEARING_TYPE[bearing_type]]) for row in rows
                      if row.get(ELEVATION_FIELD_BY_BEARING_TYPE[bearing_type]) is not None]
        mean = circular_mean_deg(bearings)
        summary[bearing_type] = {
            "count": len(bearings),
            "circular_mean_deg": mean,
            "circular_std_deg": circular_std_deg(bearings),
            "mean_elevation_deg": sum(elevations) / len(elevations) if elevations else None,
            "error_vs_truth_deg": None if mean is None else ((mean - phone["truth_bearing_deg"] + 180.0) % 360.0 - 180.0),
        }
    return summary


def phones_from_clips(clips: list[dict]) -> list[dict]:
    phones: dict[str, dict] = {}
    for clip in clips:
        phones.setdefault(clip["phone"], {
            "phone": clip["phone"], "serial": clip.get("serial"),
            "truth_bearing_deg": float(clip["truth_bearing_deg"]),
            "east_m": clip.get("east_m"), "north_m": clip.get("north_m"),
        })
    return list(phones.values())


def score_session(
    clips: list[dict], detections: list[dict], node: dict, window: MatchWindow, speed_of_sound_m_s: float,
) -> dict:
    pairs = match_detections_to_clips(clips, detections, node["id"], window)
    phones = phones_from_clips(clips)
    rows_by_phone: dict[str, list[dict]] = {phone["phone"]: [] for phone in phones}
    detection_rows = []
    for clip, detection in pairs:
        row = detection_bearings(detection, node, speed_of_sound_m_s)
        row.update({"phone": clip["phone"], "clip_index": clip.get("index"), "clip_name": clip.get("clip_name"),
                    "truth_bearing_deg": clip["truth_bearing_deg"]})
        rows_by_phone[clip["phone"]].append(row)
        detection_rows.append(row)
    clip_counts = Counter(clip["phone"] for clip in clips)
    summaries = [summarize_phone(phone, rows_by_phone[phone["phone"]], clip_counts[phone["phone"]]) for phone in phones]
    global_by_type = {}
    for bearing_type in BEARING_TYPES:
        scored = [summary for summary in summaries if summary[bearing_type]["circular_mean_deg"] is not None]
        global_by_type[bearing_type] = score_global_geometry(
            [summary["phone"] for summary in scored],
            [summary["truth_bearing_deg"] for summary in scored],
            [summary[bearing_type]["circular_mean_deg"] for summary in scored],
        )
    return {
        "node_id": node["id"],
        "node_position_m": node.get("position_m"),
        "node_orientation": node.get("orientation"),
        "speed_of_sound_m_s": speed_of_sound_m_s,
        "window": {"pre_s": window.pre_s, "post_s": window.post_s},
        "clip_count": len(clips),
        "matched_detection_count": len(detection_rows),
        "phones": summaries,
        "global": global_by_type,
        "detections": detection_rows,
    }
