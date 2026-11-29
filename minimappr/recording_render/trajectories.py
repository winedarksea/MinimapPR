"""Build capture-sample-domain object trajectories from stored tracks + detections."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from minimappr.recording_render.render_types import TrackTrajectory

logger = logging.getLogger(__name__)


async def query_track_trajectories(
    db_storage: Any,  # minimappr.storage.db.Storage
    start_ns: int,
    end_ns: int,
    total_samples: int,
    capture_rate_hz: int,
) -> list[TrackTrajectory]:
    """Query the DB for tracks eligible for object rendering."""
    if db_storage is None:
        return []
    try:
        rows = await db_storage.query_tracks_in_window(start_ns, end_ns)
    except Exception as exc:
        logger.warning("trajectory query failed: %s", exc)
        return []

    trajectories: list[TrackTrajectory] = []
    for row in rows:
        track_id = row["track_id"]
        detections = await db_storage.query_detections_for_track(track_id, start_ns, end_ns)
        waypoints: list[tuple[int, tuple[float, float, float]]] = []
        label_confidences: list[float] = []
        localization_confidences: list[float] = []
        track_confidence = float(row.get("confidence") or 0.0)
        for det in detections:
            pos = _detection_position_m(det)
            waypoints.extend(
                _detection_waypoints_for_export(
                    det,
                    start_ns,
                    end_ns,
                    total_samples,
                    capture_rate_hz,
                    pos,
                )
            )
            label_confidences.append(float(det.get("label_confidence") or 0.0))
            localization_confidences.append(float(det.get("confidence") or 0.0))
        if waypoints:
            waypoints = _dedupe_sorted_waypoints(waypoints)
            detection_localization_confidence = (
                float(np.mean(localization_confidences))
                if localization_confidences
                else 0.0
            )
            trajectories.append(
                TrackTrajectory(
                    track_id=track_id,
                    waypoints=waypoints,
                    label=str(row.get("label") or ""),
                    tqi=float(row.get("tqi") or 0.0),
                    label_confidence=(
                        float(np.mean(label_confidences))
                        if label_confidences
                        else track_confidence
                    ),
                    localization_confidence=max(
                        detection_localization_confidence,
                        track_confidence,
                    ),
                )
            )

    return trajectories


def _detection_position_m(det: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(det.get("x") or 0.0),
        float(det.get("y") or 0.0),
        float(det.get("z") or 0.0),
    )


def _detection_waypoints_for_export(
    det: dict[str, Any],
    start_ns: int,
    end_ns: int,
    total_samples: int,
    capture_rate_hz: int,
    pos: tuple[float, float, float],
) -> list[tuple[int, tuple[float, float, float]]]:
    report_start_ns = _optional_detection_int(det.get("report_window_start_ns"))
    report_end_ns = _optional_detection_int(det.get("report_window_end_ns"))
    if (
        report_start_ns is not None
        and report_end_ns is not None
        and report_end_ns >= start_ns
        and report_start_ns <= end_ns
    ):
        span_start_sample = _ns_to_capture_sample(
            max(start_ns, report_start_ns), start_ns, total_samples, capture_rate_hz
        )
        span_end_sample = _ns_to_capture_sample_exclusive(
            min(end_ns, report_end_ns), start_ns, total_samples, capture_rate_hz
        )
        if span_end_sample > span_start_sample:
            return [
                (span_start_sample, pos),
                (max(span_start_sample, span_end_sample - 1), pos),
            ]

    det_ns = int(det.get("toa_ns") or det.get("timestamp_ns") or start_ns)
    return [(_ns_to_capture_sample(det_ns, start_ns, total_samples, capture_rate_hz), pos)]



def _optional_detection_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ns_to_capture_sample(
    value_ns: int,
    start_ns: int,
    total_samples: int,
    capture_rate_hz: int,
) -> int:
    if total_samples <= 0:
        return 0
    sample = int(round((value_ns - start_ns) * capture_rate_hz / 1_000_000_000))
    return max(0, min(total_samples - 1, sample))


def _ns_to_capture_sample_exclusive(
    value_ns: int,
    start_ns: int,
    total_samples: int,
    capture_rate_hz: int,
) -> int:
    if total_samples <= 0:
        return 0
    sample = int(round((value_ns - start_ns) * capture_rate_hz / 1_000_000_000))
    return max(0, min(total_samples, sample))


def _dedupe_sorted_waypoints(
    waypoints: list[tuple[int, tuple[float, float, float]]]
) -> list[tuple[int, tuple[float, float, float]]]:
    deduped: dict[int, tuple[float, float, float]] = {}
    for sample_offset, pos in waypoints:
        deduped[int(sample_offset)] = pos
    return sorted(deduped.items(), key=lambda item: item[0])
