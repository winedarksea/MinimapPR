"""Source trajectory contract (C2): settings keys, defaults and the frozen sub-config.

The live trajectory recorder (M8, ``core/track_trajectory_recorder.py``)
persists every applied tracker solve to ``source_trajectory_points`` and the
per-track activity spans to ``track_activity_intervals``. Writes are batched
off the position-observation drain: the drain only appends to a bounded
in-memory buffer, a background task flushes it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from minimappr.core.setting_spec import SettingSpec

DEFAULT_TRAJECTORY_RECORDING_ENABLED = True
DEFAULT_TRAJECTORY_RECORDING_FLUSH_INTERVAL_SECONDS = 1.0
DEFAULT_TRAJECTORY_RECORDING_MAX_BUFFERED_POINTS = 4096
DEFAULT_TRAJECTORY_RETENTION_SECONDS = 2_592_000.0  # 30 days
DEFAULT_TRACK_ACTIVITY_MERGE_GAP_SECONDS = 3.0

SOURCE_TRAJECTORY_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "trajectory_recording_enabled", bool, DEFAULT_TRAJECTORY_RECORDING_ENABLED, False,
        "Persist applied tracker solves and track activity spans (restart required: the "
        "recorder is built with the fusion node).",
    ),
    SettingSpec(
        "trajectory_recording_flush_interval_seconds", float,
        DEFAULT_TRAJECTORY_RECORDING_FLUSH_INTERVAL_SECONDS, False,
        "Batch flush period of the trajectory recorder.",
    ),
    SettingSpec(
        "trajectory_recording_max_buffered_points", int, DEFAULT_TRAJECTORY_RECORDING_MAX_BUFFERED_POINTS, False,
        "Bounded buffer between the drain and the DB; overflow drops the oldest point (counted), "
        "so a blocked DB never stalls the drain.",
    ),
    SettingSpec(
        "trajectory_retention_seconds", float, DEFAULT_TRAJECTORY_RETENTION_SECONDS, True,
        "Housekeeping deletes trajectory points and activity intervals older than this.",
    ),
    SettingSpec(
        "track_activity_merge_gap_seconds", float, DEFAULT_TRACK_ACTIVITY_MERGE_GAP_SECONDS, True,
        "Two activity observations of one track and label closer than this extend one interval.",
    ),
)

SOURCE_TRAJECTORY_SETTING_KEYS: tuple[str, ...] = tuple(spec.key for spec in SOURCE_TRAJECTORY_SETTING_SPECS)


@dataclass(frozen=True, slots=True)
class SourceTrajectoryConfig:
    recording_enabled: bool
    flush_interval_seconds: float
    max_buffered_points: int
    retention_seconds: float
    activity_merge_gap_seconds: float


def source_trajectory_config_from_settings(settings) -> SourceTrajectoryConfig:
    return SourceTrajectoryConfig(
        recording_enabled=bool(settings.trajectory_recording_enabled),
        flush_interval_seconds=float(settings.trajectory_recording_flush_interval_seconds),
        max_buffered_points=int(settings.trajectory_recording_max_buffered_points),
        retention_seconds=float(settings.trajectory_retention_seconds),
        activity_merge_gap_seconds=float(settings.track_activity_merge_gap_seconds),
    )


def source_trajectory_setting_errors(values) -> list[str]:
    errors: list[str] = []
    for key in ("trajectory_recording_flush_interval_seconds", "trajectory_retention_seconds"):
        value = getattr(values, key)
        if not (math.isfinite(value) and value > 0.0):
            errors.append(f"{key}: must be finite and > 0")
    merge_gap = getattr(values, "track_activity_merge_gap_seconds")
    if not (math.isfinite(merge_gap) and merge_gap >= 0.0):
        errors.append("track_activity_merge_gap_seconds: must be finite and >= 0")
    max_buffered = getattr(values, "trajectory_recording_max_buffered_points")
    if not (isinstance(max_buffered, int) and max_buffered >= 1):
        errors.append("trajectory_recording_max_buffered_points: must be an integer >= 1")
    return errors
