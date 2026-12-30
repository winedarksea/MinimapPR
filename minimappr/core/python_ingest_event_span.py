"""Geometry-derived event span and coverage cap for a Python-ingest solve.

The sidecar derives these per layout (``localization_event_span.rs``); the
Python ingest path derives them per candidate from the registry's sensor
positions, with the same ``localization_event_timing`` rules, so a km-spread
cluster's far node is waited for and read on either path.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable

import numpy as np

from minimappr.core.node_registry_solve_snapshot import SolveGeometrySnapshot
from minimappr.core.node_temperature_override import apply_node_temperature_override
from minimappr.interfaces import EnvironmentReading
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.localization_event_timing import (
    DerivedEventTiming,
    EventTimingConfig,
    cross_node_geometry,
    derive_event_timing,
)

_NANOSECONDS_PER_SECOND = 1_000_000_000


def python_ingest_event_timing(
    *,
    settings,
    solve_geometry: SolveGeometrySnapshot,
    environment_provider,
    sensor_positions: dict[str, np.ndarray],
    node_local_window_seconds: float,
) -> DerivedEventTiming:
    """``solve_geometry``: the solve's one registry snapshot, so the span's node
    map and temperature override are the ones the solve itself uses
    (``solve_temperature_conditions``)."""
    sensor_ids = sorted(sensor_positions)
    sensor_node_ids = {sensor_id: solve_geometry.sensor_node_ids[sensor_id] for sensor_id in sensor_ids}
    centroid_m = np.mean(np.stack([np.asarray(sensor_positions[sensor_id], dtype=np.float64) for sensor_id in sensor_ids]), axis=0)
    conditions = solve_temperature_conditions(
        environment_provider.get_conditions(tuple(float(axis) for axis in centroid_m)), solve_geometry, sensor_ids
    )
    return derive_event_timing(
        cross_node_geometry(sensor_positions, sensor_node_ids),
        speed_of_sound_mps(conditions.temperature_c, conditions.humidity_fraction),
        EventTimingConfig.from_settings(settings, node_local_window_seconds=node_local_window_seconds),
    )


def solve_temperature_conditions(
    provider_conditions: EnvironmentReading,
    solve_geometry: SolveGeometrySnapshot,
    solve_candidate_sensor_ids: Iterable[str],
) -> EnvironmentReading:
    """The temperature rule over a solve's CANDIDATE sensor set, for both the span and the solve.

    The span must be fixed before any window is read, so the coverage-admitted
    subset the solver finally runs on is not known yet. Deciding the override
    once on the candidate set keeps the span and the solve on one speed of
    sound, and matches the sidecar, which decides it over the routed layout's
    eligible sensors at buffering time.
    """
    return apply_node_temperature_override(
        provider_conditions,
        solve_candidate_sensor_ids,
        solve_geometry.sensor_node_ids,
        solve_geometry.node_temperature_override_c,
    )


def broadband_window_holding_last_arrival(
    trigger_center_time_ns: int,
    event_timing: DerivedEventTiming,
    *,
    node_local_window_seconds: float,
    coverage_wait_enabled: bool,
) -> tuple[int, DerivedEventTiming]:
    """(solve centre, event timing) that also hold the sound at the farthest node.

    The derived span assumes the sound starts in mid-window. A Python broadband
    window ends with the loud frame, so the sound may start at its very end, and
    the span closed half a window before the last arrival. The end moves to half
    a window after that arrival; the start stays."""
    if event_timing.cross_node_lag_seconds <= 0.0 or not coverage_wait_enabled:
        return trigger_center_time_ns, event_timing
    start_seconds = -0.5 * event_timing.event_span_seconds
    end_seconds = node_local_window_seconds + event_timing.cross_node_lag_seconds
    return (
        trigger_center_time_ns + round(0.5 * (start_seconds + end_seconds) * _NANOSECONDS_PER_SECOND),
        dataclasses.replace(
            event_timing,
            event_span_seconds=end_seconds - start_seconds,
            # The later end is audio still to be recorded, not delivery delay.
            coverage_total_cap_seconds=event_timing.coverage_total_cap_seconds + node_local_window_seconds,
        ),
    )


def required_coverage_deadline_seconds(base_deadline_seconds: float, event_timing: DerivedEventTiming, node_local_window_seconds: float) -> float:
    """The span reaches past the trigger by (span - window) / 2 of audio that has
    not been recorded yet; even the trigger node needs that long to cover it."""
    future_audio_seconds = max(0.0, (event_timing.event_span_seconds - node_local_window_seconds) / 2.0)
    return base_deadline_seconds + future_audio_seconds


def event_span_sensor_buffer_seconds(settings) -> float:
    """``max_sensor_buffer_seconds``, raised to hold the largest span the safety
    bound allows (the sidecar applies the same rule at startup)."""
    return EventTimingConfig.from_settings(
        settings, node_local_window_seconds=settings.localization_window_seconds
    ).max_buffer_seconds
