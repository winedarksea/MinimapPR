"""Python direct ingest: three point nodes take the height-constrained solve.

FusionNode's 2d tier hands three single-mic nodes to ``localize_2d``, which
fixes the source at the mean node height and calls the result range-refined.
With ``localization_height_constrained_enabled`` the same windows are
measured with the GCC-PHAT engine's own pair front end
(``measure_pair_tdoas``, as ``localize`` measures them) and solved on the
published height band instead (``height_constrained_localization.py``), the
same solve the sidecar runs on its three-channel buffers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from minimappr.core.height_constrained_localization import (
    HEIGHT_CONSTRAINED_FEATURE_KEY,
    HeightConstrainedSolveRequest,
    height_constrained_feature_record,
    solve_height_constrained_localization,
    three_distinct_point_nodes,
)
from minimappr.core.height_constrained_localization_settings import height_constrained_solver_config_from_settings
from minimappr.core.localization import LocalizationEngine, gcc_phat
from minimappr.core.localization_band_policy import solve_pair_front_ends
from minimappr.core.localization_pair_coverage import SensorPairCoverage
from minimappr.core.pair_timing_uncertainty import pair_timing_uncertainty_seconds, solver_reference_time_std_seconds
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.tdoa_measurements import measure_pair_tdoas
from minimappr.models import LocalizationResult


@dataclass(slots=True)
class ThreePointNodeIngestSolve:
    """``localization`` is None for a heard outcome or refused input;
    ``stored_features`` carries the record whenever the solve ran."""

    localization: LocalizationResult | None
    stored_features: dict[str, Any] = field(default_factory=dict)


def height_constrained_ingest_applies(
    settings, localization_sensor_ids: list[str], sensor_node_ids: Mapping[str, str]
) -> bool:
    return bool(settings.localization_height_constrained_enabled) and three_distinct_point_nodes(
        sorted(localization_sensor_ids), sensor_node_ids
    )


def gcc_phat_engine(localizer: Any) -> LocalizationEngine:
    """The GCC-PHAT engine behind a ``LocalizationDispatcher`` (or the engine itself)."""
    if isinstance(localizer, LocalizationEngine):
        return localizer
    engine = getattr(localizer, "algorithms", {}).get("gcc_phat")
    if not isinstance(engine, LocalizationEngine):
        raise TypeError(f"no GCC-PHAT LocalizationEngine behind {type(localizer).__name__}")
    return engine


def solve_three_point_nodes_ingest(
    *,
    localizer: Any,
    settings,
    metrics,
    sensor_positions: Mapping[str, np.ndarray],
    sensor_windows: Mapping[str, np.ndarray],
    sample_rate_hz: int,
    temperature_c: float,
    humidity_fraction: float,
    sensor_node_ids: Mapping[str, str],
    sensor_timing_uncertainty_seconds: Mapping[str, float],
    sensor_position_std_m: Mapping[str, float],
    cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
    sensor_pair_coverage: SensorPairCoverage | None = None,
) -> ThreePointNodeIngestSolve:
    """Counted in ``metrics`` exactly as the sidecar handoff counts it."""
    engine = gcc_phat_engine(localizer)
    sensor_ids = sorted(sensor_windows)
    positions = {sensor_id: np.asarray(sensor_positions[sensor_id], dtype=np.float64) for sensor_id in sensor_ids}
    sound_speed = speed_of_sound_mps(temperature_c=temperature_c, humidity_fraction=humidity_fraction)
    measurements = measure_pair_tdoas(
        sensor_positions=positions,
        sensor_windows=dict(sensor_windows),
        sensor_ids=sensor_ids,
        sample_rate_hz=sample_rate_hz,
        sound_speed_mps=sound_speed,
        max_tau_s=engine.max_tau_s,
        interpolation_factor=engine.interp_factor,
        sensor_timing_uncertainty_seconds=dict(sensor_timing_uncertainty_seconds),
        gcc_phat_function=gcc_phat,
        sensor_node_ids=dict(sensor_node_ids),
        cross_node_tdoa_enabled=engine.cross_node_tdoa_enabled,
        cross_node_clock_search_margin=engine.cross_node_clock_search_margin,
        pair_front_ends=solve_pair_front_ends(
            engine.band_policy, positions, sensor_ids, dict(sensor_node_ids), sound_speed
        ),
        cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        pair_coverage=sensor_pair_coverage,
    )
    index_by_sensor = {sensor_id: index for index, sensor_id in enumerate(sensor_ids)}
    pair_tdoas = [
        {
            "ch_a": index_by_sensor[measurement.sensor_a],
            "ch_b": index_by_sensor[measurement.sensor_b],
            "lag_seconds": measurement.tdoa_seconds,
            "confidence": measurement.correlation_peak,
            "timing_uncertainty_seconds": pair_timing_uncertainty_seconds(
                measurement.sensor_a,
                measurement.sensor_b,
                sensor_node_ids=sensor_node_ids,
                sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            ),
        }
        for measurement in measurements
    ]
    request = HeightConstrainedSolveRequest(
        config=height_constrained_solver_config_from_settings(settings),
        sensor_node_ids=sensor_node_ids,
        sensor_position_std_m={sensor_id: sensor_position_std_m.get(sensor_id) for sensor_id in sensor_ids},
        sensor_clock_offset_std_s={sensor_id: sensor_timing_uncertainty_seconds.get(sensor_id) for sensor_id in sensor_ids},
    )
    try:
        localization, outcome = solve_height_constrained_localization(
            ordered_sensor_ids=sensor_ids,
            sensor_positions=positions,
            pair_tdoas=pair_tdoas,
            request=request,
            sound_speed_mps=sound_speed,
            reference_time_std_s=solver_reference_time_std_seconds(sample_rate_hz, engine.interp_factor),
        )
    except ValueError:
        # Unconnected pairs (a refused cross-node pair), a node with no stated
        # position accuracy, or contradictory clocks: no claim, counted.
        metrics.localization_height_constrained_input_rejected_count += 1
        return ThreePointNodeIngestSolve(localization=None)
    if localization is None:
        metrics.localization_height_constrained_heard_count += 1
    else:
        metrics.localization_height_constrained_solved_count += 1
    record = height_constrained_feature_record(
        outcome, gdop=localization.gdop if localization is not None else None
    )
    return ThreePointNodeIngestSolve(localization=localization, stored_features={HEIGHT_CONSTRAINED_FEATURE_KEY: record})


__all__ = [
    "ThreePointNodeIngestSolve",
    "gcc_phat_engine",
    "height_constrained_ingest_applies",
    "solve_three_point_nodes_ingest",
]
