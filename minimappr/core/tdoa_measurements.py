"""Pair selection and GCC-PHAT measurement for Cartesian localization."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from minimappr.core.cross_node_timing_trust import (
    cross_node_pair_admitted,
    refusal_is_residual_gated,
    trusted_reference_sensor,
)
from minimappr.core.localization_band_policy import SensorPairFrontEnds, tukey_taper
from minimappr.core.localization_pair_coverage import SensorPairCoverage
from minimappr.core.pair_search_window import CrossNodeClockSearchMargin, pair_search_max_tau_seconds
from minimappr.core.pair_timing_uncertainty import (
    MINIMUM_PAIR_MEASUREMENT_QUALITY,
    inverse_variance_pair_weight,
    pair_information_score,
    pair_timing_uncertainty_seconds,
    solver_reference_time_std_seconds,
)
from minimappr.core.sensor_polarity import GccPhatLobeProbe
from minimappr.models import PairPolarityCheck
from minimappr.utils.audio import rms


MAX_SELECTED_PAIR_COUNT = 32


@dataclass(frozen=True, slots=True)
class PairTdoaMeasurement:
    sensor_a: str
    sensor_b: str
    tdoa_seconds: float
    correlation_peak: float
    weight: float


@dataclass(slots=True)
class PairMeasurementStats:
    """Mutable counters filled in by ``measure_pair_tdoas`` so callers can
    surface cross-node activity. Until these were wired, the corresponding
    FusionMetrics counters read 0 forever and a dead cross-node path was
    indistinguishable from a working one."""

    cross_node_pairs_measured: int = 0
    # Cross-node pairs refused because a sensor's clock is FREE_RUNNING and
    # skewed past trust (core/cross_node_timing_trust.py).
    cross_node_pairs_untrusted_clock_excluded: int = 0
    # Cross-node pairs refused because a sensor's buffer timeline residual is
    # over the hard limit (C3, core/node_clock_trust.py).
    cross_node_pairs_residual_gated_excluded: int = 0
    # Positive-lobe intra-array pairs' lobe ratios (core/sensor_polarity.py).
    intra_array_polarity_checks: list[PairPolarityCheck] = field(default_factory=list)
    # Pairs not measured / weight-scaled for zero-filled spans in the window
    # (core/localization_pair_coverage.py).
    pairs_coverage_excluded: int = 0
    pairs_coverage_downweighted: int = 0


def record_refused_cross_node_pair(
    stats: PairMeasurementStats, sensor_a: str, sensor_b: str, excluded_sensor_ids: frozenset[str] | None
) -> None:
    if refusal_is_residual_gated(sensor_a, sensor_b, excluded_sensor_ids):
        stats.cross_node_pairs_residual_gated_excluded += 1
    else:
        stats.cross_node_pairs_untrusted_clock_excluded += 1


def cross_node_refusal_result_update(stats: PairMeasurementStats) -> dict[str, int]:
    """``LocalizationResult`` fields for a solve's refused cross-node pairs."""
    return {
        "cross_node_pairs_untrusted_clock_excluded": stats.cross_node_pairs_untrusted_clock_excluded,
        "cross_node_pairs_residual_gated_excluded": stats.cross_node_pairs_residual_gated_excluded,
    }


def polarity_check_update(stats: PairMeasurementStats) -> dict[str, object]:
    """``model_copy`` update carrying a solve's polarity checks (empty when none)."""
    if not stats.intra_array_polarity_checks:
        return {}
    return {"intra_array_polarity_checks": list(stats.intra_array_polarity_checks)}


# Clip of a pair's quality score; Rust ``MINIMUM/MAXIMUM_NORMALIZED_PAIR_QUALITY``.
# The floor sits far below the GCC-PHAT peak-to-sidelobe ratio's ~0.5 chance
# level, so it never binds for that ratio; it binds for the raw onset-curve
# correlation values (``onset_cluster_refinement.vote_pair_tdoas``) that also
# pass through here, which is why it is not rescaled to the ratio.
MINIMUM_NORMALIZED_PAIR_QUALITY = 0.05
MAXIMUM_NORMALIZED_PAIR_QUALITY = 1.0


def normalized_pair_quality(correlation_peak: float) -> float:
    if not np.isfinite(correlation_peak):
        return 0.0
    return float(np.clip(abs(correlation_peak), MINIMUM_NORMALIZED_PAIR_QUALITY, MAXIMUM_NORMALIZED_PAIR_QUALITY))


def measure_pair_tdoas(
    *,
    sensor_positions: dict[str, np.ndarray],
    sensor_windows: dict[str, np.ndarray],
    sensor_ids: list[str],
    sample_rate_hz: int,
    sound_speed_mps: float,
    max_tau_s: float,
    interpolation_factor: int,
    sensor_timing_uncertainty_seconds: dict[str, float] | None,
    gcc_phat_function: Callable[..., tuple[float, float]],
    sensor_node_ids: dict[str, str] | None = None,
    cross_node_tdoa_enabled: bool = False,
    cross_node_clock_search_margin: CrossNodeClockSearchMargin = CrossNodeClockSearchMargin(),
    stats: PairMeasurementStats | None = None,
    pair_front_ends: SensorPairFrontEnds | None = None,
    cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
    pair_coverage: SensorPairCoverage | None = None,
) -> list[PairTdoaMeasurement]:
    """Measure pairwise TDOAs, optionally enabling true cross-node correlation.

    ``cross_node_tdoa_enabled`` (Phase 5) lifts the tau search cap for
    *cross-node* pairs to their own baseline / c plus the clock margin
    (``cross_node_clock_search_margin``, ``core/pair_search_window.py``), so
    any baseline can be correlated; off, they are held to ``max_tau_s``. The
    margin applies whether or not the lift is on, as in the sidecar (sigma 0
    disables it). Same-node pairs search ``min(max_tau_s, baseline / c + 1 sample)``. ``sensor_timing_uncertainty_seconds`` is
    each sensor's node clock uncertainty (``core/pair_timing_uncertainty.py``):
    every cross-node pair is kept and inverse-variance weighted by it, never
    rejected by clock class. Node position accuracy never enters the weights
    (the sidecar's pairs carry none either, so both ingest paths weight a pair
    set alike); it widens the solve covariance instead
    (``core/node_position_covariance.py``).

    ``pair_front_ends`` gives each pair its band and window taper
    (``core/localization_band_policy.py``); ``None`` correlates every bin of
    the windows as given. A cross-node pair with a sensor in
    ``cross_node_untrusted_sensor_ids`` is not measured
    (``core/cross_node_timing_trust.py``); same-node pairs always are.

    ``pair_coverage`` (``core/localization_pair_coverage.py``) leaves out a
    pair whose window is too zero-filled and scales the rest's weight by their
    joint covered fraction; ``None`` (no gap) weights every pair as before.
    """
    reference_time_std_s = solver_reference_time_std_seconds(sample_rate_hz, interpolation_factor)
    pair_candidates: list[tuple[float, str, str, float, bool, float]] = []
    for sensor_a, sensor_b in itertools.combinations(sensor_ids, 2):
        if not cross_node_pair_admitted(
            sensor_a,
            sensor_b,
            sensor_node_ids=sensor_node_ids,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        ):
            # Rust counts a pair under the first reason that applies (coverage,
            # baseline, timeline residual, untrusted clock). Python solves only
            # covered sensors and has no baseline gate, so the residual gate
            # then the untrusted clock come first here and the counts agree.
            if stats is not None:
                record_refused_cross_node_pair(stats, sensor_a, sensor_b, cross_node_untrusted_sensor_ids)
            continue
        if pair_front_ends is not None and not pair_front_ends.pair_has_valid_band(sensor_a, sensor_b):
            continue
        if pair_coverage is not None and not pair_coverage.admits_pair(sensor_a, sensor_b):
            if stats is not None:
                stats.pairs_coverage_excluded += 1
            continue
        baseline_m = float(np.linalg.norm(sensor_positions[sensor_a] - sensor_positions[sensor_b]))
        same_node = (
            sensor_node_ids is not None
            and sensor_node_ids.get(sensor_a) is not None
            and sensor_node_ids.get(sensor_a) == sensor_node_ids.get(sensor_b)
        )
        timing_uncertainty_s = pair_timing_uncertainty_seconds(
            sensor_a,
            sensor_b,
            sensor_node_ids=sensor_node_ids,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
        )
        pair_candidates.append(
            (
                pair_information_score(
                    baseline_m=max(baseline_m, 0.01),
                    timing_uncertainty_seconds=timing_uncertainty_s,
                    reference_time_std_seconds=reference_time_std_s,
                ),
                sensor_a,
                sensor_b,
                baseline_m,
                same_node,
                timing_uncertainty_s,
            )
        )
    if len(sensor_ids) > 8 and len(pair_candidates) > MAX_SELECTED_PAIR_COUNT:
        pair_candidates.sort(key=lambda item: item[0], reverse=True)
        selected_pairs: list[tuple[float, str, str, float, bool, float]] = []
        selected_pair_ids: set[tuple[str, str]] = set()
        covered_sensor_ids: set[str] = set()
        for candidate in pair_candidates:
            _, sensor_a, sensor_b, _, _, _ = candidate
            if sensor_a in covered_sensor_ids and sensor_b in covered_sensor_ids:
                continue
            selected_pairs.append(candidate)
            selected_pair_ids.add((sensor_a, sensor_b))
            covered_sensor_ids.update((sensor_a, sensor_b))
            if (
                len(covered_sensor_ids) == len(sensor_ids)
                or len(selected_pairs) == MAX_SELECTED_PAIR_COUNT
            ):
                break
        for candidate in pair_candidates:
            pair_id = (candidate[1], candidate[2])
            if pair_id in selected_pair_ids:
                continue
            selected_pairs.append(candidate)
            if len(selected_pairs) == MAX_SELECTED_PAIR_COUNT:
                break
        pair_candidates = selected_pairs

    measurements: list[PairTdoaMeasurement] = []
    for _, sensor_a, sensor_b, baseline_m, same_node, timing_uncertainty_s in pair_candidates:
        # Cross-node pairs may correlate over a much wider lag than the tight
        # same-node cap when cross-node TDOA is on (Phase 5): their own
        # baseline / c plus the clocks' margin, as the sidecar does
        # (`pair_search_window.rs`), so a km-spread pair is not held to the
        # same-node ceiling and a clock offset does not clip its peak.
        pair_window_max_tau_s = pair_search_max_tau_seconds(
            baseline_m=baseline_m,
            sound_speed_mps=sound_speed_mps,
            sample_rate_hz=sample_rate_hz,
            pair_clock_uncertainty_seconds=timing_uncertainty_s,
            clock_margin=None if same_node else cross_node_clock_search_margin,
        )
        if not same_node and cross_node_tdoa_enabled:
            effective_max_tau_s = pair_window_max_tau_s
        else:
            effective_max_tau_s = min(max_tau_s, pair_window_max_tau_s)
        signal = sensor_windows[sensor_a]
        reference_signal = sensor_windows[sensor_b]
        front_end_kwargs: dict[str, object] = {}
        if pair_front_ends is not None:
            front_end = pair_front_ends.pair_front_end(sensor_a, sensor_b)
            signal = tukey_taper(signal, front_end.taper_fraction)
            reference_signal = tukey_taper(reference_signal, front_end.taper_fraction)
            front_end_kwargs["band_hz"] = front_end.band_hz
            front_end_kwargs["phat_beta"] = front_end.phat_beta
            front_end_kwargs["phase_slope_max_tau_s"] = front_end.phase_slope_max_tau_s
            if front_end.positive_peak_only:
                front_end_kwargs["positive_peak_only"] = True
                front_end_kwargs["lobe_probe"] = lobe_probe = GccPhatLobeProbe()
        tdoa_seconds, correlation_peak = gcc_phat_function(
            signal=signal,
            reference_signal=reference_signal,
            sample_rate_hz=sample_rate_hz,
            max_tau_s=effective_max_tau_s,
            interp=max(1, interpolation_factor),
            **front_end_kwargs,
        )
        if not np.isfinite(tdoa_seconds) or not np.isfinite(correlation_peak):
            continue
        if stats is not None and sensor_node_ids is not None and not same_node:
            stats.cross_node_pairs_measured += 1
        if stats is not None and "lobe_probe" in front_end_kwargs:
            stats.intra_array_polarity_checks.append(
                PairPolarityCheck(
                    sensor_a=sensor_a,
                    sensor_b=sensor_b,
                    negative_to_positive_peak_ratio=lobe_probe.negative_to_positive_peak_ratio,
                )
            )
        weight = inverse_variance_pair_weight(
            measurement_quality=max(
                MINIMUM_PAIR_MEASUREMENT_QUALITY,
                normalized_pair_quality(correlation_peak),
            ),
            timing_uncertainty_seconds=timing_uncertainty_s,
            reference_time_std_seconds=reference_time_std_s,
        )
        if pair_coverage is not None:
            covered_weight = pair_coverage.scaled_pair_weight(sensor_a, sensor_b, weight)
            if stats is not None and covered_weight != weight:
                stats.pairs_coverage_downweighted += 1
            weight = covered_weight
        measurements.append(
            PairTdoaMeasurement(
                sensor_a=sensor_a,
                sensor_b=sensor_b,
                tdoa_seconds=float(tdoa_seconds),
                correlation_peak=float(correlation_peak),
                weight=weight,
            )
        )
    return measurements


def reference_tdoas(
    *,
    measurements: list[PairTdoaMeasurement],
    sensor_windows: dict[str, np.ndarray],
    sensor_ids: list[str],
    cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
) -> tuple[str, dict[str, float]]:
    """Reference = loudest sensor of the largest trusted group the measured pairs join."""
    reference_sensor = trusted_reference_sensor(
        sensor_ids,
        {sensor_id: rms(sensor_windows[sensor_id]) for sensor_id in sensor_ids},
        ((measurement.sensor_a, measurement.sensor_b) for measurement in measurements),
        cross_node_untrusted_sensor_ids,
    )
    return reference_sensor, solve_reference_tdoas(
        measurements=measurements,
        sensor_ids=sensor_ids,
        reference_sensor=reference_sensor,
    )


def solve_reference_tdoas(
    *,
    measurements: list[PairTdoaMeasurement],
    sensor_ids: list[str],
    reference_sensor: str,
) -> dict[str, float]:
    """Least-squares reference-relative delays from pairwise TDOAs.

    Windowless counterpart of :func:`reference_tdoas`: the caller chooses the
    reference sensor (e.g. for the Rust middle path, where per-sensor audio
    windows are not available — only the pairwise TDOAs the sidecar measured).

    Only sensors the pair graph connects to the reference get a delay: an
    unconnected group (e.g. a node whose cross-node pairs were excluded for an
    untrusted clock) has no common timebase with the reference, and least
    squares would invent one (the minimum-norm offset).
    """
    connected_sensor_ids = _sensors_connected_to(reference_sensor, measurements)
    measurements = [
        measurement
        for measurement in measurements
        if measurement.sensor_a in connected_sensor_ids and measurement.sensor_b in connected_sensor_ids
    ]
    measured_sensor_ids = [
        sensor_id for sensor_id in sensor_ids if sensor_id != reference_sensor and sensor_id in connected_sensor_ids
    ]
    sensor_column = {
        sensor_id: column_index
        for column_index, sensor_id in enumerate(measured_sensor_ids)
    }
    rows: list[np.ndarray] = []
    targets: list[float] = []
    for measurement in measurements:
        row = np.zeros(len(measured_sensor_ids), dtype=np.float64)
        if measurement.sensor_a != reference_sensor:
            row[sensor_column[measurement.sensor_a]] = 1.0
        if measurement.sensor_b != reference_sensor:
            row[sensor_column[measurement.sensor_b]] = -1.0
        weight = np.sqrt(measurement.weight)
        rows.append(row * weight)
        targets.append(measurement.tdoa_seconds * weight)
    if not rows:
        return {}
    try:
        relative_delays, *_ = np.linalg.lstsq(
            np.vstack(rows),
            np.asarray(targets, dtype=np.float64),
            rcond=None,
        )
    except np.linalg.LinAlgError:
        return {}
    return {
        sensor_id: float(relative_delays[column_index])
        for sensor_id, column_index in sensor_column.items()
    }


def _sensors_connected_to(reference_sensor: str, measurements: list[PairTdoaMeasurement]) -> set[str]:
    neighbours: dict[str, set[str]] = {}
    for measurement in measurements:
        neighbours.setdefault(measurement.sensor_a, set()).add(measurement.sensor_b)
        neighbours.setdefault(measurement.sensor_b, set()).add(measurement.sensor_a)
    connected = {reference_sensor}
    frontier = [reference_sensor]
    while frontier:
        for neighbour in neighbours.get(frontier.pop(), ()):
            if neighbour not in connected:
                connected.add(neighbour)
                frontier.append(neighbour)
    return connected
