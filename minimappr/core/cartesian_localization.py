"""The one 3D solve body behind every Python localizer.

``LocalizationEngine`` (GCC-PHAT) and the subspace localizers used to carry a
copy each, and the copies drifted: node position errors and the network
curvature guard reached only one of them. A localizer states its settings and,
if it has one, a bearing prior; everything else happens here.

``gcc_phat`` arrives as an argument because this module sits below
``core/localization.py``; the solver is called through its module. Tests and
measuring scripts replace both there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minimappr.core import cartesian_tdoa
from minimappr.core.array_half_space_fold import array_is_planar, half_space_fold
from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty
from minimappr.core.far_field_model_selection import CompactArrayGuardSettings
from minimappr.core.localization_band_policy import LocalizationBandPolicy, solve_pair_front_ends
from minimappr.core.localization_pair_coverage import (
    SensorPairCoverage,
    coverage_removed_every_pair,
    pair_coverage_result_update,
)
from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.pair_search_window import CrossNodeClockSearchMargin
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.spatial_constraints import build_node_spatial_constraints
from minimappr.core.subspace_bearing import BearingPrior
from minimappr.core.tdoa_measurements import (
    PairMeasurementStats,
    cross_node_refusal_result_update,
    measure_pair_tdoas,
    polarity_check_update,
    reference_tdoas,
)
from minimappr.models import LocalizationResult

MINIMUM_3D_SENSOR_COUNT = 4

# (sensor positions, sensor windows, sensor ids, sample rate, sound speed) -> prior
BearingPriorEstimator = Callable[
    [dict[str, np.ndarray], dict[str, np.ndarray], list[str], int, float],
    BearingPrior,
]


class LocalizationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class CartesianSolveSettings:
    """What a localizer decides about its solve.

    No defaults on purpose: a localizer that does not pass a new setting on
    fails at once instead of solving differently from the others.
    """

    max_tau_s: float
    interpolation_factor: int
    node_bearing_strength: float
    amplitude_ratio_strength: float
    far_field_default_range_m: float
    far_field_max_range_m: float | None
    cross_node_tdoa_enabled: bool
    cross_node_clock_search_margin: CrossNodeClockSearchMargin
    band_policy: LocalizationBandPolicy | None
    compact_array_guard: CompactArrayGuardSettings
    bearing_observed_obs_floor: float
    cone_radial_std_floor_m: float
    tdoa_outlier_scale_seconds: float
    sound_speed_uncertainty_fraction: float
    network_curvature_guard_enabled: bool


def validate_localization_inputs(
    *,
    sensor_positions: dict[str, np.ndarray],
    sensor_windows: dict[str, np.ndarray],
) -> None:
    for sensor_id, position in sensor_positions.items():
        pos = np.asarray(position, dtype=np.float64)
        if pos.shape != (3,):
            raise LocalizationError(f"Sensor position for {sensor_id} must be a 3-vector")
        if not np.all(np.isfinite(pos)):
            raise LocalizationError(f"Sensor position for {sensor_id} contains non-finite values")

    for sensor_id, window in sensor_windows.items():
        samples = np.asarray(window, dtype=np.float64)
        if samples.ndim != 1 or samples.size == 0:
            raise LocalizationError(f"Sensor window for {sensor_id} must be a non-empty 1-D array")
        if not np.all(np.isfinite(samples)):
            raise LocalizationError(f"Sensor window for {sensor_id} contains NaN/Inf values")


def node_position_uncertainty_of_sensors(
    sensor_ids: list[str],
    sensor_node_ids: dict[str, str] | None,
    sensor_position_std_m: dict[str, float] | None,
) -> NodePositionUncertainty | None:
    """Per-sensor stated accuracies grouped by node for the solve covariance.

    Without node membership each sensor is its own node, which is exact for
    point nodes and the only grouping that cannot invent a correlation.
    """
    if not sensor_position_std_m:
        return None
    node_ids = sensor_node_ids if sensor_node_ids is not None else {sensor_id: sensor_id for sensor_id in sensor_ids}
    return NodePositionUncertainty.from_sensor_position_std(
        sensor_node_ids={sensor_id: node_ids[sensor_id] for sensor_id in sensor_ids if sensor_id in node_ids},
        sensor_position_std_m={sensor_id: sensor_position_std_m.get(sensor_id) for sensor_id in sensor_ids},
    )


def _uses_multiple_sensor_nodes(sensor_ids: list[str], sensor_node_ids: dict[str, str] | None) -> bool:
    return sensor_node_ids is not None and len({sensor_node_ids.get(sensor_id) for sensor_id in sensor_ids}) > 1


def _prior_windows(
    sensor_pair_coverage: SensorPairCoverage | None,
    sensor_windows: dict[str, np.ndarray],
    sensor_ids: list[str],
) -> dict[str, np.ndarray]:
    """Bearing-prior input with every gap zeroed on all channels (one common time support).

    Not dropped below the pair floor: with the support common, a gap only
    costs signal energy, as a gap on both channels of a pair (measured
    harmless), and the prior is what keeps a solve whose gapped sensor lost
    its pairs from a coplanar ambiguity.
    """
    if sensor_pair_coverage is None:
        return sensor_windows
    return sensor_pair_coverage.jointly_masked_windows(sensor_windows, sensor_ids)[0]


def localize_cartesian(
    *,
    settings: CartesianSolveSettings,
    gcc_phat_function: Callable[..., tuple[float, float]],
    sensor_positions: dict[str, np.ndarray],
    sensor_windows: dict[str, np.ndarray],
    sample_rate_hz: int,
    temperature_c: float,
    humidity_fraction: float,
    sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
    sensor_node_ids: dict[str, str] | None = None,
    sensor_gain_offsets_db: dict[str, float] | None = None,
    node_position_std_m: dict[str, float] | None = None,
    half_space: str | None = None,
    cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
    sensor_pair_coverage: SensorPairCoverage | None = None,
    sound_speed_uncertainty_fraction: float | None = None,
    bearing_prior_estimator: BearingPriorEstimator | None = None,
) -> LocalizationResult:
    """Measure the pairs, solve, fold and report.

    ``bearing_prior_estimator`` replaces the plain TDOA bearing: per node in a
    network, as a prior on the whole solve for a single array.
    ``sound_speed_uncertainty_fraction`` overrides the setting for this solve.
    """
    sensor_ids = sorted(sensor_id for sensor_id in sensor_positions if sensor_id in sensor_windows)
    if len(sensor_ids) < MINIMUM_3D_SENSOR_COUNT:
        raise LocalizationError(f"Need at least {MINIMUM_3D_SENSOR_COUNT} active sensors for 3D TDOA localization")
    validate_localization_inputs(sensor_positions=sensor_positions, sensor_windows=sensor_windows)
    sound_speed_mps = speed_of_sound_mps(temperature_c=temperature_c, humidity_fraction=humidity_fraction)
    pair_front_ends = solve_pair_front_ends(
        settings.band_policy, sensor_positions, sensor_ids, sensor_node_ids, sound_speed_mps
    )

    def estimate_bearing_prior(
        positions: dict[str, np.ndarray], windows: dict[str, np.ndarray], estimator_sensor_ids: list[str]
    ) -> BearingPrior:
        return bearing_prior_estimator(
            positions,
            _prior_windows(sensor_pair_coverage, windows, estimator_sensor_ids),
            estimator_sensor_ids,
            sample_rate_hz,
            sound_speed_mps,
        )

    def estimate_node_bearing(
        positions: dict[str, np.ndarray], windows: dict[str, np.ndarray], node_sensor_ids: list[str]
    ) -> tuple[np.ndarray, float]:
        prior = estimate_bearing_prior(positions, windows, node_sensor_ids)
        return prior.direction, prior.quality

    whole_solve_prior: BearingPrior | None = None
    node_bearing_estimator = None
    if bearing_prior_estimator is not None:
        if _uses_multiple_sensor_nodes(sensor_ids, sensor_node_ids):
            node_bearing_estimator = estimate_node_bearing
        else:
            try:
                whole_solve_prior = estimate_bearing_prior(sensor_positions, sensor_windows, sensor_ids)
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise LocalizationError(str(exc)) from exc

    pair_stats = PairMeasurementStats()
    measurements = measure_pair_tdoas(
        sensor_positions=sensor_positions,
        sensor_windows=sensor_windows,
        sensor_ids=sensor_ids,
        sample_rate_hz=sample_rate_hz,
        sound_speed_mps=sound_speed_mps,
        max_tau_s=settings.max_tau_s,
        interpolation_factor=settings.interpolation_factor,
        sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
        gcc_phat_function=gcc_phat_function,
        sensor_node_ids=sensor_node_ids,
        cross_node_tdoa_enabled=settings.cross_node_tdoa_enabled,
        cross_node_clock_search_margin=settings.cross_node_clock_search_margin,
        stats=pair_stats,
        pair_front_ends=pair_front_ends,
        cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        pair_coverage=sensor_pair_coverage,
    )
    bearing_constraints, amplitude_constraints = build_node_spatial_constraints(
        sensor_positions=sensor_positions,
        sensor_windows=sensor_windows,
        sensor_node_ids=sensor_node_ids,
        sample_rate_hz=sample_rate_hz,
        sound_speed_mps=sound_speed_mps,
        max_tau_s=settings.max_tau_s,
        interpolation_factor=settings.interpolation_factor,
        gcc_phat_function=gcc_phat_function,
        bearing_strength=settings.node_bearing_strength,
        amplitude_ratio_strength=settings.amplitude_ratio_strength,
        pair_measurements=measurements,
        sensor_gain_offsets_db=sensor_gain_offsets_db,
        node_bearing_estimator=node_bearing_estimator,
        pair_front_ends=pair_front_ends,
        pair_coverage=sensor_pair_coverage,
    )
    if coverage_removed_every_pair(pair_stats, measurements):
        raise LocalizationError("Every TDOA pair was excluded for zero-filled window coverage")
    if len(measurements) < 3 and len(bearing_constraints) < 2 and len(amplitude_constraints) < 3:
        raise LocalizationError("Insufficient TDOA, bearing, or amplitude constraints")
    reference_sensor, reference_tdoa_s = reference_tdoas(
        measurements=measurements,
        sensor_windows=sensor_windows,
        sensor_ids=sensor_ids,
        cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
    )
    solve_positions = {sensor_id: sensor_positions[sensor_id] for sensor_id in sensor_ids}
    # A volumetric array tells up from down itself: a stated side would only overrule it.
    layout_m = list(solve_positions.values())
    fold = half_space_fold(layout_m, half_space) if array_is_planar(layout_m) else None
    try:
        solve = cartesian_tdoa.solve_cartesian_tdoa(
            sensor_positions=solve_positions,
            measurements=measurements,
            sound_speed_mps=sound_speed_mps,
            sample_rate_hz=sample_rate_hz,
            interpolation_factor=settings.interpolation_factor,
            reference_sensor=reference_sensor,
            reference_tdoa_s=reference_tdoa_s,
            bearing_prior=whole_solve_prior,
            bearing_constraints=bearing_constraints,
            amplitude_constraints=amplitude_constraints,
            far_field_initial_range_m=settings.far_field_default_range_m,
            far_field_max_range_m=settings.far_field_max_range_m,
            radial_refinement_enabled=True,
            bearing_observed_obs_floor=settings.bearing_observed_obs_floor,
            curvature_evidence_timing_floor_seconds=(
                settings.compact_array_guard.curvature_evidence_timing_floor_seconds
            ),
            minimum_near_field_range_apertures=settings.compact_array_guard.minimum_near_field_range_apertures,
            node_position_uncertainty=node_position_uncertainty_of_sensors(
                sensor_ids, sensor_node_ids, node_position_std_m
            ),
            clock_offset_uncertainty=SensorClockOffsetUncertainty.for_solve_sensors(
                sensor_ids, sensor_node_ids, sensor_timing_uncertainty_seconds
            ),
            # The twin the fold below rules out must not widen the covariance as well.
            plane_mirror_ruled_out=None if fold is None else fold.rules_out_one_image,
            sensor_node_ids=sensor_node_ids,
            cone_radial_std_floor_m=settings.cone_radial_std_floor_m,
            network_curvature_guard_enabled=settings.network_curvature_guard_enabled,
            tdoa_outlier_scale_seconds=settings.tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=(
                settings.sound_speed_uncertainty_fraction
                if sound_speed_uncertainty_fraction is None
                else sound_speed_uncertainty_fraction
            ),
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise LocalizationError(str(exc)) from exc
    half_space_applied = fold is not None and fold.rules_out_one_image(solve.position_m)
    if fold is not None:
        solve = fold.fold_solve(solve)
    result = cartesian_tdoa.localization_result_from_cartesian_solve(
        solve=solve,
        reference_sensor=reference_sensor,
        reference_tdoa_s=reference_tdoa_s,
    )
    updates: dict[str, object] = {
        "half_space_applied": half_space_applied,
        **polarity_check_update(pair_stats),
        **pair_coverage_result_update(sensor_pair_coverage, pair_stats),
    }
    # Without node names no pair can be shown to be cross-node: the counters stay None ("not measured").
    if sensor_node_ids is not None:
        updates["cross_node_pairs_measured"] = pair_stats.cross_node_pairs_measured
        updates.update(cross_node_refusal_result_update(pair_stats))
    return result.model_copy(update=updates)
