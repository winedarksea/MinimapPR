"""Phase 2 localizers using distinct bearing methods and shared Cartesian range."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from minimappr.core.array_half_space_fold import array_is_planar, half_space_fold
from minimappr.core.cartesian_tdoa import (
    BEARING_OBSERVED_OBS_FACTOR_FLOOR,
    localization_result_from_cartesian_solve,
    solve_cartesian_tdoa,
)
from minimappr.core.localization import LocalizationError, gcc_phat
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.far_field_bearing_cone import CONE_RADIAL_STD_FLOOR_M
from minimappr.core.far_field_model_selection import CompactArrayGuardSettings
from minimappr.core.localization_band_policy import LocalizationBandPolicy, solve_pair_front_ends
from minimappr.core.localization_pair_coverage import (
    SensorPairCoverage,
    coverage_removed_every_pair,
    pair_coverage_result_update,
)
from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty
from minimappr.core.pair_search_window import CrossNodeClockSearchMargin
from minimappr.core.spatial_constraints import build_node_spatial_constraints
from minimappr.core.subspace_bearing import (
    BearingPrior,
    esprit_bearing_prior,
    music_bearing_prior,
)
from minimappr.core.tdoa_measurements import (
    PairMeasurementStats,
    cross_node_refusal_result_update,
    measure_pair_tdoas,
    polarity_check_update,
    reference_tdoas,
)
from minimappr.core.tdoa_outlier_refit import DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION, DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
from minimappr.models import LocalizationResult

BearingPriorEstimator = Callable[
    [dict[str, np.ndarray], dict[str, np.ndarray], list[str], int, float],
    BearingPrior,
]
NodeBearingEstimator = Callable[
    [dict[str, np.ndarray], dict[str, np.ndarray], list[str]],
    tuple[np.ndarray, float],
]


def _uses_multiple_sensor_nodes(
    sensor_ids: list[str],
    sensor_node_ids: dict[str, str] | None,
) -> bool:
    return sensor_node_ids is not None and len(
        {sensor_node_ids.get(sensor_id) for sensor_id in sensor_ids}
    ) > 1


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


def _localize_cartesian(
    *,
    sensor_positions: dict[str, np.ndarray],
    sensor_windows: dict[str, np.ndarray],
    sample_rate_hz: int,
    temperature_c: float,
    humidity_fraction: float,
    max_tau_s: float,
    interpolation_factor: int,
    sensor_timing_uncertainty_seconds: dict[str, float] | None,
    bearing_prior: BearingPrior | None = None,
    bearing_prior_estimator: BearingPriorEstimator | None = None,
    sensor_node_ids: dict[str, str] | None = None,
    sensor_gain_offsets_db: dict[str, float] | None = None,
    node_bearing_estimator: NodeBearingEstimator | None = None,
    node_bearing_strength: float = 1.0,
    amplitude_ratio_strength: float = 0.0,
    far_field_initial_range_m: float = 50.0,
    far_field_max_range_m: float | None = None,
    band_policy: LocalizationBandPolicy | None = None,
    cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
    compact_array_guard: CompactArrayGuardSettings = CompactArrayGuardSettings(),
    sensor_pair_coverage: SensorPairCoverage | None = None,
    bearing_observed_obs_floor: float = BEARING_OBSERVED_OBS_FACTOR_FLOOR,
    cone_radial_std_floor_m: float = CONE_RADIAL_STD_FLOOR_M,
    tdoa_outlier_scale_seconds: float = DEFAULT_TDOA_OUTLIER_SCALE_SECONDS,
    sound_speed_uncertainty_fraction: float = DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION,
    cross_node_tdoa_enabled: bool = False,
    cross_node_clock_search_margin: CrossNodeClockSearchMargin = CrossNodeClockSearchMargin(),
    half_space: str | None = None,
) -> LocalizationResult:
    sensor_ids = sorted(sensor_id for sensor_id in sensor_positions if sensor_id in sensor_windows)
    if len(sensor_ids) < 4:
        raise LocalizationError("Need at least 4 active sensors for Cartesian TDOA localization")
    sound_speed_mps = speed_of_sound_mps(
        temperature_c=temperature_c,
        humidity_fraction=humidity_fraction,
    )
    has_multiple_nodes = _uses_multiple_sensor_nodes(sensor_ids, sensor_node_ids)
    pair_front_ends = solve_pair_front_ends(band_policy, sensor_positions, sensor_ids, sensor_node_ids, sound_speed_mps)
    active_node_bearing_estimator = node_bearing_estimator
    if bearing_prior_estimator is not None:
        def estimate_bearing(
            node_positions: dict[str, np.ndarray],
            node_windows: dict[str, np.ndarray],
            node_sensor_ids: list[str],
        ) -> tuple[np.ndarray, float]:
            prior = bearing_prior_estimator(
                node_positions,
                _prior_windows(sensor_pair_coverage, node_windows, node_sensor_ids),
                node_sensor_ids,
                sample_rate_hz,
                sound_speed_mps,
            )
            return prior.direction, prior.quality

        if has_multiple_nodes:
            active_node_bearing_estimator = estimate_bearing
        elif bearing_prior is None:
            try:
                bearing_prior = bearing_prior_estimator(
                    sensor_positions,
                    _prior_windows(sensor_pair_coverage, sensor_windows, sensor_ids),
                    sensor_ids,
                    sample_rate_hz,
                    sound_speed_mps,
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise LocalizationError(str(exc)) from exc
    pair_stats = PairMeasurementStats()
    measurements = measure_pair_tdoas(
        sensor_positions=sensor_positions,
        sensor_windows=sensor_windows,
        sensor_ids=sensor_ids,
        sample_rate_hz=sample_rate_hz,
        sound_speed_mps=sound_speed_mps,
        max_tau_s=max_tau_s,
        interpolation_factor=interpolation_factor,
        sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
        gcc_phat_function=gcc_phat,
        sensor_node_ids=sensor_node_ids,
        cross_node_tdoa_enabled=cross_node_tdoa_enabled,
        cross_node_clock_search_margin=cross_node_clock_search_margin,
        pair_front_ends=pair_front_ends,
        cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        stats=pair_stats,
        pair_coverage=sensor_pair_coverage,
    )
    bearing_constraints, amplitude_constraints = build_node_spatial_constraints(
        sensor_positions=sensor_positions,
        sensor_windows=sensor_windows,
        sensor_node_ids=sensor_node_ids,
        sample_rate_hz=sample_rate_hz,
        sound_speed_mps=sound_speed_mps,
        max_tau_s=max_tau_s,
        interpolation_factor=interpolation_factor,
        gcc_phat_function=gcc_phat,
        bearing_strength=node_bearing_strength,
        amplitude_ratio_strength=amplitude_ratio_strength,
        pair_measurements=measurements,
        sensor_gain_offsets_db=sensor_gain_offsets_db,
        node_bearing_estimator=active_node_bearing_estimator,
        pair_front_ends=pair_front_ends,
        pair_coverage=sensor_pair_coverage,
    )
    if coverage_removed_every_pair(pair_stats, measurements):
        raise LocalizationError("Every TDOA pair was excluded for zero-filled window coverage")
    if (
        len(measurements) < 3
        and len(bearing_constraints) < 2
        and len(amplitude_constraints) < 3
    ):
        raise LocalizationError("Insufficient TDOA, bearing, or amplitude constraints")
    reference_sensor, reference_tdoa_s = reference_tdoas(
        measurements=measurements,
        sensor_windows=sensor_windows,
        sensor_ids=sensor_ids,
        cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
    )
    solve_positions_m = [sensor_positions[sensor_id] for sensor_id in sensor_ids]
    # A volumetric array tells up from down itself.
    fold = half_space_fold(solve_positions_m, half_space) if array_is_planar(solve_positions_m) else None
    try:
        solve = solve_cartesian_tdoa(
            sensor_positions={sensor_id: sensor_positions[sensor_id] for sensor_id in sensor_ids},
            measurements=measurements,
            sound_speed_mps=sound_speed_mps,
            sample_rate_hz=sample_rate_hz,
            interpolation_factor=interpolation_factor,
            reference_sensor=reference_sensor,
            reference_tdoa_s=reference_tdoa_s,
            bearing_prior=bearing_prior,
            bearing_constraints=bearing_constraints,
            amplitude_constraints=amplitude_constraints,
            far_field_initial_range_m=far_field_initial_range_m,
            radial_refinement_enabled=True,
            curvature_evidence_timing_floor_seconds=compact_array_guard.curvature_evidence_timing_floor_seconds,
            minimum_near_field_range_apertures=compact_array_guard.minimum_near_field_range_apertures,
            far_field_max_range_m=far_field_max_range_m,
            bearing_observed_obs_floor=bearing_observed_obs_floor,
            sensor_node_ids=sensor_node_ids,
            cone_radial_std_floor_m=cone_radial_std_floor_m,
            tdoa_outlier_scale_seconds=tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
            clock_offset_uncertainty=SensorClockOffsetUncertainty.for_solve_sensors(
                sensor_ids, sensor_node_ids, sensor_timing_uncertainty_seconds
            ),
            # A twin the fold below rules out must not widen the covariance as well.
            plane_mirror_ruled_out=None if fold is None else fold.rules_out_one_image,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise LocalizationError(str(exc)) from exc
    half_space_applied = fold is not None and fold.rules_out_one_image(solve.position_m)
    if fold is not None:
        solve = fold.fold_solve(solve)
    result = localization_result_from_cartesian_solve(
        solve=solve,
        reference_sensor=reference_sensor,
        reference_tdoa_s=reference_tdoa_s,
    ).model_copy(update={"half_space_applied": half_space_applied, **polarity_check_update(pair_stats)})
    # Node-blind solve: no pair can be shown cross-node, so the counter stays
    # None ("not measured"); naming untrusted sensors without node ids raises
    # (cross_node_pair_admitted fails closed).
    coverage_update = pair_coverage_result_update(sensor_pair_coverage, pair_stats)
    if sensor_node_ids is None:
        return result.model_copy(update=coverage_update) if coverage_update else result
    return result.model_copy(
        update={
            **cross_node_refusal_result_update(pair_stats),
            **coverage_update,
        }
    )


@dataclass(slots=True)
class SRPPhatLocalizer:
    # Legacy grid fields are ignored. The default range seeds the radial search,
    # which stops at ``far_field_max_range_m`` (None = unbounded): a cost still
    # falling there is reported as an asymptotic bearing, not a 10^6 m fix.
    max_tau_s: float = 0.02
    grid_resolution_m: float = 0.5
    search_padding_m: float = 2.0
    interp: int = 4
    max_grid_points: int = 60_000
    far_field_default_range_m: float = 50.0
    far_field_max_range_m: float | None = None
    far_field_azimuth_step_deg: float = 6.0
    far_field_elevation_step_deg: float = 8.0
    node_bearing_strength: float = 1.0
    amplitude_ratio_strength: float = 0.15
    # Per-pair GCC-PHAT band and taper; None correlates every bin.
    band_policy: LocalizationBandPolicy | None = None
    # Settings' compact-array collapse guard (far_field_model_selection.py).
    compact_array_guard: CompactArrayGuardSettings = CompactArrayGuardSettings()
    # Settings' `localization_obs_factor_bearing_floor`, as the GCC engine gets it.
    bearing_observed_obs_floor: float = BEARING_OBSERVED_OBS_FACTOR_FLOOR
    # Bearing-cone radial std floor (Settings localization_cone_radial_std_floor_m).
    cone_radial_std_floor_m: float = CONE_RADIAL_STD_FLOOR_M
    # Settings localization_tdoa_outlier_scale_seconds (tdoa_outlier_refit.py; 0 = off).
    tdoa_outlier_scale_seconds: float = DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
    sound_speed_uncertainty_fraction: float = DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION
    # Cross-node pairs search to baseline / c plus the clock margin
    # (core/pair_search_window.py), as the GCC engine and the sidecar do.
    # False holds them to `max_tau_s` (20 ms = 6.9 m of path), which aliased
    # every pair of an 80 m triangle onto a wrong lag: ladder howls solved
    # 18-171 deg off.
    cross_node_tdoa_enabled: bool = False
    cross_node_clock_search_margin: CrossNodeClockSearchMargin = field(default_factory=CrossNodeClockSearchMargin)

    def localize(
        self,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        half_space: str | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        return _localize_cartesian(
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            max_tau_s=self.max_tau_s,
            interpolation_factor=self.interp,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            sensor_node_ids=sensor_node_ids,
            sensor_gain_offsets_db=sensor_gain_offsets_db,
            node_bearing_strength=self.node_bearing_strength,
            amplitude_ratio_strength=self.amplitude_ratio_strength,
            far_field_initial_range_m=self.far_field_default_range_m,
            far_field_max_range_m=self.far_field_max_range_m,
            band_policy=self.band_policy,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            compact_array_guard=self.compact_array_guard,
            bearing_observed_obs_floor=self.bearing_observed_obs_floor,
            cone_radial_std_floor_m=self.cone_radial_std_floor_m,
            tdoa_outlier_scale_seconds=self.tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=self.sound_speed_uncertainty_fraction if sound_speed_uncertainty_fraction is None else sound_speed_uncertainty_fraction,
            cross_node_tdoa_enabled=self.cross_node_tdoa_enabled,
            cross_node_clock_search_margin=self.cross_node_clock_search_margin,
            sensor_pair_coverage=sensor_pair_coverage,
            half_space=half_space,
        )


@dataclass(slots=True)
class MusicLocalizer:
    max_tau_s: float = 0.02
    azimuth_step_deg: float = 6.0
    elevation_step_deg: float = 8.0
    freq_min_hz: float = 300.0
    freq_max_hz: float = 3500.0
    source_count: int | None = None
    interp: int = 4
    far_field_default_range_m: float = 50.0
    far_field_max_range_m: float | None = None
    node_bearing_strength: float = 1.0
    amplitude_ratio_strength: float = 0.15
    # Per-pair GCC-PHAT band and taper; None correlates every bin.
    band_policy: LocalizationBandPolicy | None = None
    # Settings' compact-array collapse guard (far_field_model_selection.py).
    compact_array_guard: CompactArrayGuardSettings = CompactArrayGuardSettings()
    # Settings' `localization_obs_factor_bearing_floor`, as the GCC engine gets it.
    bearing_observed_obs_floor: float = BEARING_OBSERVED_OBS_FACTOR_FLOOR
    # Bearing-cone radial std floor (Settings localization_cone_radial_std_floor_m).
    cone_radial_std_floor_m: float = CONE_RADIAL_STD_FLOOR_M
    # Settings localization_tdoa_outlier_scale_seconds (tdoa_outlier_refit.py; 0 = off).
    tdoa_outlier_scale_seconds: float = DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
    sound_speed_uncertainty_fraction: float = DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION
    # Cross-node pairs search to baseline / c plus the clock margin
    # (core/pair_search_window.py), as the GCC engine and the sidecar do.
    # False holds them to `max_tau_s` (20 ms = 6.9 m of path), which aliased
    # every pair of an 80 m triangle onto a wrong lag: ladder howls solved
    # 18-171 deg off.
    cross_node_tdoa_enabled: bool = False
    cross_node_clock_search_margin: CrossNodeClockSearchMargin = field(default_factory=CrossNodeClockSearchMargin)

    def localize(
        self,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        half_space: str | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        def estimate_bearing_prior(
            estimator_sensor_positions: dict[str, np.ndarray],
            estimator_sensor_windows: dict[str, np.ndarray],
            estimator_sensor_ids: list[str],
            estimator_sample_rate_hz: int,
            estimator_sound_speed_mps: float,
        ) -> BearingPrior:
            return music_bearing_prior(
                sensor_positions=estimator_sensor_positions,
                sensor_windows=estimator_sensor_windows,
                sensor_ids=estimator_sensor_ids,
                sample_rate_hz=estimator_sample_rate_hz,
                sound_speed_mps=estimator_sound_speed_mps,
                azimuth_step_deg=self.azimuth_step_deg,
                elevation_step_deg=self.elevation_step_deg,
                minimum_frequency_hz=self.freq_min_hz,
                maximum_frequency_hz=self.freq_max_hz,
                source_count=self.source_count,
            )

        return _localize_cartesian(
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            max_tau_s=self.max_tau_s,
            interpolation_factor=self.interp,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            bearing_prior_estimator=estimate_bearing_prior,
            sensor_node_ids=sensor_node_ids,
            sensor_gain_offsets_db=sensor_gain_offsets_db,
            node_bearing_strength=self.node_bearing_strength,
            amplitude_ratio_strength=self.amplitude_ratio_strength,
            far_field_initial_range_m=self.far_field_default_range_m,
            far_field_max_range_m=self.far_field_max_range_m,
            band_policy=self.band_policy,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            compact_array_guard=self.compact_array_guard,
            bearing_observed_obs_floor=self.bearing_observed_obs_floor,
            cone_radial_std_floor_m=self.cone_radial_std_floor_m,
            tdoa_outlier_scale_seconds=self.tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=self.sound_speed_uncertainty_fraction if sound_speed_uncertainty_fraction is None else sound_speed_uncertainty_fraction,
            cross_node_tdoa_enabled=self.cross_node_tdoa_enabled,
            cross_node_clock_search_margin=self.cross_node_clock_search_margin,
            sensor_pair_coverage=sensor_pair_coverage,
            half_space=half_space,
        )


@dataclass(slots=True)
class EspritLocalizer:
    max_tau_s: float = 0.02
    freq_min_hz: float = 300.0
    freq_max_hz: float = 3500.0
    interp: int = 4
    far_field_default_range_m: float = 50.0
    far_field_max_range_m: float | None = None
    node_bearing_strength: float = 1.0
    amplitude_ratio_strength: float = 0.15
    # Per-pair GCC-PHAT band and taper; None correlates every bin.
    band_policy: LocalizationBandPolicy | None = None
    # Settings' compact-array collapse guard (far_field_model_selection.py).
    compact_array_guard: CompactArrayGuardSettings = CompactArrayGuardSettings()
    # Settings' `localization_obs_factor_bearing_floor`, as the GCC engine gets it.
    bearing_observed_obs_floor: float = BEARING_OBSERVED_OBS_FACTOR_FLOOR
    # Bearing-cone radial std floor (Settings localization_cone_radial_std_floor_m).
    cone_radial_std_floor_m: float = CONE_RADIAL_STD_FLOOR_M
    # Settings localization_tdoa_outlier_scale_seconds (tdoa_outlier_refit.py; 0 = off).
    tdoa_outlier_scale_seconds: float = DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
    sound_speed_uncertainty_fraction: float = DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION
    # Cross-node pairs search to baseline / c plus the clock margin
    # (core/pair_search_window.py), as the GCC engine and the sidecar do.
    # False holds them to `max_tau_s` (20 ms = 6.9 m of path), which aliased
    # every pair of an 80 m triangle onto a wrong lag: ladder howls solved
    # 18-171 deg off.
    cross_node_tdoa_enabled: bool = False
    cross_node_clock_search_margin: CrossNodeClockSearchMargin = field(default_factory=CrossNodeClockSearchMargin)

    def localize(
        self,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        half_space: str | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        def estimate_bearing_prior(
            estimator_sensor_positions: dict[str, np.ndarray],
            estimator_sensor_windows: dict[str, np.ndarray],
            estimator_sensor_ids: list[str],
            estimator_sample_rate_hz: int,
            estimator_sound_speed_mps: float,
        ) -> BearingPrior:
            return esprit_bearing_prior(
                sensor_positions=estimator_sensor_positions,
                sensor_windows=estimator_sensor_windows,
                sensor_ids=estimator_sensor_ids,
                sample_rate_hz=estimator_sample_rate_hz,
                sound_speed_mps=estimator_sound_speed_mps,
                minimum_frequency_hz=self.freq_min_hz,
                maximum_frequency_hz=self.freq_max_hz,
            )

        return _localize_cartesian(
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            max_tau_s=self.max_tau_s,
            interpolation_factor=self.interp,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            bearing_prior_estimator=estimate_bearing_prior,
            sensor_node_ids=sensor_node_ids,
            sensor_gain_offsets_db=sensor_gain_offsets_db,
            node_bearing_strength=self.node_bearing_strength,
            amplitude_ratio_strength=self.amplitude_ratio_strength,
            far_field_initial_range_m=self.far_field_default_range_m,
            far_field_max_range_m=self.far_field_max_range_m,
            band_policy=self.band_policy,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            compact_array_guard=self.compact_array_guard,
            bearing_observed_obs_floor=self.bearing_observed_obs_floor,
            cone_radial_std_floor_m=self.cone_radial_std_floor_m,
            tdoa_outlier_scale_seconds=self.tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=self.sound_speed_uncertainty_fraction if sound_speed_uncertainty_fraction is None else sound_speed_uncertainty_fraction,
            cross_node_tdoa_enabled=self.cross_node_tdoa_enabled,
            cross_node_clock_search_margin=self.cross_node_clock_search_margin,
            sensor_pair_coverage=sensor_pair_coverage,
            half_space=half_space,
        )
