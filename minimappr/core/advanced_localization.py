"""Localizers that add a bearing method to the shared Cartesian solve (``core/cartesian_localization.py``)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from minimappr.core import localization
from minimappr.core.cartesian_localization import BearingPriorEstimator, CartesianSolveSettings, localize_cartesian
from minimappr.core.cartesian_tdoa import BEARING_OBSERVED_OBS_FACTOR_FLOOR
from minimappr.core.far_field_bearing_cone import CONE_RADIAL_STD_FLOOR_M
from minimappr.core.far_field_model_selection import CompactArrayGuardSettings
from minimappr.core.localization_band_policy import LocalizationBandPolicy
from minimappr.core.localization_pair_coverage import SensorPairCoverage
from minimappr.core.pair_search_window import CrossNodeClockSearchMargin
from minimappr.core.subspace_bearing import (
    BearingPrior,
    esprit_bearing_prior,
    music_bearing_prior,
)
from minimappr.core.tdoa_outlier_refit import DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION, DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
from minimappr.models import LocalizationResult


@dataclass(slots=True)
class _CartesianLocalizer:
    """Settings and call shared by every localizer here; a subclass adds its bearing prior."""

    max_tau_s: float = 0.02
    interp: int = 4
    # Seeds the radial search, which stops at ``far_field_max_range_m`` (None =
    # unbounded): a cost still falling there is reported as an asymptotic
    # bearing, not a 10^6 m fix.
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
    # Settings localization_network_curvature_guard_enabled, as the GCC engine gets it.
    network_curvature_guard_enabled: bool = False

    def _bearing_prior_estimator(self) -> BearingPriorEstimator | None:
        return None

    def _solve_settings(self) -> CartesianSolveSettings:
        return CartesianSolveSettings(
            max_tau_s=self.max_tau_s,
            interpolation_factor=self.interp,
            node_bearing_strength=self.node_bearing_strength,
            amplitude_ratio_strength=self.amplitude_ratio_strength,
            far_field_default_range_m=self.far_field_default_range_m,
            far_field_max_range_m=self.far_field_max_range_m,
            cross_node_tdoa_enabled=self.cross_node_tdoa_enabled,
            cross_node_clock_search_margin=self.cross_node_clock_search_margin,
            band_policy=self.band_policy,
            compact_array_guard=self.compact_array_guard,
            bearing_observed_obs_floor=self.bearing_observed_obs_floor,
            cone_radial_std_floor_m=self.cone_radial_std_floor_m,
            tdoa_outlier_scale_seconds=self.tdoa_outlier_scale_seconds,
            sound_speed_uncertainty_fraction=self.sound_speed_uncertainty_fraction,
            network_curvature_guard_enabled=self.network_curvature_guard_enabled,
        )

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
        node_position_std_m: dict[str, float] | None = None,
    ) -> LocalizationResult:
        return localize_cartesian(
            settings=self._solve_settings(),
            gcc_phat_function=localization.gcc_phat,
            bearing_prior_estimator=self._bearing_prior_estimator(),
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sample_rate_hz=sample_rate_hz,
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            sensor_node_ids=sensor_node_ids,
            sensor_gain_offsets_db=sensor_gain_offsets_db,
            node_position_std_m=node_position_std_m,
            half_space=half_space,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            sensor_pair_coverage=sensor_pair_coverage,
            sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
        )


@dataclass(slots=True)
class SRPPhatLocalizer(_CartesianLocalizer):
    # Legacy grid fields, ignored: the solve is the GCC engine's.
    grid_resolution_m: float = 0.5
    search_padding_m: float = 2.0
    max_grid_points: int = 60_000
    far_field_azimuth_step_deg: float = 6.0
    far_field_elevation_step_deg: float = 8.0


@dataclass(slots=True)
class MusicLocalizer(_CartesianLocalizer):
    azimuth_step_deg: float = 6.0
    elevation_step_deg: float = 8.0
    freq_min_hz: float = 300.0
    freq_max_hz: float = 3500.0
    source_count: int | None = None

    def _bearing_prior_estimator(self) -> BearingPriorEstimator:
        def estimate(
            sensor_positions: dict[str, np.ndarray],
            sensor_windows: dict[str, np.ndarray],
            sensor_ids: list[str],
            sample_rate_hz: int,
            sound_speed_mps: float,
        ) -> BearingPrior:
            return music_bearing_prior(
                sensor_positions=sensor_positions,
                sensor_windows=sensor_windows,
                sensor_ids=sensor_ids,
                sample_rate_hz=sample_rate_hz,
                sound_speed_mps=sound_speed_mps,
                azimuth_step_deg=self.azimuth_step_deg,
                elevation_step_deg=self.elevation_step_deg,
                minimum_frequency_hz=self.freq_min_hz,
                maximum_frequency_hz=self.freq_max_hz,
                source_count=self.source_count,
            )

        return estimate


@dataclass(slots=True)
class EspritLocalizer(_CartesianLocalizer):
    freq_min_hz: float = 300.0
    freq_max_hz: float = 3500.0

    def _bearing_prior_estimator(self) -> BearingPriorEstimator:
        def estimate(
            sensor_positions: dict[str, np.ndarray],
            sensor_windows: dict[str, np.ndarray],
            sensor_ids: list[str],
            sample_rate_hz: int,
            sound_speed_mps: float,
        ) -> BearingPrior:
            return esprit_bearing_prior(
                sensor_positions=sensor_positions,
                sensor_windows=sensor_windows,
                sensor_ids=sensor_ids,
                sample_rate_hz=sample_rate_hz,
                sound_speed_mps=sound_speed_mps,
                minimum_frequency_hz=self.freq_min_hz,
                maximum_frequency_hz=self.freq_max_hz,
            )

        return estimate
