"""TDOA-based source localization using GCC-PHAT and least squares."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from minimappr.core import gcc_phat_quality
from minimappr.core.array_half_space_fold import half_space_fold
from minimappr.core.gcc_phat_upsampling import upsampled_circular_correlation
from minimappr.core.pair_search_window import CrossNodeClockSearchMargin, pair_search_max_tau_seconds
from minimappr.core.localization_band_policy import (
    DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS,
    LocalizationBandPolicy,
    normalize_band_hz,
    solve_pair_front_ends,
    tukey_taper,
)
from minimappr.core.sensor_polarity import GccPhatLobeProbe
from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty
from minimappr.core.cross_node_timing_trust import (
    admitted_pairs_among,
    cross_node_pair_admitted,
    trusted_reference_sensor,
)
from minimappr.core.far_field_bearing_cone import CONE_RADIAL_STD_FLOOR_M
from minimappr.core.far_field_model_selection import (
    DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
    DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
)
from minimappr.core.localization_pair_coverage import (
    SensorPairCoverage,
    coverage_removed_every_pair,
    pair_coverage_result_update,
)
from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.planar_tdoa_solve import (
    CompactArrayModelSelection,
    PlanarTdoaMeasurements,
    PlanarTdoaSolveError,
    solve_planar_tdoa,
)
from minimappr.core.pair_timing_uncertainty import (
    inverse_variance_pair_weight,
    pair_timing_uncertainty_seconds,
    sensors_spanning_two_nodes,
    solver_reference_time_std_seconds,
)
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.tdoa_outlier_refit import DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION, DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
from minimappr.core.tdoa_measurements import (
    PairMeasurementStats,
    cross_node_refusal_result_update,
    polarity_check_update,
    record_refused_cross_node_pair,
)
from minimappr.models import LocalizationResult, PairPolarityCheck
from minimappr.utils.audio import rms


class LocalizationError(RuntimeError):
    pass


def _node_position_uncertainty(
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


def dominant_frequency_hz(window: np.ndarray, sample_rate_hz: int) -> float:
    samples = np.asarray(window, dtype=np.float64).reshape(-1)
    if samples.size <= 1 or sample_rate_hz <= 0:
        return 0.0

    centered = samples - float(np.mean(samples))
    if not np.any(np.abs(centered) > 1e-12):
        return 0.0

    tapered = centered * np.hanning(centered.size)
    spectrum = np.fft.rfft(tapered)
    power = np.abs(spectrum) ** 2
    freqs = np.fft.rfftfreq(tapered.size, d=1.0 / float(sample_rate_hz))
    if power.size <= 1 or freqs.size <= 1:
        return 0.0

    power = power[1:]
    freqs = freqs[1:]
    total_power = float(np.sum(power))
    if total_power <= 1e-12:
        return 0.0
    return float(np.sum(freqs * power) / total_power)


def _phase_slope_tau(
    cross_spectrum: np.ndarray,
    sample_rate_hz: int,
    n_fft: int,
    max_tau_s: float,
    in_band: np.ndarray | None = None,
) -> float | None:
    """Frequency-domain phase-slope delay estimator.

    Fits a linear slope to the unwrapped cross-spectrum phase. More accurate
    than parabolic time-domain interpolation for compact arrays where the
    inter-element delay is a small fraction of one sample. Returns None when
    the delay is too large for reliable phase unwrapping (dense wrapping).
    """
    freqs_hz = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)
    if in_band is not None:
        # Same bins as the PHAT mask, like the Rust `phase_slope_tau`.
        freqs_hz = freqs_hz[in_band]
        cross_spectrum = cross_spectrum[in_band]
    magnitudes = np.abs(cross_spectrum)
    peak_mag = float(np.max(magnitudes)) if magnitudes.size > 0 else 0.0
    if peak_mag < 1e-30:
        return None
    # Restrict to frequency bins where the cross-spectrum has meaningful energy
    mask = magnitudes > (0.05 * peak_mag)
    if int(np.sum(mask)) < 8 or float(np.max(freqs_hz[mask])) < 100.0:
        return None
    phase = np.angle(cross_spectrum[mask])
    phase_unwrapped = np.unwrap(phase)
    # If adjacent unwrapped samples still jump > 0.9π, the delay is too large
    # relative to the frequency bin spacing for reliable unwrapping
    if phase_unwrapped.size > 1 and np.any(np.abs(np.diff(phase_unwrapped)) > np.pi * 0.9):
        return None
    try:
        coeffs = np.polyfit(freqs_hz[mask], phase_unwrapped, 1)
    except (np.linalg.LinAlgError, ValueError):
        return None
    # phase(f) ≈ -2π·f·τ  →  slope = -2π·τ  →  τ = -slope / (2π)
    tau = float(-coeffs[0] / (2.0 * np.pi))
    if not np.isfinite(tau) or abs(tau) > max_tau_s:
        return None
    return tau


def gcc_phat(
    signal: np.ndarray,
    reference_signal: np.ndarray,
    sample_rate_hz: int,
    max_tau_s: float,
    interp: int = 4,
    band_hz: tuple[float, float] | None = None,
    phat_beta: float | None = None,
    positive_peak_only: bool = False,
    lobe_probe: GccPhatLobeProbe | None = None,
    phase_slope_max_tau_s: float = DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS,
) -> tuple[float, float]:
    """Return ``(tau_s, quality)``; ``quality`` is the Rust peak-to-sidelobe
    ratio (``gcc_phat_quality``), not the raw peak, which an ``interp``-times
    upsampled IFFT caps at ``1 / interp``.

    ``band_hz`` masks the whitened cross-spectrum to that band (a 0 ceiling
    is Nyquist), mirroring the Rust ``bin_in_band``; ``None`` keeps every bin.
    ``phat_beta`` is the PHAT-beta whitening exponent (``None`` = plain PHAT).
    ``positive_peak_only`` searches the positive part of the correlation
    instead of its magnitude (Rust ``phat_correlation_from_spectra``); the
    quality stays on the magnitude. ``lobe_probe``, on such a search, receives
    the window's negative-to-positive peak ratio (``core/sensor_polarity.py``).
    ``phase_slope_max_tau_s`` bounds the |tau| at which the phase-slope
    sub-sample refinement is tried (Settings
    ``localization_phase_slope_max_tau_seconds``)."""
    n = signal.size + reference_signal.size
    if n <= 0:
        return 0.0, 0.0

    sig = np.fft.rfft(signal, n=n)
    ref = np.fft.rfft(reference_signal, n=n)
    response = sig * np.conj(ref)

    magnitude = np.abs(response)
    empty_bin = magnitude <= gcc_phat_quality.GCC_PHAT_EMPTY_BIN_MAGNITUDE
    denom = np.where(empty_bin, 1.0, magnitude)
    whitened = np.where(empty_bin, 0.0, response / (denom if phat_beta is None else denom**phat_beta))
    effective_band = normalize_band_hz(band_hz, sample_rate_hz)
    in_band: np.ndarray | None = None
    if effective_band is not None:
        bin_frequencies_hz = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
        in_band = (bin_frequencies_hz >= effective_band[0]) & (bin_frequencies_hz <= effective_band[1])
        whitened = np.where(in_band, whitened, 0.0)
    if phat_beta is not None:
        # Unit mean magnitude over the kept bins, as plain PHAT: the peak must
        # not scale with the absolute signal level (Rust
        # ``normalize_to_unit_mean_magnitude``).
        kept_magnitudes = np.abs(whitened)
        kept_magnitudes = kept_magnitudes[kept_magnitudes > 0.0]
        if kept_magnitudes.size and float(np.sum(kept_magnitudes)) > 0.0:
            whitened = whitened * (kept_magnitudes.size / float(np.sum(kept_magnitudes)))
    if interp > 1 and n % 2 == 0:
        # Zero-padding upsample: the original Nyquist bin becomes an interior
        # bin, so split it across its two mirror bins as Rust
        # ``zero_pad_hermitian_spectrum`` does (else it counts twice).
        whitened[-1] *= 0.5
    circular_correlation = upsampled_circular_correlation(whitened, n, interp)
    circular_magnitudes = np.abs(circular_correlation)
    # On a narrowband pair the negative lobe half a period from the true lag is
    # as tall as the peak; for f > c / (4 d) it falls inside +/- d / c, so a
    # magnitude search flips such pairs. Assuming the two mics share polarity
    # (core/sensor_polarity.py flags a mic that does not), the true lag is
    # never a negative lobe.
    search_correlation = np.maximum(circular_correlation, 0.0) if positive_peak_only else circular_magnitudes
    max_shift = gcc_phat_quality.gcc_phat_search_lag_count(max_tau_s, sample_rate_hz, interp, circular_magnitudes.size)
    magnitudes = np.concatenate((search_correlation[-max_shift:], search_correlation[: max_shift + 1]))
    if positive_peak_only and lobe_probe is not None:
        window = np.concatenate((circular_correlation[-max_shift:], circular_correlation[: max_shift + 1]))
        most_positive = float(np.max(window))
        most_negative = float(np.min(window))
        if most_positive > 0.0:
            lobe_probe.negative_to_positive_peak_ratio = max(-most_negative, 0.0) / most_positive
        elif most_negative < 0.0:
            lobe_probe.negative_to_positive_peak_ratio = math.inf
        else:
            # An all-zero window (a dead or silent channel) has no lobes: not decisive.
            lobe_probe.negative_to_positive_peak_ratio = math.nan
    peak_index = int(np.argmax(magnitudes))
    fractional_peak_offset = 0.0
    if 0 < peak_index < magnitudes.size - 1:
        left_peak = float(magnitudes[peak_index - 1])
        center_peak = float(magnitudes[peak_index])
        right_peak = float(magnitudes[peak_index + 1])
        parabola_denominator = left_peak - (2.0 * center_peak) + right_peak
        if abs(parabola_denominator) > 1e-20:
            fractional_peak_offset = 0.5 * (left_peak - right_peak) / parabola_denominator
            fractional_peak_offset = float(np.clip(fractional_peak_offset, -0.5, 0.5))
    shift = (peak_index + fractional_peak_offset) - max_shift
    tau = shift / float(interp * sample_rate_hz)

    # Attempt phase-slope estimation — more accurate than parabolic for compact
    # arrays where the inter-element delay is a small fraction of one sample.
    # The default |τ| ≤ 200 μs covers a 5 cm tetrahedral (max ~146 μs) while
    # excluding larger baselines where deep phase wrapping degrades accuracy.
    if abs(tau) <= phase_slope_max_tau_s:
        phase_tau = _phase_slope_tau(
            cross_spectrum=response,
            sample_rate_hz=sample_rate_hz,
            n_fft=n,
            max_tau_s=max_tau_s,
            in_band=in_band,
        )
        if phase_tau is not None and abs(phase_tau - tau) < 1.0 / sample_rate_hz:
            tau = phase_tau

    main_lobe_lags = gcc_phat_quality.gcc_phat_main_lobe_half_width_lags(sample_rate_hz, interp, effective_band)
    peak_lag = peak_index - max_shift
    return tau, gcc_phat_quality.peak_to_sidelobe_quality(circular_magnitudes, peak_lag, max_shift, main_lobe_lags)


@dataclass(slots=True)
class LocalizationEngine:
    max_tau_s: float = 0.02
    interp_factor: int = 4
    node_bearing_strength: float = 1.0
    amplitude_ratio_strength: float = 0.15
    far_field_default_range_m: float = 50.0
    # Bounds the radial range search (radial_range_refinement.py); None = unbounded.
    far_field_max_range_m: float | None = None
    # Phase 5: cross-node TDOA. On, cross-node pairs search their own
    # baseline / c (plus the clock margin) past the same-node max_tau_s; off,
    # they are held to max_tau_s (tier-c disabled). The margin itself applies
    # either way, as in the sidecar, which has no such flag; sigma 0 disables it.
    cross_node_tdoa_enabled: bool = False
    cross_node_clock_search_margin: CrossNodeClockSearchMargin = field(default_factory=CrossNodeClockSearchMargin)
    # obs_factor floor for bearing-observed solves (see cartesian_tdoa.py
    # BEARING_OBSERVED_OBS_FACTOR_FLOOR). 0.0 = legacy confidence crushing.
    bearing_observed_obs_floor: float = 1.0
    # Per-pair GCC-PHAT band and taper (intra-array vs cross-node); None
    # correlates every bin of the windows as given.
    band_policy: LocalizationBandPolicy | None = None
    # Compact-array collapse guard (far_field_model_selection.py): measured
    # GCC jitter floor the near-field curvature must beat, and the radius in
    # apertures inside which a compact-array fix is never believed. 0.0 = legacy.
    curvature_evidence_timing_floor_seconds: float = DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
    compact_array_minimum_near_field_range_apertures: float = DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES
    # Bearing-cone radial std floor of an unobservable-range solve
    # (far_field_bearing_cone.py; Settings localization_cone_radial_std_floor_m).
    cone_radial_std_floor_m: float = CONE_RADIAL_STD_FLOOR_M
    # Settings localization_tdoa_outlier_scale_seconds (tdoa_outlier_refit.py; 0 = off).
    tdoa_outlier_scale_seconds: float = DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
    sound_speed_uncertainty_fraction: float = DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION
    # Multi-node curvature guard (plan 2.5; Settings
    # localization_network_curvature_guard_enabled). Off = legacy.
    network_curvature_guard_enabled: bool = False

    def _compact_array_model_selection(self) -> CompactArrayModelSelection:
        return CompactArrayModelSelection(
            far_field_default_range_m=self.far_field_default_range_m,
            curvature_evidence_timing_floor_seconds=self.curvature_evidence_timing_floor_seconds,
            minimum_near_field_range_apertures=self.compact_array_minimum_near_field_range_apertures,
        )

    def _validate_inputs(
        self,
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
        node_position_std_m: dict[str, float] | None = None,
        half_space: str | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        sound_speed_uncertainty_fraction: float | None = None,
    ) -> LocalizationResult:
        if len(sensor_windows) < 4:
            raise LocalizationError("Need at least 4 active sensors for 3D TDOA localization")
        self._validate_inputs(sensor_positions=sensor_positions, sensor_windows=sensor_windows)
        from minimappr.core.cartesian_tdoa import (
            localization_result_from_cartesian_solve,
            measure_pair_tdoas,
            reference_tdoas,
            solve_cartesian_tdoa,
        )

        sensor_ids = sorted(sensor_id for sensor_id in sensor_positions if sensor_id in sensor_windows)
        sound_speed = speed_of_sound_mps(
            temperature_c=temperature_c,
            humidity_fraction=humidity_fraction,
        )
        pair_stats = PairMeasurementStats()
        pair_front_ends = solve_pair_front_ends(
            self.band_policy, sensor_positions, sensor_ids, sensor_node_ids, sound_speed
        )
        measurements = measure_pair_tdoas(
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sensor_ids=sensor_ids,
            sample_rate_hz=sample_rate_hz,
            sound_speed_mps=sound_speed,
            max_tau_s=self.max_tau_s,
            interpolation_factor=self.interp_factor,
            sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            gcc_phat_function=gcc_phat,
            sensor_node_ids=sensor_node_ids,
            cross_node_tdoa_enabled=self.cross_node_tdoa_enabled,
            cross_node_clock_search_margin=self.cross_node_clock_search_margin,
            stats=pair_stats,
            pair_front_ends=pair_front_ends,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            pair_coverage=sensor_pair_coverage,
        )
        array_aperture_m = max(
            (
                float(np.linalg.norm(sensor_positions[a] - sensor_positions[b]))
                for index, a in enumerate(sensor_ids)
                for b in sensor_ids[index + 1 :]
            ),
            default=0.0,
        )
        from minimappr.core.spatial_constraints import build_node_spatial_constraints

        bearing_constraints, amplitude_constraints = build_node_spatial_constraints(
            sensor_positions=sensor_positions,
            sensor_windows=sensor_windows,
            sensor_node_ids=sensor_node_ids,
            sample_rate_hz=sample_rate_hz,
            sound_speed_mps=sound_speed,
            max_tau_s=self.max_tau_s,
            interpolation_factor=self.interp_factor,
            gcc_phat_function=gcc_phat,
            bearing_strength=self.node_bearing_strength,
            amplitude_ratio_strength=self.amplitude_ratio_strength,
            pair_measurements=measurements,
            sensor_gain_offsets_db=sensor_gain_offsets_db,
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
        fold = half_space_fold([sensor_positions[sensor_id] for sensor_id in sensor_ids], half_space)
        try:
            solve = solve_cartesian_tdoa(
                sensor_positions={sensor_id: sensor_positions[sensor_id] for sensor_id in sensor_ids},
                measurements=measurements,
                sound_speed_mps=sound_speed,
                sample_rate_hz=sample_rate_hz,
                interpolation_factor=self.interp_factor,
                reference_sensor=reference_sensor,
                reference_tdoa_s=reference_tdoa_s,
                bearing_constraints=bearing_constraints,
                amplitude_constraints=amplitude_constraints,
                far_field_initial_range_m=self.far_field_default_range_m,
                far_field_max_range_m=self.far_field_max_range_m,
                radial_refinement_enabled=True,
                bearing_observed_obs_floor=self.bearing_observed_obs_floor,
                curvature_evidence_timing_floor_seconds=self.curvature_evidence_timing_floor_seconds,
                minimum_near_field_range_apertures=self.compact_array_minimum_near_field_range_apertures,
                node_position_uncertainty=_node_position_uncertainty(
                    sensor_ids, sensor_node_ids, node_position_std_m
                ),
                clock_offset_uncertainty=SensorClockOffsetUncertainty.for_solve_sensors(
                    sensor_ids, sensor_node_ids, sensor_timing_uncertainty_seconds
                ),
                # The twin the fold below rules out must not widen the covariance as well.
                plane_mirror_ruled_out=None if fold is None else fold.rules_out_one_image,
                sensor_node_ids=sensor_node_ids,
                cone_radial_std_floor_m=self.cone_radial_std_floor_m,
                network_curvature_guard_enabled=self.network_curvature_guard_enabled,
                tdoa_outlier_scale_seconds=self.tdoa_outlier_scale_seconds,
                sound_speed_uncertainty_fraction=self.sound_speed_uncertainty_fraction if sound_speed_uncertainty_fraction is None else sound_speed_uncertainty_fraction,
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
        )
        result = result.model_copy(update={"half_space_applied": half_space_applied, **polarity_check_update(pair_stats)})
        if sensor_node_ids is not None:
            result = result.model_copy(
                update={
                    "cross_node_pairs_measured": pair_stats.cross_node_pairs_measured,
                    **cross_node_refusal_result_update(pair_stats),
                }
            )
        coverage_update = pair_coverage_result_update(sensor_pair_coverage, pair_stats)
        if coverage_update:
            result = result.model_copy(update=coverage_update)
        return result

    def localize_2d(
        self,
        sensor_positions: dict[str, np.ndarray],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        fixed_z_m: float | None = None,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        sensor_pair_coverage: SensorPairCoverage | None = None,
        node_position_std_m: dict[str, float] | None = None,
    ) -> LocalizationResult:
        if len(sensor_windows) < 3:
            raise LocalizationError("Need at least 3 active sensors for 2D TDOA localization")
        self._validate_inputs(sensor_positions=sensor_positions, sensor_windows=sensor_windows)

        reference_time_std_s = solver_reference_time_std_seconds(sample_rate_hz, self.interp_factor)
        sensor_ids = sorted(sensor_windows.keys())
        energies = {sensor_id: rms(sensor_windows[sensor_id]) for sensor_id in sensor_ids}
        # Every pair is to the reference: an untrusted loudest sensor would
        # refuse all its cross-node pairs, so pick from the trusted group.
        reference_candidate_pairs = admitted_pairs_among(sensor_ids, sensor_node_ids, cross_node_untrusted_sensor_ids)
        if sensor_pair_coverage is not None:
            reference_candidate_pairs = sensor_pair_coverage.reference_candidate_pairs(reference_candidate_pairs)
        reference_sensor = trusted_reference_sensor(
            sensor_ids,
            energies,
            reference_candidate_pairs,
            cross_node_untrusted_sensor_ids,
        )
        reference_signal = sensor_windows[reference_sensor]
        ref_pos = sensor_positions[reference_sensor]

        pair_stats = PairMeasurementStats()
        pair_front_ends = solve_pair_front_ends(
            self.band_policy,
            sensor_positions,
            sensor_ids,
            sensor_node_ids,
            speed_of_sound_mps(temperature_c=temperature_c, humidity_fraction=humidity_fraction),
        )
        planar_measurements = PlanarTdoaMeasurements(reference_sensor=reference_sensor)

        for sensor_id in sensor_ids:
            if sensor_id == reference_sensor:
                continue
            if not cross_node_pair_admitted(
                sensor_id,
                reference_sensor,
                sensor_node_ids=sensor_node_ids,
                cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            ):
                record_refused_cross_node_pair(pair_stats, sensor_id, reference_sensor, cross_node_untrusted_sensor_ids)
                continue
            if sensor_pair_coverage is not None and not sensor_pair_coverage.admits_pair(sensor_id, reference_sensor):
                pair_stats.pairs_coverage_excluded += 1
                continue
            # Phase 5 (mirrors measure_pair_tdoas): a pair spanning two nodes
            # searches past max_tau_s to its baseline / c plus a clock margin.
            # Its clock uncertainty also lowers its weight; clock class never
            # drops it (P9).
            is_cross_node = sensors_spanning_two_nodes(sensor_id, reference_sensor, sensor_node_ids)
            timing_uncertainty_s = pair_timing_uncertainty_seconds(
                sensor_id,
                reference_sensor,
                sensor_node_ids=sensor_node_ids,
                sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            )
            # Every pair searches its own baseline / c + 1 sample, plus its
            # clocks' margin when it spans two nodes (core/pair_search_window.py;
            # mirrors measure_pair_tdoas and Rust `pair_max_tau_s`). Without
            # this a 5 cm same-node pair searched the ±20 ms global ceiling and
            # reported physically impossible 0.2–19 ms TDOAs live.
            pair_window_max_tau_s = pair_search_max_tau_seconds(
                baseline_m=float(
                    np.linalg.norm(
                        np.asarray(sensor_positions[sensor_id], dtype=np.float64) - np.asarray(ref_pos, dtype=np.float64)
                    )
                ),
                sound_speed_mps=speed_of_sound_mps(temperature_c, humidity_fraction),
                sample_rate_hz=sample_rate_hz,
                pair_clock_uncertainty_seconds=timing_uncertainty_s,
                clock_margin=self.cross_node_clock_search_margin if is_cross_node else None,
            )
            if is_cross_node and self.cross_node_tdoa_enabled:
                effective_max_tau_s = pair_window_max_tau_s
            else:
                effective_max_tau_s = min(self.max_tau_s, pair_window_max_tau_s)
            if pair_front_ends is not None and not pair_front_ends.pair_has_valid_band(sensor_id, reference_sensor):
                continue
            front_end = pair_front_ends.pair_front_end(sensor_id, reference_sensor) if pair_front_ends else None
            taper_fraction = front_end.taper_fraction if front_end is not None else None
            positive_peak_only = front_end.positive_peak_only if front_end is not None else False
            lobe_probe = GccPhatLobeProbe() if positive_peak_only else None
            tau_s, pair_quality = gcc_phat(
                signal=tukey_taper(sensor_windows[sensor_id], taper_fraction),
                reference_signal=tukey_taper(reference_signal, taper_fraction),
                sample_rate_hz=sample_rate_hz,
                max_tau_s=effective_max_tau_s,
                interp=max(1, self.interp_factor),
                band_hz=front_end.band_hz if front_end is not None else None,
                phat_beta=front_end.phat_beta if front_end is not None else None,
                positive_peak_only=positive_peak_only,
                lobe_probe=lobe_probe,
                **(
                    {"phase_slope_max_tau_s": front_end.phase_slope_max_tau_s}
                    if front_end is not None
                    else {}
                ),
            )
            if lobe_probe is not None:
                pair_stats.intra_array_polarity_checks.append(
                    PairPolarityCheck(
                        sensor_a=sensor_id,
                        sensor_b=reference_sensor,
                        negative_to_positive_peak_ratio=lobe_probe.negative_to_positive_peak_ratio,
                    )
                )
            if not np.isfinite(tau_s) or not np.isfinite(pair_quality):
                raise LocalizationError(f"Non-finite GCC-PHAT output for sensor {sensor_id}")
            if is_cross_node:
                pair_stats.cross_node_pairs_measured += 1
            planar_measurements.tdoa_seconds[sensor_id] = tau_s
            planar_measurements.pair_timing_uncertainty_seconds[sensor_id] = timing_uncertainty_s
            # Residual rows are scaled by sqrt(inverse-variance weight), so the
            # solve covariance widens with the pair's clock uncertainty.
            pair_weight = inverse_variance_pair_weight(
                measurement_quality=1.0,
                timing_uncertainty_seconds=timing_uncertainty_s,
                reference_time_std_seconds=reference_time_std_s,
            )
            if sensor_pair_coverage is not None:
                covered_pair_weight = sensor_pair_coverage.scaled_pair_weight(sensor_id, reference_sensor, pair_weight)
                if covered_pair_weight != pair_weight:
                    pair_stats.pairs_coverage_downweighted += 1
                pair_weight = covered_pair_weight
            planar_measurements.pair_weights[sensor_id] = math.sqrt(pair_weight)
            planar_measurements.pair_qualities.append(pair_quality)

        try:
            result = solve_planar_tdoa(
                sensor_positions=sensor_positions,
                sensor_ids=sensor_ids,
                measurements=planar_measurements,
                sound_speed_mps=speed_of_sound_mps(temperature_c=temperature_c, humidity_fraction=humidity_fraction),
                sample_rate_hz=sample_rate_hz,
                interpolation_factor=self.interp_factor,
                fixed_z_m=fixed_z_m,
                model_selection=self._compact_array_model_selection(),
                node_position_uncertainty=_node_position_uncertainty(sensor_ids, sensor_node_ids, node_position_std_m),
            )
        except PlanarTdoaSolveError as exc:
            raise LocalizationError(str(exc)) from exc
        result = result.model_copy(update=polarity_check_update(pair_stats))
        if sensor_node_ids is not None:
            result = result.model_copy(
                update={
                    "cross_node_pairs_measured": pair_stats.cross_node_pairs_measured,
                    **cross_node_refusal_result_update(pair_stats),
                }
            )
        coverage_update = pair_coverage_result_update(sensor_pair_coverage, pair_stats)
        if coverage_update:
            result = result.model_copy(update=coverage_update)
        return result
