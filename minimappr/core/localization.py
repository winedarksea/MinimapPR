"""TDOA-based source localization using GCC-PHAT and least squares."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from minimappr.core import gcc_phat_quality
from minimappr.core.localization_band_policy import (
    LocalizationBandPolicy,
    normalize_band_hz,
    solve_pair_front_ends,
    tukey_taper,
)
from minimappr.core.localization_uncertainty import (
    covariance_from_jacobian,
    covariance_to_nested_list,
    embed_planar_covariance_m2,
)
from minimappr.core.cross_node_timing_trust import (
    admitted_pairs_among,
    cross_node_pair_admitted,
    trusted_reference_sensor,
)
from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.pair_timing_uncertainty import (
    inverse_variance_pair_weight,
    optimizer_residual_scale,
    pair_timing_uncertainty_seconds,
    sensors_spanning_two_nodes,
    solver_reference_time_std_seconds,
)
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.tdoa_measurements import PairMeasurementStats
from minimappr.models import LocalizationResult
from minimappr.utils.audio import rms


class LocalizationError(RuntimeError):
    pass


def _minimum_position_std_m(sound_speed_mps: float, sample_rate_hz: int, interp_factor: int) -> float:
    sample_period_s = 1.0 / max(sample_rate_hz * max(interp_factor, 1), 1)
    return max(sound_speed_mps * sample_period_s, 0.05)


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
) -> tuple[float, float]:
    """Return ``(tau_s, quality)``; ``quality`` is the Rust peak-to-sidelobe
    ratio (``gcc_phat_quality``), not the raw peak, which an ``interp``-times
    upsampled IFFT caps at ``1 / interp``.

    ``band_hz`` masks the whitened cross-spectrum to that band (a 0 ceiling
    is Nyquist), mirroring the Rust ``bin_in_band``; ``None`` keeps every bin.
    ``phat_beta`` is the PHAT-beta whitening exponent (``None`` = plain PHAT)."""
    n = signal.size + reference_signal.size
    if n <= 0:
        return 0.0, 0.0

    sig = np.fft.rfft(signal, n=n)
    ref = np.fft.rfft(reference_signal, n=n)
    response = sig * np.conj(ref)

    denom = np.abs(response)
    denom = np.maximum(denom, gcc_phat_quality.GCC_PHAT_WHITENING_MAGNITUDE_FLOOR)
    whitened = response / (denom if phat_beta is None else denom**phat_beta)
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
    circular_magnitudes = np.abs(np.fft.irfft(whitened, n=interp * n))
    max_shift = gcc_phat_quality.gcc_phat_search_lag_count(max_tau_s, sample_rate_hz, interp, circular_magnitudes.size)
    magnitudes = np.concatenate((circular_magnitudes[-max_shift:], circular_magnitudes[: max_shift + 1]))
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
    # Restrict to |τ| ≤ 200 μs: this covers a 5 cm tetrahedral (max ~146 μs)
    # while excluding larger baselines where deep phase wrapping degrades accuracy.
    _PHASE_SLOPE_MAX_TAU_S = 200e-6
    if abs(tau) <= _PHASE_SLOPE_MAX_TAU_S:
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
    # Phase 5: cross-node TDOA. When set, cross-node pairs correlate over the wider
    # tau ceiling. None → tier-c disabled.
    cross_node_max_tau_s: float | None = None
    # obs_factor floor for bearing-observed solves (see cartesian_tdoa.py
    # BEARING_OBSERVED_OBS_FACTOR_FLOOR). 0.0 = legacy confidence crushing.
    bearing_observed_obs_floor: float = 1.0
    # Per-pair GCC-PHAT band and taper (intra-array vs cross-node); None
    # correlates every bin of the windows as given.
    band_policy: LocalizationBandPolicy | None = None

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
            cross_node_max_tau_s=self.cross_node_max_tau_s,
            stats=pair_stats,
            pair_front_ends=pair_front_ends,
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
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
        )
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
                node_position_uncertainty=_node_position_uncertainty(
                    sensor_ids, sensor_node_ids, node_position_std_m
                ),
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise LocalizationError(str(exc)) from exc
        if half_space in ("upper", "lower"):
            from dataclasses import replace

            from minimappr.spatial_audio.geometry import (
                reflect_covariance_into_half_space,
                reflect_position_into_half_space,
            )

            plane_z_m = float(
                np.mean([sensor_positions[sensor_id][2] for sensor_id in sensor_ids])
            )
            reflected_position = reflect_position_into_half_space(
                solve.position_m, plane_z_m, half_space
            )
            was_reflected = not np.allclose(reflected_position, solve.position_m)
            if was_reflected:
                solve = replace(
                    solve,
                    position_m=reflected_position,
                    covariance_m2=reflect_covariance_into_half_space(
                        solve.covariance_m2, was_reflected
                    ),
                )
        result = localization_result_from_cartesian_solve(
            solve=solve,
            reference_sensor=reference_sensor,
            reference_tdoa_s=reference_tdoa_s,
        )
        if half_space in ("upper", "lower"):
            result = result.model_copy(update={"half_space_applied": True})
        if sensor_node_ids is not None:
            result = result.model_copy(
                update={
                    "cross_node_pairs_measured": pair_stats.cross_node_pairs_measured,
                    "cross_node_pairs_untrusted_clock_excluded": pair_stats.cross_node_pairs_untrusted_clock_excluded,
                }
            )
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
    ) -> LocalizationResult:
        if len(sensor_windows) < 3:
            raise LocalizationError("Need at least 3 active sensors for 2D TDOA localization")
        self._validate_inputs(sensor_positions=sensor_positions, sensor_windows=sensor_windows)

        reference_time_std_s = solver_reference_time_std_seconds(sample_rate_hz, self.interp_factor)
        sensor_ids = sorted(sensor_windows.keys())
        energies = {sensor_id: rms(sensor_windows[sensor_id]) for sensor_id in sensor_ids}
        # Every pair is to the reference: an untrusted loudest sensor would
        # refuse all its cross-node pairs, so pick from the trusted group.
        reference_sensor = trusted_reference_sensor(
            sensor_ids,
            energies,
            admitted_pairs_among(sensor_ids, sensor_node_ids, cross_node_untrusted_sensor_ids),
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
        tdoa_s: dict[str, float] = {}
        pair_weights: dict[str, float] = {}
        pair_timing_uncertainty_s: dict[str, float] = {}
        pair_qualities: list[float] = []
        meas_ids: list[str] = []

        for sensor_id in sensor_ids:
            if sensor_id == reference_sensor:
                continue
            if not cross_node_pair_admitted(
                sensor_id,
                reference_sensor,
                sensor_node_ids=sensor_node_ids,
                cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
            ):
                pair_stats.cross_node_pairs_untrusted_clock_excluded += 1
                continue
            # Phase 5 (mirrors measure_pair_tdoas): a pair spanning two nodes may
            # correlate over the wider cross-node tau ceiling. Its clock
            # uncertainty lowers its weight; clock class never drops it (P9).
            is_cross_node = sensors_spanning_two_nodes(sensor_id, reference_sensor, sensor_node_ids)
            timing_uncertainty_s = pair_timing_uncertainty_seconds(
                sensor_id,
                reference_sensor,
                sensor_node_ids=sensor_node_ids,
                sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
            )
            effective_max_tau_s = self.max_tau_s
            if is_cross_node and self.cross_node_max_tau_s is not None:
                # Up to the pair's own baseline / c (mirrors measure_pair_tdoas).
                pair_physical_max_tau_s = float(np.linalg.norm(np.asarray(sensor_positions[sensor_id], dtype=np.float64) - np.asarray(ref_pos, dtype=np.float64))) / speed_of_sound_mps(
                    temperature_c, humidity_fraction
                ) + 1.0 / sample_rate_hz
                effective_max_tau_s = max(self.max_tau_s, float(self.cross_node_max_tau_s), pair_physical_max_tau_s)
            front_end = pair_front_ends.pair_front_end(sensor_id, reference_sensor) if pair_front_ends else None
            taper_fraction = front_end.taper_fraction if front_end is not None else None
            tau_s, pair_quality = gcc_phat(
                signal=tukey_taper(sensor_windows[sensor_id], taper_fraction),
                reference_signal=tukey_taper(reference_signal, taper_fraction),
                sample_rate_hz=sample_rate_hz,
                max_tau_s=effective_max_tau_s,
                interp=max(1, self.interp_factor),
                band_hz=front_end.band_hz if front_end is not None else None,
                phat_beta=front_end.phat_beta if front_end is not None else None,
            )
            if not np.isfinite(tau_s) or not np.isfinite(pair_quality):
                raise LocalizationError(f"Non-finite GCC-PHAT output for sensor {sensor_id}")
            if is_cross_node:
                pair_stats.cross_node_pairs_measured += 1
            tdoa_s[sensor_id] = tau_s
            pair_timing_uncertainty_s[sensor_id] = timing_uncertainty_s
            # Residual rows are scaled by sqrt(inverse-variance weight), so the
            # covariance below widens with the pair's clock uncertainty.
            pair_weights[sensor_id] = math.sqrt(
                inverse_variance_pair_weight(
                    measurement_quality=1.0,
                    timing_uncertainty_seconds=timing_uncertainty_s,
                    reference_time_std_seconds=reference_time_std_s,
                )
            )
            pair_qualities.append(pair_quality)
            meas_ids.append(sensor_id)

        if len(meas_ids) < 2:
            raise LocalizationError("Insufficient independent TDOA measurements for 2D solve")

        sound_speed = speed_of_sound_mps(temperature_c=temperature_c, humidity_fraction=humidity_fraction)
        points = np.vstack([sensor_positions[sid] for sid in sensor_ids])
        z_m = float(fixed_z_m if fixed_z_m is not None else np.mean(points[:, 2]))
        xy0 = np.mean(points[:, :2], axis=0)

        pair_weight_vector = np.asarray([pair_weights[sid] for sid in meas_ids], dtype=np.float64)

        def unweighted_residuals_xy(xy: np.ndarray) -> np.ndarray:
            pos = np.asarray([xy[0], xy[1], z_m], dtype=np.float64)
            dist_ref = np.linalg.norm(pos - ref_pos) + 1e-9
            rows = []
            for sid in meas_ids:
                dist_i = np.linalg.norm(pos - sensor_positions[sid]) + 1e-9
                predicted = (dist_i - dist_ref) / sound_speed
                rows.append(predicted - tdoa_s[sid])
            return np.asarray(rows, dtype=np.float64)

        def residuals_xy(xy: np.ndarray) -> np.ndarray:
            return pair_weight_vector * unweighted_residuals_xy(xy)

        residual_scale = optimizer_residual_scale(multiplier**2 for multiplier in pair_weights.values())
        solved = least_squares(
            lambda xy: residuals_xy(xy) * residual_scale, x0=xy0, method="trf", loss="soft_l1"
        )
        if not solved.success:
            raise LocalizationError("2D TDOA least-squares solve failed")

        xy = solved.x
        if not np.all(np.isfinite(xy)):
            raise LocalizationError("2D localization solver returned non-finite position")
        position = np.asarray([xy[0], xy[1], z_m], dtype=np.float64)
        residual = residuals_xy(xy)
        if not np.all(np.isfinite(residual)):
            raise LocalizationError("2D localization residual contains non-finite values")
        rmse_s = float(np.sqrt(np.mean(np.square(residual))))
        # Confidence scores each pair's expected timing error (its unweighted
        # fit residual combined with its clock 1-sigma), not the weighted
        # residual: down-weighting a weak-clock pair shrinks its residual row,
        # which would otherwise raise confidence as clocks get worse. With no
        # clock uncertainty every weight is 1, so this equals rmse_s.
        expected_pair_timing_error_s = np.hypot(
            unweighted_residuals_xy(xy),
            np.asarray([pair_timing_uncertainty_s[sid] for sid in meas_ids], dtype=np.float64),
        )
        confidence_rmse_s = float(np.sqrt(np.mean(np.square(expected_pair_timing_error_s))))
        tau_scale = max(max(abs(v) for v in tdoa_s.values()), 1e-5)
        confidence = max(0.0, min(1.0, 1.0 - (confidence_rmse_s / tau_scale)))
        if pair_qualities:
            confidence *= float(np.clip(np.mean(pair_qualities), 0.0, 1.0))

        gdop = self._gdop_2d(
            position=position,
            meas_ids=meas_ids,
            sensor_positions=sensor_positions,
            reference_sensor=reference_sensor,
            sound_speed=sound_speed,
        )
        if np.isnan(gdop):
            raise LocalizationError("2D GDOP computation produced NaN")

        minimum_position_std_m = _minimum_position_std_m(
            sound_speed,
            sample_rate_hz,
            self.interp_factor,
        )
        planar_covariance_m2 = covariance_from_jacobian(
            solved.jac / residual_scale,
            rmse_s,
            minimum_time_std_s=1.0 / max(sample_rate_hz * max(self.interp_factor, 1), 1),
            minimum_std_m=minimum_position_std_m,
        )
        position_covariance_m2 = embed_planar_covariance_m2(
            planar_covariance_m2,
            vertical_std_m=minimum_position_std_m,
            minimum_std_m=minimum_position_std_m,
        )
        # Range-mode provenance (Phase 5): the 2D solver historically returned
        # mode=None, which bearing-fusion gate G3 treats as "not fuseable" — so
        # 2D-tier solves (~98% of a compact-array site's output) could never
        # participate in multi-node bearing fusion. RANGE_REFINED renders
        # localized exactly like None did (no haircut applies), so display
        # semantics are unchanged.
        centroid = np.mean(np.vstack([sensor_positions[sid] for sid in sensor_ids]), axis=0)
        radial_offset = position - centroid
        radial_norm = float(np.linalg.norm(radial_offset))
        if radial_norm > 1e-9:
            radial_axis = radial_offset / radial_norm
            radial_variance_m2 = float(radial_axis @ position_covariance_m2 @ radial_axis)
            lateral_variance_m2 = max(
                (float(np.trace(position_covariance_m2)) - radial_variance_m2) / 2.0,
                minimum_position_std_m**2,
            )
            range_observability = float(
                np.clip(
                    np.sqrt(lateral_variance_m2 / max(radial_variance_m2, lateral_variance_m2)),
                    0.0,
                    1.0,
                )
            )
        else:
            range_observability = 0.0
        result = LocalizationResult(
            position_m=(float(position[0]), float(position[1]), float(position[2])),
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            gdop=gdop,
            reference_sensor=reference_sensor,
            tdoa_s=tdoa_s,
            position_covariance_m2=covariance_to_nested_list(position_covariance_m2),
            residual_rms_seconds=rmse_s,
            range_projection_mode="range_refined",
            range_observability=range_observability,
        )
        if sensor_node_ids is not None:
            result = result.model_copy(
                update={
                    "cross_node_pairs_measured": pair_stats.cross_node_pairs_measured,
                    "cross_node_pairs_untrusted_clock_excluded": pair_stats.cross_node_pairs_untrusted_clock_excluded,
                }
            )
        return result

    @staticmethod
    def _gdop(
        position: np.ndarray,
        meas_ids: list[str],
        sensor_positions: dict[str, np.ndarray],
        reference_sensor: str,
        sound_speed: float,
    ) -> float:
        ref_pos = sensor_positions[reference_sensor]
        dist_ref = np.linalg.norm(position - ref_pos) + 1e-9

        jacobian_rows: list[np.ndarray] = []
        for sid in meas_ids:
            pos_i = sensor_positions[sid]
            dist_i = np.linalg.norm(position - pos_i) + 1e-9

            grad = ((position - pos_i) / (dist_i * sound_speed)) - (
                (position - ref_pos) / (dist_ref * sound_speed)
            )
            jacobian_rows.append(grad)

        jacobian = np.vstack(jacobian_rows)
        info = jacobian.T @ jacobian
        if np.linalg.cond(info) > 1e12:
            return float("inf")

        covariance = np.linalg.pinv(info)
        trace = float(np.trace(covariance))
        return float(np.sqrt(max(0.0, trace)))

    @staticmethod
    def _gdop_2d(
        position: np.ndarray,
        meas_ids: list[str],
        sensor_positions: dict[str, np.ndarray],
        reference_sensor: str,
        sound_speed: float,
    ) -> float:
        ref_pos = sensor_positions[reference_sensor]
        dist_ref = np.linalg.norm(position - ref_pos) + 1e-9
        jacobian_rows: list[np.ndarray] = []
        for sid in meas_ids:
            pos_i = sensor_positions[sid]
            dist_i = np.linalg.norm(position - pos_i) + 1e-9
            grad3 = ((position - pos_i) / (dist_i * sound_speed)) - (
                (position - ref_pos) / (dist_ref * sound_speed)
            )
            jacobian_rows.append(grad3[:2])

        jacobian = np.vstack(jacobian_rows)
        info = jacobian.T @ jacobian
        if np.linalg.cond(info) > 1e12:
            return float("inf")
        covariance = np.linalg.pinv(info)
        trace = float(np.trace(covariance))
        return float(np.sqrt(max(0.0, trace)))
