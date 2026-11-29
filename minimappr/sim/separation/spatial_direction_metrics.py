"""Signed direction metrics for AmbiX (ACN / SN3D) beds and encoded objects.

Convention (listener frame): +X front, +Y left, +Z up; azimuth counter-clockwise
from +X toward +Y, elevation positive up.  ACN channel ``l*l + l + m``; SN3D
normalisation (W gain 1, first-order gains are the plain unit-vector components).

Two estimators, both *pressure referenced* (cross-spectra against W) so that the
result is signed: a polarity inversion of W relative to the directional channels
reads as the antipode (~180 deg) instead of being silently absorbed.

* ``first_order_active_intensity`` -- active intensity vector
  ``Re(conj(W) * [X, Y, Z])`` summed over the band-limited STFT.
* ``signed_steered_response`` -- peak search of
  ``r(u) = sum_{odd l} (2l+1) sum_m Y_lm(u) C_lm`` over a fine grid, then a local
  continuous refinement.  Only odd degrees are used because odd spherical
  harmonics are antisymmetric: the pattern is then odd under ``u -> -u`` and a W
  polarity flip maps exactly to the antipode.  Even degrees cross-correlated with
  W add a symmetric component that would mask such a flip.

TODO(integrator): once ``minimappr/spatial_audio/ambisonic_convention.py`` (R2)
lands, switch ``_real_sn3d_spherical_harmonics`` to its order-3 encoder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import lpmv


class AmbisonicDirectionEstimatorMethod(str, Enum):
    FIRST_ORDER_ACTIVE_INTENSITY = "first_order_active_intensity"
    SIGNED_STEERED_RESPONSE = "signed_steered_response"


class TimeFrequencyWeighting(str, Enum):
    # Each TF bin contributes proportionally to its energy (loud bins dominate).
    ENERGY = "energy"
    # Each TF bin contributes its unit first-order intensity direction (one vote per bin).
    UNIFORM = "uniform"


@dataclass(frozen=True, slots=True)
class AmbisonicDirectionEstimatorConfig:
    """Operational constants for the direction estimators.

    ``band_low_hz`` / ``band_high_hz`` of ``None`` mean DC / Nyquist.
    ``steered_grid_step_deg`` sets the coarse lat-long search grid; the
    Nelder-Mead refinement then converges to ``steered_refinement_tolerance_deg``
    with a response tolerance relative to the grid peak (signal-scale invariant).
    ``minimum_directional_energy_ratio`` rejects scenes whose pressure-referenced
    directional energy is a negligible fraction of W energy (silence / pure
    diffuse field), where any direction would be noise.
    """

    stft_frame_length_samples: int = 1024
    stft_hop_samples: int = 512
    band_low_hz: float | None = None
    band_high_hz: float | None = None
    time_frequency_weighting: TimeFrequencyWeighting = TimeFrequencyWeighting.ENERGY
    steered_grid_step_deg: float = 2.0
    steered_refinement_enabled: bool = True
    steered_refinement_tolerance_deg: float = 1e-4
    steered_refinement_relative_response_tolerance: float = 1e-12
    minimum_directional_energy_ratio: float = 1e-6


@dataclass(frozen=True, slots=True)
class AmbisonicDirectionEstimate:
    azimuth_deg: float
    elevation_deg: float
    estimator_method: AmbisonicDirectionEstimatorMethod
    ambisonic_order_used: int
    # |directional cross-spectrum| / W energy: 1 for an in-phase plane wave,
    # -> 0 for a diffuse field.  Not sign-sensitive; the direction carries the sign.
    directional_energy_ratio: float


@dataclass(frozen=True, slots=True)
class SignedDirectionErrorDegrees:
    """Estimate minus truth.  Azimuth wrapped to (-180, 180]."""

    signed_azimuth_error_deg: float
    signed_elevation_error_deg: float
    great_circle_error_deg: float


# ── Geometry helpers ──────────────────────────────────────────────────────────


def direction_unit_vectors_from_azimuth_elevation_deg(
    azimuth_deg: NDArray[np.float64] | float,
    elevation_deg: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Return unit vectors with shape ``(..., 3)`` in the listener frame."""
    azimuth_rad = np.radians(np.asarray(azimuth_deg, dtype=np.float64))
    elevation_rad = np.radians(np.asarray(elevation_deg, dtype=np.float64))
    cos_elevation = np.cos(elevation_rad)
    return np.stack(
        [cos_elevation * np.cos(azimuth_rad), cos_elevation * np.sin(azimuth_rad), np.sin(elevation_rad)],
        axis=-1,
    )


def azimuth_elevation_deg_from_direction_vectors(
    direction_vectors: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Inverse of :func:`direction_unit_vectors_from_azimuth_elevation_deg` (vectors need not be unit)."""
    vectors = np.asarray(direction_vectors, dtype=np.float64)
    horizontal = np.hypot(vectors[..., 0], vectors[..., 1])
    azimuth_deg = np.degrees(np.arctan2(vectors[..., 1], vectors[..., 0]))
    elevation_deg = np.degrees(np.arctan2(vectors[..., 2], horizontal))
    return azimuth_deg, elevation_deg


def wrap_angle_deg(angle_deg: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Wrap to (-180, 180]."""
    wrapped = -((-np.asarray(angle_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0)
    return wrapped


def great_circle_angle_deg(
    first_unit_vectors: NDArray[np.float64], second_unit_vectors: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Angle between unit vectors (``atan2`` form: accurate near 0 and 180 deg)."""
    first = np.asarray(first_unit_vectors, dtype=np.float64)
    second = np.asarray(second_unit_vectors, dtype=np.float64)
    cross_norm = np.linalg.norm(np.cross(first, second), axis=-1)
    dot = np.sum(first * second, axis=-1)
    return np.degrees(np.arctan2(cross_norm, dot))


def compute_signed_direction_error(
    estimated_azimuth_deg: float,
    estimated_elevation_deg: float,
    true_azimuth_deg: float,
    true_elevation_deg: float,
) -> SignedDirectionErrorDegrees:
    estimated_vector = direction_unit_vectors_from_azimuth_elevation_deg(estimated_azimuth_deg, estimated_elevation_deg)
    true_vector = direction_unit_vectors_from_azimuth_elevation_deg(true_azimuth_deg, true_elevation_deg)
    return SignedDirectionErrorDegrees(
        signed_azimuth_error_deg=float(wrap_angle_deg(estimated_azimuth_deg - true_azimuth_deg)),
        signed_elevation_error_deg=float(estimated_elevation_deg - true_elevation_deg),
        great_circle_error_deg=float(great_circle_angle_deg(estimated_vector, true_vector)),
    )


# ── Ambisonic helpers ─────────────────────────────────────────────────────────


def ambisonic_order_from_channel_count(channel_count: int) -> int:
    order = math.isqrt(channel_count) - 1
    if order < 1 or (order + 1) ** 2 != channel_count:
        raise ValueError(f"AmbiX channel count must be (N+1)^2 with N >= 1, got {channel_count}")
    return order


def _real_sn3d_spherical_harmonics(
    azimuth_rad: NDArray[np.float64], elevation_rad: NDArray[np.float64], order: int
) -> NDArray[np.float64]:
    """Real SN3D spherical harmonics in ACN order, shape ``(channels, directions)``.

    scipy's ``lpmv`` includes the Condon-Shortley phase, which ambisonics omits,
    hence the ``(-1)^m`` factor.
    """
    azimuth = np.atleast_1d(np.asarray(azimuth_rad, dtype=np.float64))
    sin_elevation = np.sin(np.atleast_1d(np.asarray(elevation_rad, dtype=np.float64)))
    harmonics = np.empty(((order + 1) ** 2, azimuth.size), dtype=np.float64)
    for degree in range(order + 1):
        for signed_m in range(-degree, degree + 1):
            abs_m = abs(signed_m)
            normalisation = math.sqrt(
                (1.0 if abs_m == 0 else 2.0) * math.factorial(degree - abs_m) / math.factorial(degree + abs_m)
            )
            legendre = ((-1.0) ** abs_m) * lpmv(abs_m, degree, sin_elevation)
            azimuthal = np.cos(abs_m * azimuth) if signed_m >= 0 else np.sin(abs_m * azimuth)
            harmonics[degree * degree + degree + signed_m] = normalisation * legendre * azimuthal
    return harmonics


def _band_bin_mask(config: AmbisonicDirectionEstimatorConfig, sample_rate_hz: float) -> NDArray[np.bool_]:
    bin_frequencies_hz = np.fft.rfftfreq(config.stft_frame_length_samples, d=1.0 / sample_rate_hz)
    low_hz = 0.0 if config.band_low_hz is None else config.band_low_hz
    high_hz = sample_rate_hz / 2.0 if config.band_high_hz is None else config.band_high_hz
    mask = (bin_frequencies_hz >= low_hz) & (bin_frequencies_hz <= high_hz)
    if not mask.any():
        raise ValueError(f"Band {low_hz}-{high_hz} Hz contains no STFT bins")
    return mask


def _band_limited_channel_spectra(
    channel_signal: NDArray[np.float64],
    config: AmbisonicDirectionEstimatorConfig,
    band_mask: NDArray[np.bool_],
) -> NDArray[np.complex128]:
    """Hann-windowed STFT of one channel restricted to the band, shape ``(frames, bins)``."""
    frame_length = config.stft_frame_length_samples
    frames = np.lib.stride_tricks.sliding_window_view(channel_signal, frame_length)[:: config.stft_hop_samples]
    return np.fft.rfft(frames * np.hanning(frame_length), axis=-1)[:, band_mask]


def _pressure_referenced_cross_spectra(
    ambix_signals: NDArray[np.floating],
    sample_rate_hz: float,
    config: AmbisonicDirectionEstimatorConfig,
) -> NDArray[np.float64]:
    """``C_n = sum_tf w_tf Re(conj(W_tf) A_n,tf)`` per ACN channel (``C_0`` = W energy).

    Reduced channel by channel so a 16-channel bed never holds 16 full STFTs.
    """
    signals = np.asarray(ambix_signals, dtype=np.float64)
    if signals.ndim != 2:
        raise ValueError(f"AmbiX signals must be (channels, samples), got shape {signals.shape}")
    ambisonic_order_from_channel_count(signals.shape[0])
    if signals.shape[1] < config.stft_frame_length_samples:
        raise ValueError(
            f"Need at least {config.stft_frame_length_samples} samples, got {signals.shape[1]}"
        )
    band_mask = _band_bin_mask(config, sample_rate_hz)
    omni_spectra_conjugate = np.conj(_band_limited_channel_spectra(signals[0], config, band_mask))

    def cross_spectrum(acn_index: int) -> NDArray[np.float64]:
        return np.real(omni_spectra_conjugate * _band_limited_channel_spectra(signals[acn_index], config, band_mask))

    first_order_cross = {acn_index: cross_spectrum(acn_index) for acn_index in (1, 2, 3)}
    if config.time_frequency_weighting is TimeFrequencyWeighting.UNIFORM:
        intensity_norm = np.sqrt(sum(values**2 for values in first_order_cross.values()))
        positive = intensity_norm > 0.0
        bin_weights = np.where(positive, 1.0 / np.where(positive, intensity_norm, 1.0), 0.0)
    else:
        bin_weights = np.ones_like(first_order_cross[1])

    cross_spectra = np.empty(signals.shape[0], dtype=np.float64)
    cross_spectra[0] = float(np.sum(bin_weights * np.abs(omni_spectra_conjugate) ** 2))
    for acn_index in range(1, signals.shape[0]):
        values = first_order_cross[acn_index] if acn_index in first_order_cross else cross_spectrum(acn_index)
        cross_spectra[acn_index] = float(np.sum(bin_weights * values))
    if cross_spectra[0] <= 0.0:
        raise ValueError("W channel has no energy in the analysis band; direction is undefined")
    return cross_spectra


def _require_directional_energy(
    directional_magnitude: float, omni_energy: float, config: AmbisonicDirectionEstimatorConfig
) -> float:
    ratio = directional_magnitude / omni_energy
    if ratio < config.minimum_directional_energy_ratio:
        raise ValueError(
            f"Directional energy ratio {ratio:.3g} below {config.minimum_directional_energy_ratio}; "
            "scene has no resolvable direction"
        )
    return ratio


# ── Estimators ────────────────────────────────────────────────────────────────


def estimate_direction_first_order_active_intensity(
    ambix_signals: NDArray[np.floating],
    sample_rate_hz: float,
    config: AmbisonicDirectionEstimatorConfig = AmbisonicDirectionEstimatorConfig(),
) -> AmbisonicDirectionEstimate:
    """Direction of the active intensity vector (uses ACN 0-3 of any order >= 1 bed)."""
    first_order_signals = np.asarray(ambix_signals)[:4]
    cross_spectra = _pressure_referenced_cross_spectra(first_order_signals, sample_rate_hz, config)
    # ACN 1/2/3 are Y/Z/X; never abs() these -- the sign is the polarity information.
    intensity_vector = np.array([cross_spectra[3], cross_spectra[1], cross_spectra[2]])
    ratio = _require_directional_energy(float(np.linalg.norm(intensity_vector)), cross_spectra[0], config)
    azimuth_deg, elevation_deg = azimuth_elevation_deg_from_direction_vectors(intensity_vector)
    return AmbisonicDirectionEstimate(
        azimuth_deg=float(azimuth_deg),
        elevation_deg=float(elevation_deg),
        estimator_method=AmbisonicDirectionEstimatorMethod.FIRST_ORDER_ACTIVE_INTENSITY,
        ambisonic_order_used=1,
        directional_energy_ratio=ratio,
    )


def _odd_degree_steering_weights(order: int) -> NDArray[np.float64]:
    weights = np.zeros((order + 1) ** 2, dtype=np.float64)
    for degree in range(1, order + 1, 2):
        weights[degree * degree : (degree + 1) ** 2] = 2 * degree + 1
    return weights


def estimate_direction_signed_steered_response(
    ambix_signals: NDArray[np.floating],
    sample_rate_hz: float,
    config: AmbisonicDirectionEstimatorConfig = AmbisonicDirectionEstimatorConfig(),
) -> AmbisonicDirectionEstimate:
    """Peak of the odd-degree pressure-referenced steered response at the bed's full order."""
    signals = np.asarray(ambix_signals)
    order = ambisonic_order_from_channel_count(signals.shape[0])
    cross_spectra = _pressure_referenced_cross_spectra(signals, sample_rate_hz, config)
    weighted_cross_spectra = _odd_degree_steering_weights(order) * cross_spectra

    def steered_response(azimuth_rad: NDArray[np.float64], elevation_rad: NDArray[np.float64]) -> NDArray[np.float64]:
        return weighted_cross_spectra @ _real_sn3d_spherical_harmonics(azimuth_rad, elevation_rad, order)

    step_deg = config.steered_grid_step_deg
    grid_azimuth_deg, grid_elevation_deg = np.meshgrid(
        np.arange(-180.0, 180.0, step_deg), np.linspace(-90.0, 90.0, int(round(180.0 / step_deg)) + 1)
    )
    grid_response = steered_response(np.radians(grid_azimuth_deg.ravel()), np.radians(grid_elevation_deg.ravel()))
    best_index = int(np.argmax(grid_response))
    best_azimuth_deg = float(grid_azimuth_deg.ravel()[best_index])
    best_elevation_deg = float(grid_elevation_deg.ravel()[best_index])
    peak_response = float(grid_response[best_index])

    if config.steered_refinement_enabled:
        # Elevation beyond +-90 deg is harmless: the harmonics are evaluated from
        # (az, el) directly and the result is re-normalised through a unit vector.
        def negative_response(azimuth_elevation_deg: NDArray[np.float64]) -> float:
            azimuth_rad, elevation_rad = np.radians(azimuth_elevation_deg)
            return -float(steered_response(np.array([azimuth_rad]), np.array([elevation_rad]))[0])

        result = minimize(
            negative_response,
            np.array([best_azimuth_deg, best_elevation_deg]),
            method="Nelder-Mead",
            options={
                "xatol": config.steered_refinement_tolerance_deg,
                "fatol": abs(peak_response) * config.steered_refinement_relative_response_tolerance,
            },
        )
        if -result.fun >= peak_response:
            refined_vector = direction_unit_vectors_from_azimuth_elevation_deg(result.x[0], result.x[1])
            refined_azimuth, refined_elevation = azimuth_elevation_deg_from_direction_vectors(refined_vector)
            best_azimuth_deg, best_elevation_deg = float(refined_azimuth), float(refined_elevation)
            peak_response = float(-result.fun)

    # A unit-amplitude in-phase plane wave peaks at C_0 * sum_{odd l} (2l+1) (addition theorem).
    peak_gain = float(np.sum([2 * degree + 1 for degree in range(1, order + 1, 2)]))
    ratio = _require_directional_energy(max(peak_response, 0.0) / peak_gain, cross_spectra[0], config)
    return AmbisonicDirectionEstimate(
        azimuth_deg=best_azimuth_deg,
        elevation_deg=best_elevation_deg,
        estimator_method=AmbisonicDirectionEstimatorMethod.SIGNED_STEERED_RESPONSE,
        ambisonic_order_used=order,
        directional_energy_ratio=ratio,
    )


def score_ambisonic_direction_against_ground_truth(
    ambix_signals: NDArray[np.floating],
    sample_rate_hz: float,
    true_azimuth_deg: float,
    true_elevation_deg: float,
    estimator_method: AmbisonicDirectionEstimatorMethod,
    config: AmbisonicDirectionEstimatorConfig = AmbisonicDirectionEstimatorConfig(),
) -> tuple[AmbisonicDirectionEstimate, SignedDirectionErrorDegrees]:
    """Estimate with the explicitly chosen method and return the signed error vs truth."""
    if estimator_method is AmbisonicDirectionEstimatorMethod.FIRST_ORDER_ACTIVE_INTENSITY:
        estimate = estimate_direction_first_order_active_intensity(ambix_signals, sample_rate_hz, config)
    elif estimator_method is AmbisonicDirectionEstimatorMethod.SIGNED_STEERED_RESPONSE:
        estimate = estimate_direction_signed_steered_response(ambix_signals, sample_rate_hz, config)
    else:
        raise ValueError(f"Unknown estimator method {estimator_method!r}")
    error = compute_signed_direction_error(
        estimate.azimuth_deg, estimate.elevation_deg, true_azimuth_deg, true_elevation_deg
    )
    return estimate, error
