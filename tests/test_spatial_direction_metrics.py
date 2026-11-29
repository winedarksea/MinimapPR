"""Signed direction metrics on synthetic AmbiX (ACN/SN3D) plane waves.

The encoder below is a deliberately independent closed-form SN3D table so the
module's generic Legendre-based harmonics are cross-checked, not reused.
TODO(integrator): the plane-wave encode may switch to R2's
``minimappr/spatial_audio/ambisonic_convention.py`` once it lands.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from minimappr.sim.separation.spatial_direction_metrics import (
    AmbisonicDirectionEstimatorConfig,
    AmbisonicDirectionEstimatorMethod,
    TimeFrequencyWeighting,
    _real_sn3d_spherical_harmonics,
    ambisonic_order_from_channel_count,
    azimuth_elevation_deg_from_direction_vectors,
    compute_signed_direction_error,
    estimate_direction_first_order_active_intensity,
    estimate_direction_signed_steered_response,
    score_ambisonic_direction_against_ground_truth,
)

SAMPLE_RATE_HZ = 48_000
SIGNAL_DURATION_SAMPLES = SAMPLE_RATE_HZ // 2
ACCEPTANCE_TOLERANCE_DEG = 2.0
POLARITY_FLIP_MINIMUM_ERROR_DEG = 178.0

CUBE_DIRECTIONS = [vector for vector in itertools.product((-1, 0, 1), repeat=3) if any(vector)]


def closed_form_sn3d_encoding_gains(unit_vector: np.ndarray, order: int) -> np.ndarray:
    """SN3D real spherical harmonics, ACN order, orders 0-3 (AmbiX convention, no CS phase)."""
    x, y, z = unit_vector
    gains = [
        1.0,
        y,
        z,
        x,
        math.sqrt(3.0) * x * y,
        math.sqrt(3.0) * y * z,
        0.5 * (3.0 * z * z - 1.0),
        math.sqrt(3.0) * x * z,
        math.sqrt(3.0) / 2.0 * (x * x - y * y),
        math.sqrt(5.0 / 8.0) * y * (3.0 * x * x - y * y),
        math.sqrt(15.0) * x * y * z,
        math.sqrt(3.0 / 8.0) * y * (5.0 * z * z - 1.0),
        0.5 * z * (5.0 * z * z - 3.0),
        math.sqrt(3.0 / 8.0) * x * (5.0 * z * z - 1.0),
        math.sqrt(15.0) / 2.0 * z * (x * x - y * y),
        math.sqrt(5.0 / 8.0) * x * (x * x - 3.0 * y * y),
    ]
    return np.asarray(gains[: (order + 1) ** 2])


def encode_plane_wave(unit_vector: np.ndarray, order: int, seed: int = 7) -> np.ndarray:
    source = np.random.default_rng(seed).standard_normal(SIGNAL_DURATION_SAMPLES)
    return closed_form_sn3d_encoding_gains(unit_vector, order)[:, None] * source[None, :]


def normalised(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    return array / np.linalg.norm(array)


def true_azimuth_elevation(unit_vector: np.ndarray) -> tuple[float, float]:
    azimuth_deg, elevation_deg = azimuth_elevation_deg_from_direction_vectors(unit_vector)
    return float(azimuth_deg), float(elevation_deg)


def test_generic_harmonics_match_closed_form_table():
    rng = np.random.default_rng(3)
    for _ in range(20):
        unit_vector = normalised(rng.standard_normal(3))
        azimuth_deg, elevation_deg = true_azimuth_elevation(unit_vector)
        generic = _real_sn3d_spherical_harmonics(np.radians([azimuth_deg]), np.radians([elevation_deg]), 3)[:, 0]
        np.testing.assert_allclose(generic, closed_form_sn3d_encoding_gains(unit_vector, 3), atol=1e-12)


@pytest.mark.parametrize(
    ("order", "estimator_method"),
    [
        (1, AmbisonicDirectionEstimatorMethod.FIRST_ORDER_ACTIVE_INTENSITY),
        (3, AmbisonicDirectionEstimatorMethod.FIRST_ORDER_ACTIVE_INTENSITY),
        (1, AmbisonicDirectionEstimatorMethod.SIGNED_STEERED_RESPONSE),
        (3, AmbisonicDirectionEstimatorMethod.SIGNED_STEERED_RESPONSE),
    ],
)
def test_cube_directions_recovered_within_two_degrees(order, estimator_method):
    worst_error_deg = 0.0
    for cube_vector in CUBE_DIRECTIONS:
        unit_vector = normalised(cube_vector)
        true_azimuth_deg, true_elevation_deg = true_azimuth_elevation(unit_vector)
        estimate, error = score_ambisonic_direction_against_ground_truth(
            encode_plane_wave(unit_vector, order),
            SAMPLE_RATE_HZ,
            true_azimuth_deg,
            true_elevation_deg,
            estimator_method,
        )
        assert estimate.estimator_method is estimator_method
        assert estimate.directional_energy_ratio == pytest.approx(1.0, rel=1e-6)
        worst_error_deg = max(worst_error_deg, error.great_circle_error_deg)
    assert worst_error_deg < ACCEPTANCE_TOLERANCE_DEG


def test_steered_response_reports_full_bed_order():
    estimate = estimate_direction_signed_steered_response(
        encode_plane_wave(normalised([1, 1, 0]), 3), SAMPLE_RATE_HZ
    )
    assert estimate.ambisonic_order_used == 3


@pytest.mark.parametrize("order", [1, 3])
@pytest.mark.parametrize(
    "estimator_method",
    [
        AmbisonicDirectionEstimatorMethod.FIRST_ORDER_ACTIVE_INTENSITY,
        AmbisonicDirectionEstimatorMethod.SIGNED_STEERED_RESPONSE,
    ],
)
def test_omni_polarity_flip_reads_antipode(order, estimator_method):
    unit_vector = normalised([1, 0.4, 0.3])
    signals = encode_plane_wave(unit_vector, order)
    signals[0] *= -1.0
    _, error = score_ambisonic_direction_against_ground_truth(
        signals, SAMPLE_RATE_HZ, *true_azimuth_elevation(unit_vector), estimator_method
    )
    assert error.great_circle_error_deg > POLARITY_FLIP_MINIMUM_ERROR_DEG


def test_left_right_channel_sign_error_reads_as_signed_azimuth_mirror():
    unit_vector = normalised([1, 1, 0])  # azimuth +45 deg
    signals = encode_plane_wave(unit_vector, 1)
    signals[1] *= -1.0  # ACN 1 is Y
    _, error = score_ambisonic_direction_against_ground_truth(
        signals, SAMPLE_RATE_HZ, 45.0, 0.0, AmbisonicDirectionEstimatorMethod.FIRST_ORDER_ACTIVE_INTENSITY
    )
    assert error.signed_azimuth_error_deg == pytest.approx(-90.0, abs=1e-6)
    assert error.signed_elevation_error_deg == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("weighting", list(TimeFrequencyWeighting))
def test_band_limited_estimate_robust_to_uncorrelated_channel_noise(weighting):
    unit_vector = normalised([-0.3, 0.8, 0.5])
    signals = encode_plane_wave(unit_vector, 3)
    noise_rms_relative_to_source = 0.1  # 20 dB per-channel SNR
    signals = signals + noise_rms_relative_to_source * np.random.default_rng(11).standard_normal(signals.shape)
    config = AmbisonicDirectionEstimatorConfig(band_low_hz=2_000.0, band_high_hz=8_000.0, time_frequency_weighting=weighting)
    for estimator in (estimate_direction_first_order_active_intensity, estimate_direction_signed_steered_response):
        estimate = estimator(signals, SAMPLE_RATE_HZ, config)
        error = compute_signed_direction_error(
            estimate.azimuth_deg, estimate.elevation_deg, *true_azimuth_elevation(unit_vector)
        )
        assert error.great_circle_error_deg < ACCEPTANCE_TOLERANCE_DEG


def test_signed_error_wraps_azimuth_across_rear():
    error = compute_signed_direction_error(-175.0, 10.0, 175.0, 5.0)
    assert error.signed_azimuth_error_deg == pytest.approx(10.0)
    assert error.signed_elevation_error_deg == pytest.approx(5.0)
    assert 0.0 < error.great_circle_error_deg < 12.0


def test_silence_and_bad_channel_counts_raise():
    with pytest.raises(ValueError, match="no energy"):
        estimate_direction_first_order_active_intensity(np.zeros((4, 4_096)), SAMPLE_RATE_HZ)
    with pytest.raises(ValueError, match="channel count"):
        ambisonic_order_from_channel_count(9 + 1)
    with pytest.raises(ValueError, match="no STFT bins"):
        estimate_direction_first_order_active_intensity(
            encode_plane_wave(normalised([1, 0, 0]), 1),
            SAMPLE_RATE_HZ,
            AmbisonicDirectionEstimatorConfig(band_low_hz=30_000.0),
        )


def test_omni_only_signal_has_no_resolvable_direction():
    signals = np.zeros((4, 4_096))
    signals[0] = np.random.default_rng(1).standard_normal(4_096)
    with pytest.raises(ValueError, match="no resolvable direction"):
        estimate_direction_first_order_active_intensity(signals, SAMPLE_RATE_HZ)
