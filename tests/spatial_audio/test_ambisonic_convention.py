"""AmbiX convention: ACN/SN3D harmonics, frame, FuMa conversion."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import factorial, lpmv

from minimappr.spatial_audio.ambisonic_convention import (
    acn_index,
    ambisonic_channel_count_for_order,
    ambisonic_encoding_gains,
    ambisonic_encoding_gains_for_direction_vector,
    ambix_first_order_to_fuma,
    azimuth_elevation_from_unit_direction,
    estimate_direction_from_first_order_intensity,
    fuma_first_order_to_ambix,
    unit_direction_from_azimuth_elevation,
)


def _reference_sn3d(degree_l: int, order_m: int, azimuth: float, elevation: float) -> float:
    """Textbook SN3D real SH (Legendre with Condon-Shortley phase removed)."""
    abs_m = abs(order_m)
    normalisation = math.sqrt(
        (1.0 if abs_m == 0 else 2.0) * factorial(degree_l - abs_m) / factorial(degree_l + abs_m)
    )
    legendre = ((-1.0) ** abs_m) * lpmv(abs_m, degree_l, math.sin(elevation))
    azimuthal = math.cos(abs_m * azimuth) if order_m >= 0 else math.sin(abs_m * azimuth)
    return normalisation * legendre * azimuthal


def test_channel_counts_and_acn_index() -> None:
    assert [ambisonic_channel_count_for_order(order) for order in range(4)] == [1, 4, 9, 16]
    assert acn_index(1, -1) == 1 and acn_index(1, 0) == 2 and acn_index(1, 1) == 3
    assert acn_index(3, 3) == 15
    with pytest.raises(ValueError):
        ambisonic_channel_count_for_order(4)


def test_closed_form_harmonics_match_textbook_sn3d_to_order_3() -> None:
    rng = np.random.default_rng(7)
    for _ in range(50):
        azimuth = rng.uniform(-math.pi, math.pi)
        elevation = rng.uniform(-math.pi / 2, math.pi / 2)
        gains = ambisonic_encoding_gains(azimuth, elevation, 3)
        for degree_l in range(4):
            for order_m in range(-degree_l, degree_l + 1):
                assert gains[acn_index(degree_l, order_m)] == pytest.approx(
                    _reference_sn3d(degree_l, order_m, azimuth, elevation), abs=1e-12
                )


def test_listener_frame_axes() -> None:
    front = ambisonic_encoding_gains(0.0, 0.0, 1)
    left = ambisonic_encoding_gains(math.pi / 2, 0.0, 1)
    up = ambisonic_encoding_gains(0.0, math.pi / 2, 1)
    np.testing.assert_allclose(front, [1, 0, 0, 1], atol=1e-12)  # W Y Z X
    np.testing.assert_allclose(left, [1, 1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(up, [1, 0, 1, 0], atol=1e-12)


def test_azimuth_elevation_round_trip() -> None:
    azimuth, elevation = math.radians(-135.0), math.radians(20.0)
    direction = unit_direction_from_azimuth_elevation(azimuth, elevation)
    back_az, back_el = azimuth_elevation_from_unit_direction(direction)
    assert float(back_az) == pytest.approx(azimuth)
    assert float(back_el) == pytest.approx(elevation)


def test_fuma_ambix_round_trip_and_scaling() -> None:
    ambix = ambisonic_encoding_gains(math.radians(40.0), math.radians(10.0), 1)[:, np.newaxis]
    fuma = ambix_first_order_to_fuma(ambix)
    assert fuma[0, 0] == pytest.approx(1.0 / math.sqrt(2.0))
    np.testing.assert_allclose(fuma_first_order_to_ambix(fuma), ambix, atol=1e-12)


def test_zero_direction_is_rejected() -> None:
    with pytest.raises(ValueError):
        ambisonic_encoding_gains_for_direction_vector((0.0, 0.0, 0.0), 3)


def test_intensity_estimate_recovers_encoded_direction() -> None:
    mono = np.random.default_rng(3).standard_normal(4000)
    direction = unit_direction_from_azimuth_elevation(math.radians(-100.0), math.radians(-25.0))
    bed = ambisonic_encoding_gains_for_direction_vector(direction, 1)[:, np.newaxis] * mono
    np.testing.assert_allclose(estimate_direction_from_first_order_intensity(bed), direction, atol=1e-9)
    with pytest.raises(ValueError):
        estimate_direction_from_first_order_intensity(np.zeros((4, 100)))
