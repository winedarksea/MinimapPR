"""Acceptance: the A-to-B bed reports the source's true signed direction.

Before the 2026-11 fix the bed was emitted as FuMa-scaled W, X, Y, Z with an
inverted pressure-gradient sign: every source read back 180 deg away (and
garbage when the rows were read as ACN, as every writer does).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from minimappr.spatial_audio import atob_foa, encode_ambisonics
from minimappr.spatial_audio.ambisonic_convention import (
    ACN_W,
    ACN_X,
    azimuth_elevation_from_unit_direction,
    estimate_direction_from_first_order_intensity,
)
from tests.spatial_audio.tetra_source_rendering import render_source_on_tetra, wrap_degrees

SAMPLE_RATE_HZ = 16_000
STABLE_MARGIN_SAMPLES = 2048
MAX_SIGNED_AZIMUTH_ERROR_DEG = 5.0
MAX_ELEVATION_ERROR_DEG = 5.0
RING_AZIMUTHS_DEG = (-180, -135, -90, -45, 0, 30, 45, 90, 135, 150)
RING_ELEVATIONS_DEG = (-30, 0, 30)
# The 5 cm tetra's first-order bias grows toward the 3.4 kHz alias cutoff
# (measured max: plane wave 150-6000 Hz 4.2 deg; 1 m near field 150-4000 Hz
# 4.7 deg, 150-6000 Hz 5.6 deg), so the near-field gate uses 150-4000 Hz.
NEAR_FIELD_BAND_HZ = (150.0, 4000.0)


def _bearing_deg(bed: np.ndarray) -> tuple[float, float]:
    direction = estimate_direction_from_first_order_intensity(
        bed[:, STABLE_MARGIN_SAMPLES:-STABLE_MARGIN_SAMPLES]
    )
    azimuth, elevation = azimuth_elevation_from_unit_direction(direction)
    return math.degrees(float(azimuth)), math.degrees(float(elevation))


def _assert_bearing(bed: np.ndarray, azimuth_deg: float, elevation_deg: float) -> None:
    estimated_az, estimated_el = _bearing_deg(bed)
    signed_error = wrap_degrees(estimated_az - azimuth_deg)
    assert abs(signed_error) <= MAX_SIGNED_AZIMUTH_ERROR_DEG, (azimuth_deg, elevation_deg, estimated_az)
    assert abs(estimated_el - elevation_deg) <= MAX_ELEVATION_ERROR_DEG, (azimuth_deg, elevation_deg, estimated_el)


@pytest.mark.parametrize("elevation_deg", RING_ELEVATIONS_DEG)
def test_linear_atob_plane_wave_ring_signed_error(elevation_deg: float) -> None:
    for azimuth_deg in RING_AZIMUTHS_DEG:
        channels = render_source_on_tetra(azimuth_deg, elevation_deg, sample_rate_hz=SAMPLE_RATE_HZ)
        _assert_bearing(atob_foa(channels, SAMPLE_RATE_HZ, block_size=1024), azimuth_deg, elevation_deg)


@pytest.mark.parametrize("profile", ["linear_v1", "parametric_v2"])
def test_encoder_profiles_near_field_ring_signed_error(profile: str) -> None:
    for azimuth_deg in (-180, -90, 0, 45, 90, 135):
        channels = render_source_on_tetra(
            azimuth_deg, 0.0, sample_rate_hz=SAMPLE_RATE_HZ, distance_m=1.0, band_hz=NEAR_FIELD_BAND_HZ
        )
        _assert_bearing(encode_ambisonics(channels, SAMPLE_RATE_HZ, profile=profile), azimuth_deg, 0.0)


def test_straight_up_source_reads_as_zenith() -> None:
    channels = render_source_on_tetra(0.0, 90.0, sample_rate_hz=SAMPLE_RATE_HZ)
    _, elevation = _bearing_deg(atob_foa(channels, SAMPLE_RATE_HZ, block_size=1024))
    assert elevation >= 90.0 - MAX_ELEVATION_ERROR_DEG


def test_front_plane_wave_has_sn3d_w_level_matching_x() -> None:
    channels = render_source_on_tetra(0.0, 0.0, sample_rate_hz=SAMPLE_RATE_HZ, band_hz=(150.0, 1500.0))
    bed = atob_foa(channels, SAMPLE_RATE_HZ, block_size=1024)[:, STABLE_MARGIN_SAMPLES:-STABLE_MARGIN_SAMPLES]
    x_to_w = float(np.std(bed[ACN_X]) / np.std(bed[ACN_W]))
    # FuMa W would make this ~1.41; SN3D gives ~1 below the alias region.
    assert 0.85 <= x_to_w <= 1.1
