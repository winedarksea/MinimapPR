"""Order-3 object encoding along a trajectory."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minimappr.spatial_audio.ambisonic_convention import (
    ambisonic_encoding_gains,
    estimate_direction_from_first_order_intensity,
    unit_direction_from_azimuth_elevation,
)
from minimappr.spatial_audio.objects import (
    ObjectEncodingConfig,
    encode_mono_stem_along_trajectory,
)


def _direction(azimuth_deg: float, elevation_deg: float = 0.0) -> tuple[float, float, float]:
    vector = unit_direction_from_azimuth_elevation(math.radians(azimuth_deg), math.radians(elevation_deg))
    return tuple(float(v) for v in vector)


def test_static_object_matches_order_3_gains_exactly() -> None:
    mono = np.random.default_rng(1).standard_normal(1000).astype(np.float32)
    bed = encode_mono_stem_along_trajectory(mono, [(0, _direction(120.0, 25.0))])
    assert bed.shape == (16, 1000)
    expected = ambisonic_encoding_gains(math.radians(120.0), math.radians(25.0), 3)
    np.testing.assert_allclose(bed, (expected[:, np.newaxis] * mono).astype(np.float32), atol=1e-6)


def test_moving_object_follows_trajectory_with_continuous_gains() -> None:
    n = 48_000
    mono = np.ones(n, dtype=np.float32)
    waypoints = [(0, _direction(-90.0)), (n // 2, _direction(0.0)), (n - 1, _direction(90.0))]
    bed = encode_mono_stem_along_trajectory(mono, waypoints)
    for sample, expected_az in ((0, -90.0), (n // 4, -45.0), (n // 2, 0.0), (3 * n // 4, 45.0)):
        window = bed[:4, sample : sample + 64].astype(np.float64)
        direction = estimate_direction_from_first_order_intensity(window)
        assert math.degrees(math.atan2(direction[1], direction[0])) == pytest.approx(expected_az, abs=1.0)
    max_step = float(np.max(np.abs(np.diff(bed.astype(np.float64), axis=1))))
    assert max_step < 1e-3  # per-sample gain ramp, no block-edge zipper


def test_chunking_does_not_change_output() -> None:
    mono = np.random.default_rng(2).standard_normal(5000).astype(np.float32)
    waypoints = [(0, _direction(10.0)), (4000, _direction(170.0, 40.0))]
    small_chunks = ObjectEncodingConfig(gain_interpolation_block_samples=64, processing_chunk_blocks=3)
    one_chunk = ObjectEncodingConfig(gain_interpolation_block_samples=64, processing_chunk_blocks=10_000)
    np.testing.assert_array_equal(
        encode_mono_stem_along_trajectory(mono, waypoints, config=small_chunks),
        encode_mono_stem_along_trajectory(mono, waypoints, config=one_chunk),
    )


def test_invalid_trajectories_raise() -> None:
    mono = np.ones(10, dtype=np.float32)
    with pytest.raises(ValueError):
        encode_mono_stem_along_trajectory(mono, [])
    with pytest.raises(ValueError):
        encode_mono_stem_along_trajectory(mono, [(0, (0.0, 0.0, 0.0))])
    with pytest.raises(ValueError):
        encode_mono_stem_along_trajectory(mono, [(0, (1.0, 0.0, 0.0)), (5, (-1.0, 0.0, 0.0))])
