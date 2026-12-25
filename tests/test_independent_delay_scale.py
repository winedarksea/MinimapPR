"""The stated region counts independent microphones; the confidence and position do not."""

from __future__ import annotations

import math
from unittest import mock

import numpy as np
import pytest

from minimappr.core import cartesian_tdoa
from minimappr.core.independent_delay_scale import independent_delay_noise_scale
from minimappr.core.tdoa_measurements import PairTdoaMeasurement

SOUND_SPEED_MPS = 343.0


@pytest.mark.parametrize(
    ("sensor_count", "expected"),
    [(4, math.sqrt(3.0)), (5, 2.0), (6, math.sqrt(5.0 / 2.0)), (12, math.sqrt(11.0 / 8.0))],
)
def test_scale_counts_independent_delays_left_after_the_position(sensor_count: int, expected: float) -> None:
    assert independent_delay_noise_scale(sensor_count) == pytest.approx(expected)


def _solve_with_timing_noise():
    corners = [(0, 0, 0), (60, 0, 2), (0, 60, 4), (60, 60, 9), (30, 75, 15), (75, 30, 1)]
    positions = {f"s{index}": np.asarray(corner, dtype=float) for index, corner in enumerate(corners)}
    source = np.array([22.0, 31.0, 6.0])
    rng = np.random.default_rng(3)
    arrivals = {
        name: np.linalg.norm(source - position) / SOUND_SPEED_MPS + rng.normal(0.0, 4.0e-5)
        for name, position in positions.items()
    }
    names = sorted(positions)
    measurements = [
        PairTdoaMeasurement(a, b, arrivals[a] - arrivals[b], 0.9, 0.9)
        for index, a in enumerate(names)
        for b in names[index + 1 :]
    ]
    return cartesian_tdoa.solve_cartesian_tdoa(
        sensor_positions=positions,
        measurements=measurements,
        sound_speed_mps=SOUND_SPEED_MPS,
        sample_rate_hz=48_000,
        interpolation_factor=4,
        reference_sensor=names[0],
        reference_tdoa_s={name: arrivals[name] - arrivals[names[0]] for name in names},
    )


def test_only_the_stated_region_widens() -> None:
    solved = _solve_with_timing_noise()
    with mock.patch.object(cartesian_tdoa, "independent_delay_noise_scale", return_value=1.0):
        unscaled = _solve_with_timing_noise()
    np.testing.assert_array_equal(solved.position_m, unscaled.position_m)
    assert solved.confidence == unscaled.confidence
    assert solved.range_projection_mode == unscaled.range_projection_mode
    # Along the weakest axis the 5 cm position floor does not hide the factor.
    widest_variance, unscaled_variance = (
        np.linalg.eigvalsh(np.asarray(solve.covariance_m2))[-1] for solve in (solved, unscaled)
    )
    assert widest_variance / unscaled_variance == pytest.approx(independent_delay_noise_scale(6) ** 2, rel=0.05)
