"""One wrong pair delay must not set the position (``core/tdoa_outlier_loss.py``)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.cartesian_tdoa import solve_cartesian_tdoa
from minimappr.core.height_constrained_ingest import gcc_phat_engine
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.tdoa_measurements import PairTdoaMeasurement, solve_reference_tdoas
from minimappr.core.tdoa_outlier_loss import DEFAULT_TDOA_OUTLIER_SCALE_SECONDS

SOUND_SPEED_MPS = 343.0
NODES_M = {
    "n0": np.array([0.0, 0.0, 1.5]),
    "n1": np.array([90.0, 5.0, 4.0]),
    "n2": np.array([80.0, 95.0, 2.0]),
    "n3": np.array([-5.0, 85.0, 5.0]),
    "n4": np.array([40.0, -60.0, 3.0]),
    "n5": np.array([45.0, 150.0, 1.5]),
}
SOURCE_M = np.array([55.0, 40.0, 8.0])
WRONG_PEAK_ERROR_S = 0.06


def solve(outlier_scale: dict[str, float], wrong_pair: tuple[str, str] | None = ("n1", "n3")):
    measurements = [
        PairTdoaMeasurement(
            sensor_a=a,
            sensor_b=b,
            tdoa_seconds=float(np.linalg.norm(SOURCE_M - NODES_M[a]) - np.linalg.norm(SOURCE_M - NODES_M[b])) / SOUND_SPEED_MPS
            + (WRONG_PEAK_ERROR_S if (a, b) == wrong_pair else 0.0),
            correlation_peak=0.8,
            weight=0.8,
        )
        for a, b in itertools.combinations(sorted(NODES_M), 2)
    ]
    reference = "n0"
    return solve_cartesian_tdoa(
        sensor_positions=NODES_M,
        measurements=measurements,
        sound_speed_mps=SOUND_SPEED_MPS,
        sample_rate_hz=48_000,
        interpolation_factor=4,
        reference_sensor=reference,
        reference_tdoa_s=solve_reference_tdoas(
            measurements=measurements, sensor_ids=sorted(NODES_M), reference_sensor=reference
        ),
        sensor_node_ids={sensor_id: sensor_id for sensor_id in NODES_M},
        **outlier_scale,
    )


def horizontal_error_m(solved) -> float:
    return float(np.linalg.norm((solved.position_m - SOURCE_M)[:2]))


def test_one_wrong_pair_delay_does_not_move_the_fix() -> None:
    assert horizontal_error_m(solve({})) < 0.5


def test_a_scale_of_zero_is_plain_least_squares() -> None:
    """The behaviour before the setting: a 1 s loss scale never limited anything."""
    assert horizontal_error_m(solve({"tdoa_outlier_scale_seconds": 0.0})) > 2.0


def test_the_rejected_pair_still_widens_the_stated_region() -> None:
    clean, limited = solve({}, wrong_pair=None), solve({})
    assert np.trace(limited.covariance_m2[:2, :2]) > 10.0 * np.trace(clean.covariance_m2[:2, :2])


def test_clean_delays_solve_as_before() -> None:
    limited, plain = solve({}, wrong_pair=None), solve({"tdoa_outlier_scale_seconds": 0.0}, wrong_pair=None)
    np.testing.assert_allclose(limited.position_m, plain.position_m, atol=1.0e-3)


def test_the_setting_reaches_the_localizer() -> None:
    assert Settings().localization_tdoa_outlier_scale_seconds == DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
    localizer = gcc_phat_engine(build_localizer_from_settings(Settings(localization_tdoa_outlier_scale_seconds=2.0e-4)))
    assert localizer.tdoa_outlier_scale_seconds == 2.0e-4


@pytest.mark.parametrize("value", [-1.0e-6, float("nan"), float("inf")])
def test_a_scale_that_is_no_time_is_refused(value: float) -> None:
    with pytest.raises(ValueError, match="localization_tdoa_outlier_scale_seconds"):
        Settings(localization_tdoa_outlier_scale_seconds=value)
