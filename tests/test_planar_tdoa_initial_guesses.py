"""Fixed-height (2D) TDOA solve: mixed-clock convergence and the node-position term.

Mixed clocks: a compact array on one clock plus a point node on NTP. The
cross-node pair weighs ~1e-5 of an intra-array pair, and before the fix the
solve returned its start point unmoved (scipy's absolute gtol was met there
with residuals in seconds), so exact TDOAs for a source 100 m out came back
20-110 m off, near the network centroid.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.pair_timing_uncertainty import inverse_variance_pair_weight
from minimappr.core.planar_tdoa_initial_guesses import linearised_planar_initial_guess
from minimappr.core.planar_tdoa_solve import PlanarTdoaMeasurements, solve_planar_tdoa
from minimappr.core.range_projection import RANGE_REFINED

SOUND_SPEED_MPS = 343.0
SAMPLE_RATE_HZ = 16_000
INTERPOLATION_FACTOR = 4
REFERENCE_TIME_STD_S = 1.0 / (SAMPLE_RATE_HZ * INTERPOLATION_FACTOR)
ARRAY_SENSORS_M = {
    "array:ch0": np.asarray([0.0, 0.0, 0.0]),
    "array:ch1": np.asarray([0.2, 0.0, 0.0]),
    "array:ch2": np.asarray([0.0, 0.2, 0.0]),
    "array:ch3": np.asarray([0.2, 0.2, 0.0]),
}
SENSOR_NODE_IDS = {**{sensor_id: "array" for sensor_id in ARRAY_SENSORS_M}, "point": "point"}


def _measurements(
    sensor_positions: dict[str, np.ndarray],
    source_m: np.ndarray,
    timing_uncertainty_s: dict[str, float],
    tdoa_noise_s: dict[str, float] | None = None,
) -> PlanarTdoaMeasurements:
    measurements = PlanarTdoaMeasurements(reference_sensor="array:ch0")
    reference_distance_m = float(np.linalg.norm(source_m - sensor_positions["array:ch0"]))
    for sensor_id in sorted(sensor_positions):
        if sensor_id == "array:ch0":
            continue
        uncertainty_s = timing_uncertainty_s.get(sensor_id, 0.0)
        measurements.tdoa_seconds[sensor_id] = (
            float(np.linalg.norm(source_m - sensor_positions[sensor_id])) - reference_distance_m
        ) / SOUND_SPEED_MPS + (tdoa_noise_s or {}).get(sensor_id, 0.0)
        weight = inverse_variance_pair_weight(
            measurement_quality=1.0,
            timing_uncertainty_seconds=uncertainty_s,
            reference_time_std_seconds=REFERENCE_TIME_STD_S,
        )
        measurements.pair_weights[sensor_id] = math.sqrt(weight)
        measurements.pair_timing_uncertainty_seconds[sensor_id] = uncertainty_s
        measurements.pair_qualities.append(0.8)
    return measurements


def _solve(sensor_positions, measurements, **kwargs):
    return solve_planar_tdoa(
        sensor_positions=sensor_positions,
        sensor_ids=sorted(sensor_positions),
        measurements=measurements,
        sound_speed_mps=SOUND_SPEED_MPS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        interpolation_factor=INTERPOLATION_FACTOR,
        fixed_z_m=0.0,
        **kwargs,
    )


@pytest.mark.parametrize("ntp_timing_uncertainty_s", [1.0e-4, 1.0e-3, 5.0e-3, 2.0e-2])
@pytest.mark.parametrize(
    ("point_node_m", "source_m"),
    [
        ((100.0, 0.0), (40.0, 30.0)),
        ((100.0, 0.0), (-60.0, 80.0)),
        ((0.0, 150.0), (20.0, -90.0)),
        ((0.0, 150.0), (-60.0, 80.0)),
    ],
)
def test_mixed_clock_solve_does_not_stall_at_the_centroid(ntp_timing_uncertainty_s, point_node_m, source_m) -> None:
    sensor_positions = {**ARRAY_SENSORS_M, "point": np.asarray([*point_node_m, 0.0])}
    source = np.asarray([*source_m, 0.0])
    measurements = _measurements(sensor_positions, source, {"point": ntp_timing_uncertainty_s})
    result = _solve(sensor_positions, measurements)
    assert result.range_projection_mode == RANGE_REFINED
    # Exact TDOAs: anything but the source is the optimiser stopping early
    # (was 6-113 m off).
    assert np.linalg.norm(np.asarray(result.position_m[:2]) - source[:2]) < 0.05


def test_linearised_guess_is_exact_for_noise_free_tdoas() -> None:
    sensor_positions = {**ARRAY_SENSORS_M, "point": np.asarray([100.0, 0.0, 0.0])}
    source = np.asarray([-60.0, 80.0, 0.0])
    measurements = _measurements(sensor_positions, source, {"point": 5.0e-3})
    guess = linearised_planar_initial_guess(
        sensor_positions=sensor_positions,
        reference_sensor=measurements.reference_sensor,
        tdoa_seconds=measurements.tdoa_seconds,
        pair_weights=measurements.pair_weights,
        sound_speed_mps=SOUND_SPEED_MPS,
        fixed_z_m=0.0,
    )
    assert guess is not None
    np.testing.assert_allclose(guess, source[:2], atol=1.0e-6)


def test_linearised_guess_needs_three_pairs() -> None:
    assert (
        linearised_planar_initial_guess(
            sensor_positions=ARRAY_SENSORS_M,
            reference_sensor="array:ch0",
            tdoa_seconds={"array:ch1": 0.0, "array:ch2": 0.0},
            pair_weights={},
            sound_speed_mps=SOUND_SPEED_MPS,
            fixed_z_m=0.0,
        )
        is None
    )


def test_three_point_nodes_noise_free_fix_is_exact() -> None:
    # Same-clock spread layout: the centroid start already converged; the
    # rescaled optimiser must keep that exact.
    sensor_positions = {
        "array:ch0": np.asarray([0.0, 0.0, 0.0]),
        "b": np.asarray([60.0, 5.0, 0.0]),
        "c": np.asarray([20.0, 70.0, 0.0]),
    }
    source = np.asarray([35.0, 25.0, 0.0])
    result = _solve(sensor_positions, _measurements(sensor_positions, source, {}))
    assert np.linalg.norm(np.asarray(result.position_m[:2]) - source[:2]) < 1.0e-3


SPREAD_SENSORS_M = {
    "array:ch0": np.asarray([0.0, 0.0, 0.0]),
    "b": np.asarray([60.0, 5.0, 0.0]),
    "c": np.asarray([20.0, 70.0, 0.0]),
    "d": np.asarray([-30.0, 40.0, 0.0]),
}
SPREAD_NODE_IDS = {"array:ch0": "a", "b": "b", "c": "c", "d": "d"}


def test_node_position_term_matches_monte_carlo_placement_error() -> None:
    position_std_m = 2.0
    source = np.asarray([25.0, 30.0, 0.0])
    uncertainty = NodePositionUncertainty(
        sensor_node_ids=SPREAD_NODE_IDS, node_position_std_m={"b": position_std_m, "c": position_std_m}
    )
    exact = _measurements(SPREAD_SENSORS_M, source, {})
    without_term = _solve(SPREAD_SENSORS_M, exact)
    with_term = _solve(SPREAD_SENSORS_M, exact, node_position_uncertainty=uncertainty)
    np.testing.assert_allclose(with_term.position_m, without_term.position_m)
    added_m2 = np.asarray(with_term.position_covariance_m2) - np.asarray(without_term.position_covariance_m2)
    assert np.allclose(added_m2[2], 0.0) and np.allclose(added_m2[:, 2], 0.0)

    # Solve with the true TDOAs but each stated node position displaced by
    # d ~ N(0, sigma^2 I): the fix spread is what the term predicts.
    rng = np.random.default_rng(5)
    fixes = []
    for _ in range(400):
        stated = dict(SPREAD_SENSORS_M)
        for sensor_id in ("b", "c"):
            stated[sensor_id] = SPREAD_SENSORS_M[sensor_id] + rng.normal(0.0, position_std_m, 3)
        fixes.append(_solve(stated, exact).position_m[:2])
    empirical_m2 = np.cov(np.asarray(fixes).T)
    predicted_m2 = added_m2[:2, :2]
    np.testing.assert_allclose(np.trace(empirical_m2), np.trace(predicted_m2), rtol=0.2)
    np.testing.assert_allclose(np.linalg.eigvalsh(empirical_m2), np.linalg.eigvalsh(predicted_m2), rtol=0.3)


def test_node_without_stated_accuracy_adds_nothing() -> None:
    source = np.asarray([25.0, 30.0, 0.0])
    exact = _measurements(SPREAD_SENSORS_M, source, {})
    baseline = _solve(SPREAD_SENSORS_M, exact)
    unstated = _solve(
        SPREAD_SENSORS_M,
        exact,
        node_position_uncertainty=NodePositionUncertainty(sensor_node_ids=SPREAD_NODE_IDS, node_position_std_m={"z": 3.0}),
    )
    np.testing.assert_array_equal(np.asarray(unstated.position_covariance_m2), np.asarray(baseline.position_covariance_m2))


def test_dispatcher_localize_2d_forwards_node_position_std() -> None:
    from minimappr.config import Settings
    from minimappr.core.localization_dispatch import build_localizer_from_settings

    rng = np.random.default_rng(9)
    sample_rate_hz = 16_000
    source = np.asarray([25.0, 30.0, 0.0])
    call = rng.normal(0.0, 1.0, int(0.3 * sample_rate_hz))
    padded = np.concatenate([np.zeros(sample_rate_hz // 2), call, np.zeros(sample_rate_hz // 2)])
    spectrum = np.fft.rfft(padded)
    frequencies_hz = np.fft.rfftfreq(padded.size, 1.0 / sample_rate_hz)
    windows = {
        sensor_id: np.fft.irfft(
            spectrum * np.exp(-2j * np.pi * frequencies_hz * float(np.linalg.norm(source - position)) / SOUND_SPEED_MPS),
            n=padded.size,
        )
        for sensor_id, position in SPREAD_SENSORS_M.items()
    }
    dispatcher = build_localizer_from_settings(Settings())
    common = dict(
        sensor_positions=SPREAD_SENSORS_M, sensor_windows=windows, sample_rate_hz=sample_rate_hz,
        temperature_c=20.0, humidity_fraction=0.5, fixed_z_m=0.0, sensor_node_ids=SPREAD_NODE_IDS,
    )
    without_term = dispatcher.localize_2d(**common)
    with_term = dispatcher.localize_2d(**common, node_position_std_m={"b": 2.0, "c": 2.0})
    assert np.trace(np.asarray(with_term.position_covariance_m2)) > np.trace(
        np.asarray(without_term.position_covariance_m2)
    ) + 1.0


def _fake_run(*, success: bool, status: int, cost: float, x=(1.0, 2.0)):
    from scipy.optimize import OptimizeResult

    return OptimizeResult(success=success, status=status, cost=cost, x=np.asarray(x, dtype=np.float64))


CONVERGED = {"success": True, "status": 1}
OUT_OF_EVALUATIONS = {"success": False, "status": 0}
FAILED = {"success": False, "status": -1}


def _pick(centroid_run, other_runs, *, centroid_good_enough: bool):
    from minimappr.core.planar_tdoa_initial_guesses import best_of_starts

    runs = iter([centroid_run, *other_runs])
    calls: list[np.ndarray] = []

    def run_from(start):
        calls.append(start)
        return next(runs)

    picked = best_of_starts(
        run_from=run_from,
        centroid_xy=np.zeros(2),
        other_starts=[np.ones(2) * (index + 1) for index in range(len(other_runs))],
        centroid_run_is_good_enough=lambda _result: centroid_good_enough,
    )
    return picked, len(calls)


def test_out_of_evaluation_run_never_displaces_a_converged_centroid() -> None:
    # Review defect: a lower-cost run that ran out of evaluations used to win,
    # and the caller then raised "did not converge" on a reportable solve.
    centroid = _fake_run(**CONVERGED, cost=1.0)
    picked, _ = _pick(centroid, [_fake_run(**OUT_OF_EVALUATIONS, cost=0.5)], centroid_good_enough=False)
    assert picked is centroid


def test_converged_lower_cost_start_replaces_a_poor_centroid_fit() -> None:
    better = _fake_run(**CONVERGED, cost=0.5)
    picked, _ = _pick(_fake_run(**CONVERGED, cost=1.0), [better], centroid_good_enough=False)
    assert picked is better


def test_good_centroid_fit_skips_the_extra_starts() -> None:
    centroid = _fake_run(**CONVERGED, cost=1.0)
    picked, call_count = _pick(centroid, [_fake_run(**CONVERGED, cost=0.1)], centroid_good_enough=True)
    assert picked is centroid and call_count == 1


def test_centroid_out_of_evaluations_is_left_to_the_far_field_model() -> None:
    centroid = _fake_run(**OUT_OF_EVALUATIONS, cost=1.0)
    picked, call_count = _pick(centroid, [_fake_run(**CONVERGED, cost=0.1)], centroid_good_enough=False)
    assert picked is centroid and call_count == 1


def test_failed_centroid_takes_the_best_usable_start_converged_first() -> None:
    converged = _fake_run(**CONVERGED, cost=2.0)
    picked, _ = _pick(
        _fake_run(**FAILED, cost=0.1),
        [_fake_run(**OUT_OF_EVALUATIONS, cost=0.5), converged],
        centroid_good_enough=False,
    )
    assert picked is converged
