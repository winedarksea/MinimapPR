"""One wrong pair delay must not set the position (``core/tdoa_outlier_refit.py``)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core import cartesian_tdoa
from minimappr.core.cartesian_tdoa import solve_cartesian_tdoa
from minimappr.core.height_constrained_ingest import gcc_phat_engine
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.tdoa_measurements import PairTdoaMeasurement, solve_reference_tdoas
from minimappr.core.tdoa_outlier_refit import (
    DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION,
    DEFAULT_TDOA_OUTLIER_SCALE_SECONDS,
    refit_without_outlier_pairs,
)
from tests.outlier_error_scenes import OutlierSceneSpec, draw_outlier_scene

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
# Stated, because the default is off.
OUTLIER_SCALE_SECONDS = 1.0e-4


def solve(
    settings: dict[str, object],
    wrong_pair: tuple[str, str] | None = ("n1", "n3"),
    absent_pair: tuple[str, str] | None = None,
):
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
        if (a, b) != absent_pair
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
        **{"tdoa_outlier_scale_seconds": OUTLIER_SCALE_SECONDS, **settings},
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


def test_a_pair_left_out_does_not_count_as_information() -> None:
    """Counting it states a region smaller than the pairs left can support."""
    left_out, never_heard = solve({}), solve({}, wrong_pair=None, absent_pair=("n1", "n3"))
    assert left_out.gdop == pytest.approx(never_heard.gdop, rel=1.0e-6)


def test_a_pair_left_out_does_not_shape_the_node_position_term() -> None:
    """That term is the nodes' position errors through the pairs of the fix."""
    uncertainty = NodePositionUncertainty({node: node for node in NODES_M}, dict.fromkeys(NODES_M, 1.5))

    def term_m2(**pairs) -> np.ndarray:
        # The mirror term also takes the node errors, and grows with the residual of every pair.
        without = {"plane_mirror_covariance_enabled": False}
        return solve({"node_position_uncertainty": uncertainty, **without}, **pairs).covariance_m2 - solve(without, **pairs).covariance_m2

    left_out, never_heard = term_m2(), term_m2(wrong_pair=None, absent_pair=("n1", "n3"))
    np.testing.assert_allclose(left_out, never_heard, rtol=1.0e-3, atol=1.0e-3)


def test_a_pair_left_out_reaches_no_supplementary_term(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither as a row nor through the reference delays, which the wrong pair shifts."""
    seen: list[dict] = []
    monkeypatch.setattr(cartesian_tdoa, "cartesian_supplementary_covariance_m2", lambda **inputs: seen.append(inputs))
    solve({})
    solve({}, wrong_pair=None, absent_pair=("n1", "n3"))
    left_out, never_heard = seen
    assert left_out["measurements"] == never_heard["measurements"]
    assert left_out["reference_tdoa_s"] == pytest.approx(never_heard["reference_tdoa_s"], abs=1.0e-9)


def test_clean_delays_solve_as_before() -> None:
    limited, plain = solve({}, wrong_pair=None), solve({"tdoa_outlier_scale_seconds": 0.0}, wrong_pair=None)
    np.testing.assert_allclose(limited.position_m, plain.position_m, atol=1.0e-3)


def test_a_fix_is_not_left_to_three_nodes() -> None:
    """Every pair of n3 misses by more than its baseline allows. The three pairs left
    join three nodes, which give a curve of positions, not one: keep the limited fit."""
    nodes_m = {node: NODES_M[node] for node in ("n0", "n1", "n2", "n3")}
    error_s = {("n0", "n3"): 0.6, ("n1", "n3"): -0.7, ("n2", "n3"): 0.5}
    measurements = [
        PairTdoaMeasurement(
            sensor_a=a, sensor_b=b, correlation_peak=0.8, weight=0.8,
            tdoa_seconds=float(np.linalg.norm(SOURCE_M - nodes_m[a]) - np.linalg.norm(SOURCE_M - nodes_m[b])) / SOUND_SPEED_MPS
            + error_s.get((a, b), 0.0),
        )
        for a, b in itertools.combinations(sorted(nodes_m), 2)
    ]
    no_constraints = lambda position_m: np.zeros(0)  # noqa: E731
    refit = refit_without_outlier_pairs(
        least_squares_positions_m=[SOURCE_M], best_position_m=SOURCE_M, measurements=measurements, sensor_positions=nodes_m,
        sound_speed_mps=SOUND_SPEED_MPS, sample_time_std_s=1.0 / 192_000, outlier_scale_seconds=1.0e-4,
        sound_speed_uncertainty_fraction=0.01, node_position_uncertainty=None, constraint_residual_seconds=no_constraints,
    )
    assert refit is not None
    # All six rows still count, so the wrong pairs' rows are not zero.
    assert np.all(np.abs(refit.range_search_residual_seconds(refit.position_m)) > 0.0)


def test_the_refit_prefers_a_source_inside_the_range_envelope() -> None:
    """With the wrong pairs gone, a source hundreds of kilometres out fits a little
    better than the true one 20 m away. Taking it would throw away a good range fix."""
    scene = draw_outlier_scene(OutlierSceneSpec("5 points", 30, "holdover", "exact", wrong_peak_rate=0.15, seed=156))
    sensor_ids = sorted(scene.sensor_positions)

    def error_m(maximum_range_m: float | None) -> float:
        solved = solve_cartesian_tdoa(
            sensor_positions=scene.sensor_positions, measurements=scene.measurements, sound_speed_mps=SOUND_SPEED_MPS,
            sample_rate_hz=48_000, interpolation_factor=4, reference_sensor=sensor_ids[0],
            reference_tdoa_s=solve_reference_tdoas(
                measurements=scene.measurements, sensor_ids=sensor_ids, reference_sensor=sensor_ids[0]
            ),
            sensor_node_ids=scene.sensor_node_ids, far_field_max_range_m=maximum_range_m,
            tdoa_outlier_scale_seconds=OUTLIER_SCALE_SECONDS,
        )
        return float(np.linalg.norm((solved.position_m - scene.source_m)[:2]))

    assert error_m(None) > 1.0e4
    assert error_m(5_000.0) < 1.0


@pytest.mark.parametrize(
    ("true_sound_speed_mps", "node_shift_std_m"), [(SOUND_SPEED_MPS * 1.01, 0.0), (SOUND_SPEED_MPS, 1.5)]
)
def test_honest_errors_on_a_kilometre_site_change_nothing(true_sound_speed_mps: float, node_shift_std_m: float) -> None:
    """A wrong sound speed or node position makes every pair miss by milliseconds. The
    pairs still agree with each other, so limiting them only loses information."""
    nodes_m = {node: 7.0 * position_m for node, position_m in NODES_M.items()}
    rng = np.random.default_rng(3)
    arrival_s = {
        node: float(np.linalg.norm(position_m + node_shift_std_m * rng.standard_normal(3) - SOURCE_M)) / true_sound_speed_mps
        for node, position_m in nodes_m.items()
    }
    measurements = [
        PairTdoaMeasurement(sensor_a=a, sensor_b=b, tdoa_seconds=arrival_s[a] - arrival_s[b], correlation_peak=0.8, weight=0.8)
        for a, b in itertools.combinations(sorted(nodes_m), 2)
    ]

    def position_m(outlier_scale_seconds: float) -> np.ndarray:
        return solve_cartesian_tdoa(
            sensor_positions=nodes_m,
            measurements=measurements,
            sound_speed_mps=SOUND_SPEED_MPS,
            sample_rate_hz=48_000,
            interpolation_factor=4,
            reference_sensor="n0",
            reference_tdoa_s=solve_reference_tdoas(
                measurements=measurements, sensor_ids=sorted(nodes_m), reference_sensor="n0"
            ),
            sensor_node_ids={node: node for node in nodes_m},
            node_position_uncertainty=NodePositionUncertainty({node: node for node in nodes_m}, dict.fromkeys(nodes_m, node_shift_std_m)),
            tdoa_outlier_scale_seconds=outlier_scale_seconds,
        ).position_m

    np.testing.assert_array_equal(position_m(OUTLIER_SCALE_SECONDS), position_m(0.0))


def test_the_settings_reach_the_localizer() -> None:
    assert Settings().localization_sound_speed_uncertainty_fraction == DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION
    localizer = gcc_phat_engine(build_localizer_from_settings(Settings(localization_sound_speed_uncertainty_fraction=0.02)))
    assert localizer.sound_speed_uncertainty_fraction == 0.02
    assert Settings().localization_tdoa_outlier_scale_seconds == DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
    localizer = gcc_phat_engine(build_localizer_from_settings(Settings(localization_tdoa_outlier_scale_seconds=2.0e-4)))
    assert localizer.tdoa_outlier_scale_seconds == 2.0e-4


@pytest.mark.parametrize("value", [-1.0e-6, float("nan"), float("inf")])
@pytest.mark.parametrize("setting", [
    "localization_tdoa_outlier_scale_seconds", "localization_sound_speed_uncertainty_fraction",
    "localization_assumed_sound_speed_uncertainty_fraction",
])
def test_a_negative_or_endless_limit_is_refused(setting: str, value: float) -> None:
    with pytest.raises(ValueError, match=setting):
        Settings(**{setting: value})
