"""Network curvature guard (plan 2.5, ``localization_network_curvature_guard_enabled``).

Rust mirror: ``minimappr-core/src/tdoa_solver/network_curvature_guard_tests.rs``.
"""

from __future__ import annotations

import pytest
import numpy as np

from minimappr.config import Settings
from minimappr.core.cartesian_tdoa import solve_cartesian_tdoa
from minimappr.core.far_field_model_selection import network_curvature_evidence_chi_square
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.range_projection import RANGE_REFINED, range_mode_is_unobservable
from minimappr.core.tdoa_measurements import PairTdoaMeasurement, solve_reference_tdoas
from tests.tdoa_solver_parity_cases import INTERPOLATION_FACTOR, SAMPLE_RATE_HZ, SOUND_SPEED_MPS, _cartesian_case, _tetra

pytestmark = pytest.mark.parity


def _three_tetras() -> dict[str, list[float]]:
    return dict(_tetra("a", (0.0, 0.0, 1.5)), **_tetra("b", (10.0, 0.0, 1.2)), **_tetra("c", (3.0, 9.0, 1.8)))


def _solve_mode(source_m: tuple[float, float, float], guard_enabled: bool) -> str:
    one_sample_s = 1.0 / (SAMPLE_RATE_HZ * INTERPOLATION_FACTOR)
    case = _cartesian_case(sensor_positions=_three_tetras(), source_m=source_m, noise_std_s=0.5 * one_sample_s, seed=7)
    measurements = [PairTdoaMeasurement(**measurement) for measurement in case["measurements"]]
    solve = solve_cartesian_tdoa(
        sensor_positions={key: np.asarray(value) for key, value in case["sensor_positions"].items()},
        measurements=measurements,
        sound_speed_mps=SOUND_SPEED_MPS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        interpolation_factor=INTERPOLATION_FACTOR,
        reference_sensor=case["reference_sensor"],
        reference_tdoa_s=solve_reference_tdoas(
            measurements=measurements, sensor_ids=sorted(case["sensor_positions"]), reference_sensor=case["reference_sensor"]
        ),
        radial_refinement_enabled=True,
        sensor_node_ids=case["sensor_node_ids"],
        network_curvature_guard_enabled=guard_enabled,
    )
    return solve.range_projection_mode


def test_guard_demotes_a_kilometre_source_only_when_enabled() -> None:
    assert _solve_mode((3000.0, 1500.0, 200.0), guard_enabled=False) == RANGE_REFINED
    assert range_mode_is_unobservable(_solve_mode((3000.0, 1500.0, 200.0), guard_enabled=True))


def test_guard_keeps_a_source_with_real_curvature() -> None:
    assert _solve_mode((40.0, 25.0, 8.0), guard_enabled=True) == RANGE_REFINED


def test_cross_node_pairs_of_one_node_pair_count_once() -> None:
    # One intra-node pair (gain 1) and four a-b pairs (gain 4 each, counted once).
    evidence = network_curvature_evidence_chi_square(
        near_weighted_residual_s=np.zeros(5),
        far_weighted_residual_s=np.asarray([1.0, 2.0, 2.0, 2.0, 2.0]),
        pair_weights=np.ones(5),
        pair_node_keys=[None, ("a", "b"), ("a", "b"), ("a", "b"), ("a", "b")],
        reference_time_std_s=1.0,
        timing_floor_s=0.0,
    )
    assert evidence == 5.0


def test_setting_reaches_the_localization_engine_default_off() -> None:
    assert Settings().localization_network_curvature_guard_enabled is False
    engine = build_localizer_from_settings(Settings(localization_network_curvature_guard_enabled=True))
    assert engine.algorithms["gcc_phat"].network_curvature_guard_enabled is True
