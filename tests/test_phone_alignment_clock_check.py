"""Clocks that nothing checks say so, and their stated error covers a blocked or misplaced phone."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from minimappr.calibration.phone_alignment.arrival_table import SweepArrival
from minimappr.calibration.phone_alignment.clock_position_model import NodePrior, PhonePrior
from minimappr.calibration.phone_alignment.clock_position_solve import (
    ContradictoryArrivalsError,
    SessionPriors,
    _build,
    scatter_parameter_count,
    solve_session,
)
from tests.test_phone_alignment_solver import CONFIG, OWN_PATH, RATE, SPEED, TETRAS, World

EXCESS_PATH_M = 0.5
ALL_PHONES = ("phone-a", "phone-b", "phone-c")
BOTH_TETRAS = ("tetra-1", "tetra-2")


def _scores(count: int, **world_arguments) -> np.ndarray:
    """|clock error| over its stated 1-sigma for the first phone, over the sessions that were not refused."""
    scores = []
    for seed in range(count):
        world = World(seed, **world_arguments)
        try:
            phone = world.solve().phones["phone-a"]
        except ContradictoryArrivalsError:
            continue
        nominal_s = 40.0
        stated_s = phone.clock.std_at_sample(nominal_s * RATE, 0)
        error_s = float(phone.clock.time_at_sample(nominal_s * RATE, 0)) - world.true_time["phone-a"](nominal_s)
        scores.append(abs(error_s) / stated_s)
    return np.asarray(scores)


@pytest.mark.parametrize("excess_path_m", [0.0, EXCESS_PATH_M])
def test_one_phone_with_one_tetra_states_an_honest_error_blocked_or_clear(excess_path_m: float) -> None:
    scores = _scores(60, extra_path_m={("phone-a", "tetra-1"): excess_path_m})
    assert len(scores) == 60  # nothing to contradict, so never refused
    assert np.mean(scores <= 1.0) >= (0.9 if excess_path_m == 0.0 else 0.4)
    assert np.mean(scores <= 1.96) >= 0.95


@pytest.mark.parametrize("shift_m", [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.35, 0.35, 0.0)])
def test_a_wrong_tape_two_tetras_do_not_notice_is_inside_the_stated_error(shift_m) -> None:
    """Two paths hold one unknown each; a moved phone shifts both, and only partly contradicts them."""
    scores = _scores(60, tetras=BOTH_TETRAS, phone_shift_m={"phone-a": shift_m})
    assert len(scores) >= 5
    assert np.mean(scores <= 1.96) >= 0.95


@pytest.mark.parametrize(
    ("tetras", "phones", "is_checked", "unnoticed"),
    [
        (("tetra-1",), ("phone-a",), False, "a blocked direct sound between phone-a and tetra-1"),
        (BOTH_TETRAS, ("phone-a",), False, "a wrong position of phone-a"),
        (("tetra-1",), ALL_PHONES[:2], False, "a wrong position of tetra-1"),
        (BOTH_TETRAS, ALL_PHONES[:2], True, None),
        (("tetra-1",), ALL_PHONES, True, None),
        (BOTH_TETRAS, ALL_PHONES, True, None),
    ],
)
def test_which_sessions_check_a_clock(tetras, phones, is_checked, unnoticed) -> None:
    for phone in World(1, tetras=tetras, phones=phones).solve().phones.values():
        assert phone.clock_is_checked == is_checked
        assert phone.clock_is_determined
        if is_checked:
            assert phone.clock_std_s == phone.fitted_clock_std_s
        else:
            assert unnoticed in phone.undetected_clock_error.causes
            assert phone.clock_std_s > 2.0 * phone.fitted_clock_std_s


def test_a_phone_on_one_path_is_unchecked_although_the_session_has_redundancy() -> None:
    world = World(2, tetras=BOTH_TETRAS, phones=ALL_PHONES)
    # phone-c is heard by tetra-1 only and hears nobody.
    world.arrivals = [
        item
        for item in world.arrivals
        if "phone-c" not in (item.emitter_id, item.receiver_id)
        or (item.emitter_id == "phone-c" and item.receiver_id in ("phone-c", "tetra-1"))
    ]
    solution = world.solve()
    assert solution.contradiction_probability is not None
    assert {phone_id: phone.clock_is_checked for phone_id, phone in solution.phones.items()} == {
        "phone-a": True, "phone-b": True, "phone-c": False,
    }
    # The sweeps played by that clock are no better than it is.
    assert solution.play_time_std_s[("phone-c", 3)] >= EXCESS_PATH_M / SPEED
    assert solution.play_time_std_s[("phone-a", 3)] < 0.3e-3


def test_the_scatter_count_is_the_number_of_independent_unknowns() -> None:
    for tetras, phones, broken_phone in ((("tetra-1",), ("phone-a",), None), (BOTH_TETRAS, ALL_PHONES, None), (BOTH_TETRAS, ALL_PHONES, "phone-b")):
        world = World(3, tetras=tetras, phones=phones)
        arrivals = [
            dataclasses.replace(item, segment=1) if item.receiver_id == broken_phone and item.time_s > 40.0 else item
            for item in world.arrivals
        ]
        model = _build(arrivals, world.priors, CONFIG)
        _, jacobian = model.residuals_and_jacobian(model._consistent_times(model.prior_mean))
        scaled = jacobian / np.maximum(np.linalg.norm(jacobian, axis=0), 1e-30)
        assert scatter_parameter_count(model) == np.linalg.matrix_rank(scaled, tol=1e-9)


def test_each_boot_of_a_node_has_its_own_clock_error() -> None:
    """The second boot is 150 us off and says so; it must not bend the first."""
    world = World(4, node_std_m=1e-4, tape_std_m=1e-4)
    halfway_s = 5.0 + 4.0 * 10 - 1.0
    world.arrivals = [
        dataclasses.replace(item, segment=1, time_s=item.time_s + 150e-6)
        if item.receiver_id == "tetra-1" and item.time_s > halfway_s
        else item
        for item in world.arrivals
    ]
    prior = world.priors.nodes["tetra-1"]
    world.priors.nodes["tetra-1"] = NodePrior(prior.position_m, prior.std_m, 150e-6, {0: 1e-6, 1: 150e-6})
    solution = world.solve()
    assert solution.noise_scale < 1.5  # a step taken for noise would raise it
    clock = solution.phones["phone-a"].clock
    for nominal_s in (10.0, 40.0, 75.0):
        error_s = float(clock.time_at_sample(nominal_s * RATE, 0)) - world.true_time["phone-a"](nominal_s)
        assert abs(error_s) < 4.0 * clock.fitted_std_at_sample(nominal_s * RATE, 0)


# First principles, no code of the tool or its simulator. Still air: c = 344 m/s.
# Wind blows from west to east at 5 m/s, so sound runs at 349 m/s eastwards and
# 339 m/s westwards over the ground: 100 m take 286.533 ms downwind (east),
# 294.985 ms upwind (west), 290.698 ms in still air.
DOWNWIND_100_M_S = 0.286533
UPWIND_100_M_S = 0.294985


def test_wind_carries_sound_and_phone_clocks_read_true_time() -> None:
    exact = np.full(3, 1e-4)
    priors = SessionPriors(
        {
            "east": NodePrior(np.asarray([100.0, 0.0, 1.0]), exact, 1e-6),
            "west": NodePrior(np.asarray([-100.0, 0.0, 1.0]), exact, 1e-6),
        },
        {"phone": PhonePrior(np.asarray([0.0, 0.0, 1.0]), exact, OWN_PATH, 1e-3, np.zeros(3), exact)},
        SPEED,
        0.01,
    )
    arrivals = []
    for k in range(10):
        # Played at true time 20 + 4k s; the phone's recording began at true time 12 s.
        play_s = 20.0 + 4.0 * k
        arrivals += [
            SweepArrival("phone", k, "phone", play_s - 12.0 + OWN_PATH / 344.0, 5e-6),
            SweepArrival("phone", k, "east", play_s + DOWNWIND_100_M_S, 5e-6),
            SweepArrival("phone", k, "west", play_s + UPWIND_100_M_S, 5e-6),
        ]
    loose_wind = dataclasses.replace(CONFIG, horizontal_wind_std_mps=10.0)
    solution = solve_session(arrivals, priors, {"phone": RATE}, loose_wind)

    assert solution.dropped_paths == ()
    assert solution.play_time_s[("phone", 0)] == pytest.approx(20.0, abs=60e-6)
    # Sample n of the recording is true time 12 s + n / rate.
    assert float(solution.phones["phone"].clock.time_at_sample(24.0 * RATE, 0)) == pytest.approx(36.0, abs=60e-6)
    model = _build(arrivals, priors, loose_wind)
    _, wind_east_mps, wind_north_mps = model.solve(model.prior_mean).values[model.block("air")]
    assert wind_east_mps == pytest.approx(5.0, abs=0.1)
    assert wind_north_mps == pytest.approx(0.0, abs=0.1)
    # The opposite sign would leave 8.5 ms unexplained.
    assert DOWNWIND_100_M_S < 100.0 / SPEED < UPWIND_100_M_S
