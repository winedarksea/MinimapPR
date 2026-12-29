"""Sessions whose arrivals only just agree, unmeasured heights, and phones the merge leaves out."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.calibration.phone_alignment.clock_position_solve import ContradictoryArrivalsError
from minimappr.calibration.phone_alignment.merged_bundle_writer import _sweep_events
from tests.test_phone_alignment_solver import CONFIG, PHONES, RATE, TETRAS, World

NOMINAL_S = 40.0


def _doubtful_solutions(seed_count: int, **world_arguments):
    """Accepted sessions whose arrivals fit worse than 19 in 20 undisturbed ones."""
    for seed in range(seed_count):
        world = World(seed, tetras=tuple(TETRAS), phones=tuple(PHONES), **world_arguments)
        try:
            solution = world.solve()
        except ContradictoryArrivalsError:
            continue
        if not solution.dropped_paths and solution.contradiction_probability < CONFIG.doubtful_probability:
            yield world, solution


def test_a_doubtful_session_checks_no_clock_and_states_what_a_mistake_could_do() -> None:
    scores = []
    for world, solution in _doubtful_solutions(120, extra_path_m={("phone-a", "tetra-1"): 0.35}):
        for phone_id, phone in solution.phones.items():
            assert not phone.clock_is_checked
            scores.append(abs(world.clock_error_s(solution, phone_id)) / phone.clock.std_at_sample(NOMINAL_S * RATE, 0))
    assert len(scores) >= 30
    assert np.mean(np.asarray(scores) <= 1.96) >= 0.95


def test_a_doubtful_session_does_not_vouch_for_the_tape() -> None:
    scores = []
    for world, solution in _doubtful_solutions(120, phone_shift_m={"phone-b": (0.3, 0.0, 0.0)}):
        phone = solution.phones["phone-b"]
        error_m = phone.position_m[:2] - world.true_place["phone-b"][:2]
        scores.append(float(np.max(np.abs(error_m))) / phone.position_std_m)
    assert len(scores) >= 10
    assert np.mean(np.asarray(scores) <= 1.96) >= 0.9


def test_an_unmeasured_height_is_stated() -> None:
    world = World(4, tetras=tuple(TETRAS), phones=tuple(PHONES))
    priors = dict(world.priors.phones)
    priors["phone-c"] = dataclasses.replace(priors["phone-c"], std_m=np.asarray([0.05, 0.05, 5.0]))
    world.priors = dataclasses.replace(world.priors, phones=priors)
    phone = world.solve().phones["phone-c"]
    assert phone.position_std_any_axis_m > 5.0 * phone.position_std_m
    assert any(text.startswith("height") for text in phone.undetermined) == (
        phone.position_std_any_axis_m > CONFIG.maximum_determined_position_std_m
    )


def _one_sweep_alignment(source: str) -> SimpleNamespace:
    solution = SimpleNamespace(position_m=np.asarray([1.0, 2.0, -0.5]), position_std_m=0.2, position_std_any_axis_m=4.9)
    phone = SimpleNamespace(
        placement=SimpleNamespace(source=source, position_m=np.asarray([1.0, 2.3, -0.5]), std_m=np.full(3, 0.05)),
        run=SimpleNamespace(sweep=SimpleNamespace(duration_s=0.2)),
    )
    prior = SimpleNamespace(speaker_offset_m=np.zeros(3), speaker_offset_std_m=np.zeros(3))
    return SimpleNamespace(
        reference_time_ns=0,
        phones={"phone-a": phone},
        priors=SimpleNamespace(phones={"phone-a": prior}),
        solution=SimpleNamespace(
            phones={"phone-a": solution}, play_time_s={("phone-a", 0): 1.0}, play_time_std_s={("phone-a", 0): 1e-4}
        ),
    )


def _truth_std_m(source: str) -> float:
    (event,) = _sweep_events(_one_sweep_alignment(source), {"phone-a"}, (0, 10_000_000_000), False)
    return event["geometry"]["position_std_m"]


def test_the_truth_accuracy_of_a_sweep_counts_its_height_and_a_doubted_tape() -> None:
    assert _truth_std_m("gnss") == 4.9
    # The sweeps put this phone 0.3 m from where the tape does: one of the two is wrong.
    assert _truth_std_m("taped") == pytest.approx(0.3)


def test_a_phone_left_out_of_the_bundle_leaves_no_truth_behind() -> None:
    assert _sweep_events(_one_sweep_alignment("taped"), set(), (0, 10_000_000_000), False) == []
