"""The clock and position solve on simulated arrival times (no audio): honesty over many seeds.

Arrival times come from geometry written out here, not from the solver's model.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig
from minimappr.calibration.phone_alignment.arrival_table import SweepArrival
from minimappr.calibration.phone_alignment.clock_position_model import NodePrior, PhonePrior
from minimappr.calibration.phone_alignment.clock_position_solve import (
    ContradictoryArrivalsError,
    SessionPriors,
    UnconnectedSessionError,
    solve_session,
)

CONFIG = ClockSolveConfig()
SPEED = 344.0
SPEED_STD = 1.2
RATE = 48_000
TETRAS = {"tetra-1": (0.0, 0.0, 1.5), "tetra-2": (14.0, 3.0, 1.6)}
PHONES = {"phone-a": (6.0, 9.0, 1.2), "phone-b": (-8.0, 5.0, 1.0), "phone-c": (3.0, -12.0, 1.4)}
OWN_PATH = 0.15


class World:
    """One draw of everything the stated accuracies leave open."""

    def __init__(
        self,
        seed: int,
        *,
        tetras=("tetra-1",),
        phones=("phone-a",),
        tape_std_m: float = 0.05,
        node_std_m: float = 0.05,
        node_clock_std_s: float = 1e-6,
        phone_shift_m: dict | None = None,
        extra_path_m: dict | None = None,
        sweeps: int = 20,
        deaf_phones: bool = False,
    ) -> None:
        random = np.random.default_rng(seed)
        draw = random.normal
        speed, wind = SPEED + SPEED_STD * draw(), 1.5 * draw(size=2)
        place = {key: np.asarray(TETRAS[key]) + node_std_m * draw(size=3) for key in tetras}
        place |= {
            key: np.asarray(PHONES[key]) + tape_std_m * draw(size=3) + np.asarray((phone_shift_m or {}).get(key, (0, 0, 0)))
            for key in phones
        }
        speaker = {key: place[key] + OWN_PATH / np.sqrt(3.0) * draw(size=3) for key in phones}
        own_path = {key: OWN_PATH + 0.01 * draw() for key in phones}
        node_error = {key: node_clock_std_s * draw() for key in tetras}
        path_bias = {(p, r): CONFIG.path_bias_std_seconds * draw() for p in phones for r in place}
        # A phone's clock: true time -> its nominal seconds.
        start = {key: random.uniform(-3.0, 3.0) for key in phones}
        drift = {key: 50e-6 * random.choice([-1.0, 1.0]) for key in phones}
        self.true_time = {key: (lambda x, s=start[key], d=drift[key]: s + x * (1.0 + d)) for key in phones}
        self.true_place = place
        self.arrivals = []
        for slot, phone in enumerate(phones):
            for k in range(sweeps):
                play = 5.0 + 4.0 * k + 1.3 * slot
                for receiver, position in place.items():
                    if receiver == phone:
                        heard = play + own_path[phone] / speed
                    elif deaf_phones and receiver in phones:
                        continue
                    else:
                        path = position - speaker[phone]
                        distance = np.sqrt((path**2).sum())
                        heard = play + distance / (speed + wind @ path[:2] / distance) + path_bias[(phone, receiver)]
                        heard += (extra_path_m or {}).get((phone, receiver), 0.0) / speed
                    if receiver in phones:
                        stamp = (heard - start[receiver]) / (1.0 + drift[receiver])
                    else:
                        stamp = heard - node_error[receiver]
                    self.arrivals.append(SweepArrival(phone, k, receiver, stamp + 5e-6 * draw(), 5e-6))
        third = OWN_PATH / np.sqrt(3.0)
        self.priors = SessionPriors(
            {k: NodePrior(np.asarray(TETRAS[k]), np.full(3, node_std_m), node_clock_std_s) for k in tetras},
            {
                k: PhonePrior(np.asarray(PHONES[k]), np.full(3, tape_std_m), OWN_PATH, 0.01, np.zeros(3), np.full(3, third))
                for k in phones
            },
            SPEED,
            SPEED_STD,
        )
        self.rates = {key: RATE for key in phones}

    def solve(self):
        return solve_session(self.arrivals, self.priors, self.rates, CONFIG)

    def clock_error_s(self, solution, phone: str, nominal_s: float = 40.0) -> float:
        estimate = float(solution.phones[phone].clock.time_at_sample(nominal_s * RATE, 0))
        return estimate - self.true_time[phone](nominal_s)


@pytest.mark.parametrize(
    ("tetras", "phones"),
    [
        (("tetra-1",), ("phone-a",)),
        (("tetra-1", "tetra-2"), ("phone-a",)),
        (("tetra-1", "tetra-2"), ("phone-a", "phone-b", "phone-c")),
    ],
)
def test_clock_error_stays_inside_its_stated_uncertainty(tetras, phones) -> None:
    scores, probabilities, refused = [], [], 0
    for seed in range(200):
        world = World(seed, tetras=tetras, phones=phones)
        try:
            solution = world.solve()
        except ContradictoryArrivalsError:
            refused += 1
            continue
        if solution.contradiction_probability is not None:
            probabilities.append(solution.contradiction_probability)
        # One phone per seed: phones of a session share the air and node errors.
        phone = phones[seed % len(phones)]
        clock = solution.phones[phone].clock
        # The fit's own error: nothing is blocked or misplaced here, so no allowance for that.
        scores.append(world.clock_error_s(solution, phone) / clock.fitted_std_at_sample(40.0 * RATE, 0))
    scores = np.abs(scores)
    # Binomial 3-sigma bands for 200 draws around 68.3 % and 95 %.
    assert 0.58 <= np.mean(scores < 1.0) <= 0.78
    assert np.mean(scores < 1.96) >= 0.90
    # A consistent session is refused at the configured 1 in 1000: 0.2 expected here.
    assert refused <= 2
    if probabilities:
        # ...and that rate means what it says only if the probabilities are uniform.
        assert 0.44 <= np.mean(probabilities) <= 0.56
        assert 0.03 <= np.mean(np.asarray(probabilities) < 0.1) <= 0.17


def test_drift_is_recovered_even_when_the_offset_is_loose() -> None:
    solution = World(3).solve()
    phone = solution.phones["phone-a"]
    assert abs(abs(phone.rate_offset_ppm) - 50.0) < 0.2
    assert phone.rate_offset_std_ppm < 0.1


def test_one_phone_and_one_node_cannot_tell_distance_from_clock_offset() -> None:
    """Its clock is exactly as good as the taped distance."""
    good_tape, poor_tape = (World(5, tape_std_m=std).solve() for std in (0.02, 0.5))
    assert good_tape.phones["phone-a"].fitted_clock_std_s < 0.5e-3
    assert poor_tape.phones["phone-a"].fitted_clock_std_s == pytest.approx(0.5 / SPEED, rel=0.25)
    assert good_tape.contradiction_probability is None
    assert set(poor_tape.phones["phone-a"].prior_only_axes) == {"x", "y", "z"}


def test_a_phone_of_unknown_place_has_an_undetermined_clock() -> None:
    phone = World(6, tape_std_m=4.0).solve().phones["phone-a"]
    assert not phone.clock_is_determined
    assert not phone.position_is_determined
    assert any(text.startswith("clock offset") for text in phone.undetermined)


def test_more_phones_tighten_loosely_placed_ones() -> None:
    """Two-way sweeps measure phone distances, which one phone alone never can."""
    alone = World(7, tetras=("tetra-1", "tetra-2"), tape_std_m=0.5).solve()
    together = World(7, tetras=("tetra-1", "tetra-2"), phones=tuple(PHONES), tape_std_m=0.5).solve()
    assert together.phones["phone-a"].fitted_clock_std_s < 0.7 * alone.phones["phone-a"].fitted_clock_std_s


def test_a_misplaced_phone_is_a_contradiction() -> None:
    world = World(8, tetras=tuple(TETRAS), phones=tuple(PHONES), phone_shift_m={"phone-b": (2.0, -2.0, 0.0)})
    with pytest.raises(ContradictoryArrivalsError, match="contradictory arrivals"):
        world.solve()


def test_one_blocked_path_is_dropped_and_named() -> None:
    world = World(9, tetras=tuple(TETRAS), phones=tuple(PHONES), extra_path_m={("phone-a", "phone-c"): 3.0})
    solution = world.solve()
    assert solution.dropped_paths == (("phone-a", "phone-c"),)
    for phone in PHONES:
        assert abs(world.clock_error_s(solution, phone)) < 4.0 * solution.phones[phone].clock_std_s


def test_no_gps_timed_node_means_no_alignment() -> None:
    with pytest.raises(UnconnectedSessionError, match="GPS time"):
        World(10, node_clock_std_s=50e-3).solve()


def test_too_few_shared_sweeps_mean_no_alignment() -> None:
    with pytest.raises(UnconnectedSessionError):
        World(11, sweeps=2).solve()
