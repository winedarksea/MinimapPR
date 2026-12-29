"""Solves the session, tests it for contradictions and says what it could not determine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig
from minimappr.calibration.phone_alignment.arrival_table import SweepArrival
from minimappr.calibration.phone_alignment.clock_position_model import (
    PARTS_PER_MILLION,
    ClockPositionModel,
    LeastSquaresSolution,
    NodePrior,
    PhonePrior,
)
from minimappr.calibration.phone_alignment.undetected_clock_error import (
    UndetectedClockError,
    position_shift_by_mistake_m,
    undetected_clock_errors,
)

# Wide enough to free a path bias completely (30 km of path is never a reflection).
_UNCONSTRAINED_PATH_BIAS_STD_S = 100.0
# Positions known better than this cannot hide a second solution.
_SINGLE_START_POSITION_STD_M = 0.5
_ALTERNATIVE_START_SEED = 20261229
_RATE_PARAMETERS_PER_PHONE = 2


class ContradictoryArrivalsError(ValueError):
    pass


class UnconnectedSessionError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PhoneClock:
    """GPS-timeline seconds of a phone's capture samples, with the fit's uncertainty.

    ``time = x + offset[segment] + rate (x - ref) + change/2 (x - ref)^2`` with
    ``x = sample / nominal rate``.
    """

    sample_rate_hz: int
    reference_s: float
    offset_s_by_segment: Mapping[int, float]
    rate_offset: float
    rate_change_per_s: float
    # Per segment: covariance of (offset, rate, change), trusting every stated accuracy.
    covariance_by_segment: Mapping[int, NDArray[np.float64]]
    # Per segment nothing checks: what an unnoticed mistake could add.
    undetected_error_by_segment: Mapping[int, UndetectedClockError] = field(default_factory=dict)

    def time_at_sample(self, sample: NDArray[np.float64] | float, segment: int):
        nominal = np.asarray(sample, dtype=np.float64) / self.sample_rate_hz
        elapsed = nominal - self.reference_s
        return (
            nominal
            + self.offset_s_by_segment[segment]
            + self.rate_offset * elapsed
            + 0.5 * self.rate_change_per_s * elapsed**2
        )

    def undetected_std_s(self, segment: int) -> float:
        undetected = self.undetected_error_by_segment.get(segment)
        return 0.0 if undetected is None else undetected.std_s

    def std_at_sample(self, sample: float, segment: int) -> float:
        """The stated 1-sigma: the fit's, plus what nothing would have exposed."""
        return float(np.hypot(self.fitted_std_at_sample(sample, segment), self.undetected_std_s(segment)))

    def fitted_std_at_sample(self, sample: float, segment: int) -> float:
        elapsed = sample / self.sample_rate_hz - self.reference_s
        gradient = np.asarray([1.0, elapsed, 0.5 * elapsed**2])
        return float(np.sqrt(gradient @ self.covariance_by_segment[segment] @ gradient))


@dataclass(frozen=True, slots=True)
class PhoneSolution:
    node_id: str
    clock: PhoneClock
    clock_std_s: float  # worst over the stretch the sweeps cover
    fitted_clock_std_s: float  # the same without the allowance for undetected mistakes
    # The fit pins the clock, if the stated positions hold and the direct sound was heard.
    clock_is_determined: bool
    rate_offset_ppm: float
    rate_offset_std_ppm: float
    position_m: NDArray[np.float64]
    position_covariance_m2: NDArray[np.float64]
    position_is_determined: bool
    # Axes whose posterior is no better than the prior: the sound said nothing new.
    prior_only_axes: tuple[str, ...]
    undetermined: tuple[str, ...]

    @property
    def clock_is_checked(self) -> bool:
        """False: a single mistake could shift this clock and nothing would show it."""
        return not self.clock.undetected_error_by_segment

    @property
    def undetected_clock_error(self) -> UndetectedClockError | None:
        """The worst stretch's; None when every stretch is checked."""
        return max(self.clock.undetected_error_by_segment.values(), key=lambda item: item.std_s, default=None)

    @property
    def position_std_m(self) -> float:
        """Largest horizontal 1-sigma: one number must not hide a bad direction."""
        return float(np.sqrt(np.linalg.eigvalsh(self.position_covariance_m2[:2, :2])[-1]))

    @property
    def position_std_any_axis_m(self) -> float:
        """Largest 1-sigma with the height, which sweeps between phones at one level hardly measure."""
        return float(np.sqrt(np.diag(self.position_covariance_m2).max()))


@dataclass(frozen=True, slots=True)
class SessionSolution:
    phones: dict[str, PhoneSolution]
    play_time_s: dict[tuple[str, int], float]
    play_time_std_s: dict[tuple[str, int], float]
    node_positions_m: dict[str, NDArray[np.float64]]
    speed_of_sound_mps: float
    speed_of_sound_std_mps: float
    dropped_paths: tuple[tuple[str, str], ...]
    arrivals_used: tuple[SweepArrival, ...]
    contradiction_probability: float | None  # None: nothing to check against
    is_doubtful: bool  # accepted, but the arrivals agree only poorly
    noise_scale: float


@dataclass(frozen=True, slots=True)
class SessionPriors:
    nodes: Mapping[str, NodePrior]
    phones: Mapping[str, PhonePrior]
    speed_of_sound_mps: float
    speed_of_sound_std_mps: float


def connected_arrivals(
    arrivals: Sequence[SweepArrival], nodes: Mapping[str, NodePrior], config: ClockSolveConfig
) -> list[SweepArrival]:
    """Arrivals whose phone clock stretch is tied to a GPS-timed node by enough shared sweeps."""

    def clock_of(item: SweepArrival) -> tuple[str, str, int]:
        return ("node" if item.receiver_id in nodes else "phone", item.receiver_id, item.segment)

    remaining = list(arrivals)
    while True:
        receivers: dict[tuple[str, int], set[tuple]] = {}
        for item in remaining:
            receivers.setdefault((item.emitter_id, item.emission_index), set()).add(clock_of(item))
        shared: dict[tuple, dict[tuple, int]] = {}
        for clocks in receivers.values():
            for first in clocks:
                for second in clocks - {first}:
                    shared.setdefault(first, {}).setdefault(second, 0)
                    shared[first][second] += 1
        reached = {
            clock
            for clock in shared
            if clock[0] == "node"
            and nodes[clock[1]].segment_clock_std_s(clock[2]) <= config.maximum_reference_clock_std_seconds
        }
        frontier = list(reached)
        while frontier:
            current = frontier.pop()
            for other, count in shared.get(current, {}).items():
                if other not in reached and count >= config.minimum_shared_sweeps:
                    reached.add(other)
                    frontier.append(other)
        kept = [item for item in remaining if clock_of(item) in reached]
        # A sweep only one receiver heard ties nothing together.
        heard: dict[tuple[str, int], int] = {}
        for item in kept:
            heard[(item.emitter_id, item.emission_index)] = heard.get((item.emitter_id, item.emission_index), 0) + 1
        kept = [item for item in kept if heard[(item.emitter_id, item.emission_index)] >= 2]
        if len(kept) == len(remaining):
            return kept
        remaining = kept


def _build(arrivals: Sequence[SweepArrival], priors: SessionPriors, config: ClockSolveConfig, **options) -> ClockPositionModel:
    present = {item.receiver_id for item in arrivals} | {item.emitter_id for item in arrivals}
    return ClockPositionModel(
        arrivals,
        {key: value for key, value in priors.nodes.items() if key in present},
        {key: value for key, value in priors.phones.items() if key in present},
        priors.speed_of_sound_mps,
        priors.speed_of_sound_std_mps,
        config,
        **options,
    )


def _alternative_positions(priors: SessionPriors, model: ClockPositionModel, config: ClockSolveConfig):
    """Other places the loosely known phones could stand (ranges are not linear in position)."""
    loose = [
        phone_id
        for phone_id in model.phone_ids
        if float(np.max(priors.phones[phone_id].std_m[:2])) > _SINGLE_START_POSITION_STD_M
    ]
    if not loose:
        return
    random = np.random.default_rng(_ALTERNATIVE_START_SEED)
    for _ in range(config.alternative_start_count):
        positions = {}
        for phone_id in loose:
            prior = priors.phones[phone_id]
            # Log-uniform reach: a phone of unknown place is as likely near as far.
            reach = np.minimum(prior.std_m, 10.0 ** random.uniform(0.0, 2.5))
            positions[phone_id] = prior.position_m + reach * random.normal(size=3)
        yield positions


def _best_solutions(
    model: ClockPositionModel, priors: SessionPriors, config: ClockSolveConfig
) -> tuple[LeastSquaresSolution, list[LeastSquaresSolution]]:
    """(best, other minima about as good)."""
    solutions = [model.solve(model.prior_mean)]
    for positions in _alternative_positions(priors, model, config):
        solutions.append(model.solve(model.with_positions(positions)))
    solutions.sort(key=lambda item: item.cost)
    best = solutions[0]
    return best, [item for item in solutions[1:] if item.cost - best.cost < config.alternative_cost_margin]


def _contradiction(
    arrivals: Sequence[SweepArrival], priors: SessionPriors, config: ClockSolveConfig
) -> tuple[float, int]:
    """(chi-square excess, degrees of freedom) of the paths against geometry, air and clocks."""
    model = _build(arrivals, priors, config)
    constrained, _ = _best_solutions(model, priors, config)
    freed_model = _build(arrivals, priors, config, path_bias_std_s=_UNCONSTRAINED_PATH_BIAS_STD_S)
    freed = freed_model.solve(freed_model.prior_mean)
    # A shift of all of one phone's paths is just its clock offset, so each phone uses one up.
    return max(constrained.cost - freed.cost, 0.0), len(model.path_keys()) - len(model.phone_ids)


def _probability(excess: float, freedom: int) -> float | None:
    return float(chi2.sf(excess, freedom)) if freedom > 0 else None


def _repair_contradiction(
    arrivals: list[SweepArrival], priors: SessionPriors, config: ClockSolveConfig
) -> tuple[list[SweepArrival], tuple[tuple[str, str], ...], float | None]:
    """Drop one clearly guilty path (a blocked direct sound), or refuse the session."""
    excess, freedom = _contradiction(arrivals, priors, config)
    probability = _probability(excess, freedom)
    if probability is None or probability >= config.contradiction_probability:
        return arrivals, (), probability
    paths = sorted({(item.emitter_id, item.receiver_id) for item in arrivals if item.emitter_id != item.receiver_id})
    attempts = []
    for path in paths:
        without = connected_arrivals(
            [item for item in arrivals if (item.emitter_id, item.receiver_id) != path], priors.nodes, config
        )
        if {item.emitter_id for item in without} != {item.emitter_id for item in arrivals}:
            continue
        rest_excess, rest_freedom = _contradiction(without, priors, config)
        attempts.append((rest_excess, rest_freedom, path, without))
    attempts.sort(key=lambda item: item[0])
    if attempts:
        rest_excess, rest_freedom, path, without = attempts[0]
        rest_probability = _probability(rest_excess, rest_freedom)
        clearly_best = len(attempts) == 1 or attempts[1][0] - rest_excess >= config.repair_cost_advantage
        if rest_probability is not None and rest_probability >= config.repaired_probability and clearly_best:
            return without, (path,), rest_probability
    raise ContradictoryArrivalsError(
        f"contradictory arrivals: the sweeps do not fit the stated positions, own-path lengths and air "
        f"(chi-square {excess:.0f} for {freedom} checks) and no single path explains it; check the taped positions, "
        "that nothing moved, and which phone stood where"
    )


def scatter_parameter_count(model: ClockPositionModel) -> int:
    """Independent directions in which the unknowns can follow the sweep-to-sweep scatter.

    Per phone two for its rate and rate change. Its clock offset only counts from
    the second stretch on: shifting a single one is the same as shifting its paths.
    """
    play_count = len({(item.emitter_id, item.emission_index) for item in model.arrivals})
    extra_stretch_count = sum(max(len(model.clock_segments(phone_id)) - 1, 0) for phone_id in model.phone_ids)
    return play_count + len(model.path_keys()) + extra_stretch_count + _RATE_PARAMETERS_PER_PHONE * len(model.phone_ids)


def _noise_scale(model: ClockPositionModel, solution: LeastSquaresSolution) -> float:
    """How much larger the sweep-to-sweep scatter is than stated (never below 1)."""
    freedom = len(model.arrivals) - scatter_parameter_count(model)
    return max(1.0, float(np.sqrt(solution.arrival_cost / freedom))) if freedom > 0 else 1.0


def _phone_solution(
    phone_id: str,
    model: ClockPositionModel,
    best: LeastSquaresSolution,
    others: list[LeastSquaresSolution],
    prior: PhonePrior,
    sample_rate_hz: int,
    undetected: Mapping[tuple[str, int], UndetectedClockError],
    position_shift_m: float,
    config: ClockSolveConfig,
) -> PhoneSolution:
    rate = model.block("rate", phone_id)
    offsets, covariances = {}, {}
    for segment in model.clock_segments(phone_id):
        start = model.block("clock", phone_id, segment).start
        index = np.asarray([start, rate.start, rate.start + 1])
        offsets[segment] = float(best.values[start])
        covariance = best.covariance[np.ix_(index, index)].copy()
        # Another solution about as good is part of the error, not a footnote.
        spread = max((abs(other.values[start] - best.values[start]) for other in others), default=0.0)
        covariance[0, 0] += spread**2
        covariances[segment] = covariance
    clock = PhoneClock(
        sample_rate_hz=sample_rate_hz,
        reference_s=model.clock_reference_s[phone_id],
        offset_s_by_segment=offsets,
        rate_offset=float(best.values[rate.start]),
        rate_change_per_s=float(best.values[rate.start + 1]),
        covariance_by_segment=covariances,
        undetected_error_by_segment={
            segment: undetected[(phone_id, segment)] for segment in offsets if (phone_id, segment) in undetected
        },
    )
    heard = [(item.time_s * sample_rate_hz, item.segment) for item in model.arrivals if item.receiver_id == phone_id]
    fitted_clock_std = max((clock.fitted_std_at_sample(*place) for place in heard), default=0.0)
    position = model.block("position", phone_id)
    position_covariance = best.covariance[position, position].copy()
    for other in others:
        shift = other.values[position] - best.values[position]
        position_covariance += np.outer(shift, shift)
    position_covariance[:2, :2] += position_shift_m**2 * np.eye(2)
    posterior_std = np.sqrt(np.diag(position_covariance))
    prior_only = tuple(
        axis for axis, after, before in zip("xyz", posterior_std, prior.std_m) if after > config.prior_only_std_fraction * before
    )
    clock_is_determined = fitted_clock_std <= config.maximum_determined_clock_std_seconds
    position_is_determined = float(posterior_std[:2].max()) <= config.maximum_determined_position_std_m
    undetermined = []
    if not clock_is_determined:
        undetermined.append(
            f"clock offset: 1-sigma {fitted_clock_std * 1e6:.0f} us; the distance to the nodes is not known well enough "
            "to separate flight time from clock offset"
        )
    if not position_is_determined:
        undetermined.append(f"position: 1-sigma {posterior_std[:2].max():.1f} m; tape it, or use more receivers")
    if posterior_std[2] > config.maximum_determined_position_std_m:
        undetermined.append(f"height: 1-sigma {posterior_std[2]:.1f} m; tape it")
    return PhoneSolution(
        node_id=phone_id,
        clock=clock,
        clock_std_s=max((clock.std_at_sample(*place) for place in heard), default=0.0),
        fitted_clock_std_s=fitted_clock_std,
        clock_is_determined=clock_is_determined,
        rate_offset_ppm=clock.rate_offset / PARTS_PER_MILLION,
        rate_offset_std_ppm=float(np.sqrt(best.covariance[rate.start, rate.start])) / PARTS_PER_MILLION,
        position_m=best.values[position].copy(),
        position_covariance_m2=position_covariance,
        position_is_determined=position_is_determined,
        prior_only_axes=prior_only,
        undetermined=tuple(undetermined),
    )


def solve_session(
    arrivals: Sequence[SweepArrival],
    priors: SessionPriors,
    sample_rate_hz_by_phone: Mapping[str, int],
    config: ClockSolveConfig,
) -> SessionSolution:
    """Raises when nothing ties the phones to GPS time or the arrivals contradict each other."""
    usable = connected_arrivals(arrivals, priors.nodes, config)
    if not usable:
        raise UnconnectedSessionError(
            f"no phone shares {config.minimum_shared_sweeps} or more sweeps with a node whose clock is within "
            f"{config.maximum_reference_clock_std_seconds * 1e6:.0f} us of GPS time"
        )
    usable, dropped_paths, probability = _repair_contradiction(usable, priors, config)
    model = _build(usable, priors, config)
    best, others = _best_solutions(model, priors, config)
    noise_scale = _noise_scale(model, best)
    if noise_scale > 1.0:
        usable = [replace(item, std_s=item.std_s * noise_scale) for item in usable]
        model = _build(usable, priors, config)
        best, others = _best_solutions(model, priors, config)
    is_doubtful = probability is not None and probability < config.doubtful_probability
    undetected = undetected_clock_errors(model, best.values, config, arrivals_hint_at_mistake=is_doubtful)
    position_shift_m = position_shift_by_mistake_m(model, best.values, config) if is_doubtful else {}
    phones = {
        phone_id: _phone_solution(
            phone_id,
            model,
            best,
            others,
            priors.phones[phone_id],
            sample_rate_hz_by_phone[phone_id],
            undetected,
            position_shift_m.get(phone_id, 0.0),
            config,
        )
        for phone_id in model.phone_ids
        if model.clock_segments(phone_id)
    }
    play_keys = {(item.emitter_id, item.emission_index) for item in usable}
    play_index = {key: model.block("play", *key).start for key in play_keys}
    air = model.block("air").start
    # A sweep's play time is read off the clock of the phone that played it.
    own_segment = {(item.emitter_id, item.emission_index): item.segment for item in usable if item.receiver_id == item.emitter_id}

    def undetected_play_std_s(key: tuple[str, int]) -> float:
        clock = phones[key[0]].clock if key[0] in phones else None
        return clock.undetected_std_s(own_segment[key]) if clock is not None and key in own_segment else 0.0

    return SessionSolution(
        phones=phones,
        play_time_s={key: float(best.values[index]) for key, index in play_index.items()},
        play_time_std_s={
            key: float(np.hypot(np.sqrt(best.covariance[index, index]), undetected_play_std_s(key)))
            for key, index in play_index.items()
        },
        node_positions_m={
            node_id: best.values[model.block("position", node_id)].copy()
            for node_id in priors.nodes
            if model.has_block("position", node_id)
        },
        speed_of_sound_mps=priors.speed_of_sound_mps + float(best.values[air]),
        speed_of_sound_std_mps=float(np.sqrt(best.covariance[air, air])),
        dropped_paths=dropped_paths,
        arrivals_used=tuple(usable),
        contradiction_probability=probability,
        is_doubtful=is_doubtful,
        noise_scale=noise_scale,
    )
