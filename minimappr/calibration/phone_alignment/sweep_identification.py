"""Decides which heard sweep came from which phone and emission.

Every phone plays the same waveform on a repeating schedule, so a sweep's shape
says nothing about who played it. The evidence is: the phone's wall clock (a
seed, mostly good to a second or so, sometimes plainly wrong), where each phone's run of sweeps starts, stops
and has holes, and the delays between phones at every receiver. Explanations are
scored together over all phones and receivers; when two different ones are about
as good, the phones they disagree on are reported as ambiguous, not guessed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.alignment_config import SweepIdentificationConfig


@dataclass(frozen=True, slots=True)
class ListeningStation:
    """A receiver's sweep-like detections on its own coarse timeline (seconds)."""

    station_id: str
    detection_times_s: NDArray[np.float64]
    covered_spans_s: tuple[tuple[float, float], ...]  # when it could hear a sweep start
    position_m: NDArray[np.float64]
    position_std_m: float

    def covers(self, times_s: NDArray[np.float64]) -> NDArray[np.bool_]:
        covered = np.zeros(times_s.shape[0], dtype=bool)
        for start, end in self.covered_spans_s:
            covered |= (times_s >= start) & (times_s <= end)
        return covered


@dataclass(frozen=True, slots=True)
class PlayingPhone:
    """A phone's own sweeps on its coarse clock, and what else it heard."""

    station: ListeningStation
    own_sweep_times_s: NDArray[np.float64]
    seed_offset_s: float  # reference time minus phone time, before any alignment
    seed_std_s: float  # infinite when nothing says where the phone's clock stands


@dataclass(frozen=True, slots=True)
class PairMatch:
    """How one phone's sweeps look at one station under one explanation."""

    cost: float
    matched: tuple[tuple[int, int], ...]  # (own sweep index, detection index)
    median_residual_s: float | None


@dataclass(frozen=True, slots=True)
class SweepIdentification:
    offset_s_by_phone: dict[str, float]
    # Best guess for phones left out as ambiguous: where their sweeps hide others'.
    unsure_offset_s_by_phone: dict[str, float]
    # phone -> station -> its matched detections and typical residual
    matches: dict[str, dict[str, PairMatch]]
    unaligned_reason_by_phone: dict[str, str]
    log_likelihood_margin: float | None
    speed_of_sound_mps: float
    # Phones whose clock is further off than its seed allowed: its error, phone minus true time.
    clock_error_beyond_seed_s_by_phone: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class _Explanation:
    cost: float
    choice: tuple[int, ...] = ()
    used: dict[str, frozenset[int]] = field(default_factory=dict)


def _run_votes(ordered_s: NDArray[np.float64], width_s: float) -> NDArray[np.int64]:
    """For each value, how many lie within ``width_s`` after it (itself included)."""
    return np.searchsorted(ordered_s, ordered_s + width_s, side="right") - np.arange(ordered_s.size)


class SweepIdentifier:
    def __init__(
        self,
        reference_stations: Sequence[ListeningStation],
        phones: Sequence[PlayingPhone],
        speed_of_sound_mps: float,
        config: SweepIdentificationConfig,
    ) -> None:
        self._stations = list(reference_stations)
        self._phones = list(phones)
        self._speed = speed_of_sound_mps
        self._config = config
        self._candidates: list[NDArray[np.float64]] = []
        self._pair_cache: dict[tuple, PairMatch] = {}

    def _flight(self, a: ListeningStation, b: ListeningStation) -> tuple[float, float]:
        """(predicted flight time, its 1-sigma from the position priors)."""
        distance_m = float(np.linalg.norm(a.position_m - b.position_m))
        return distance_m / self._speed, float(np.hypot(a.position_std_m, b.position_std_m)) / self._speed

    def _tolerance(self, flight_std_s: float) -> float:
        return min(
            self._config.base_match_tolerance_seconds + self._config.match_tolerance_position_sigma * flight_std_s,
            self._config.maximum_match_tolerance_seconds,
        )

    def _seed_reach_s(self, phone: PlayingPhone) -> float:
        return self._config.seed_search_sigma * phone.seed_std_s

    def _is_beyond_seed(self, phone: PlayingPhone, offset_s: float) -> bool:
        return abs(offset_s - phone.seed_offset_s) > self._seed_reach_s(phone) + self._config.maximum_match_tolerance_seconds

    def _seed_cost(self, phone: PlayingPhone, offset_s: float) -> float:
        """Gaussian near the seed, constant beyond its reach: a wrong clock can be wrong by anything."""
        sigmas = abs(offset_s - phone.seed_offset_s) / phone.seed_std_s
        return 0.5 * min(sigmas, self._config.seed_search_sigma) ** 2

    def _phone_candidates(self, phone: PlayingPhone) -> NDArray[np.float64]:
        """Clock offsets that line several own sweeps up with detections at one station.

        Offsets beyond the seed's reach compete too. Left out, a clock some
        periods off would align on a neighbouring sweep with nothing to object.
        """
        config = self._config
        own = phone.own_sweep_times_s
        found: list[tuple[int, float]] = []
        for station in self._stations:
            if station.detection_times_s.size == 0 or own.size == 0:
                continue
            flight_s, _ = self._flight(phone.station, station)
            offsets = np.sort((station.detection_times_s[:, None] - own[None, :] - flight_s).ravel())
            votes = _run_votes(offsets, config.base_match_tolerance_seconds)
            taken = np.zeros(offsets.size, dtype=bool)
            for index in np.argsort(-votes):
                if votes[index] < config.minimum_votes:
                    break
                if taken[index]:
                    continue
                centre = float(np.median(offsets[index : index + votes[index]]))
                audible_count = np.count_nonzero(station.covers(own + centre + flight_s))
                if votes[index] < config.minimum_vote_fraction * audible_count:
                    continue
                found.append((int(votes[index]), centre))
                taken |= np.abs(offsets - centre) <= 2.0 * config.base_match_tolerance_seconds
        kept: list[float] = []
        room = {False: config.maximum_candidates_per_phone, True: config.maximum_far_candidates_per_phone}
        for _, offset in sorted(found, key=lambda item: -item[0]):
            is_far = self._is_beyond_seed(phone, offset)
            if room[is_far] and all(abs(offset - other) > config.base_match_tolerance_seconds for other in kept):
                kept.append(offset)
                room[is_far] -= 1
        return np.asarray(kept, dtype=np.float64)

    def _pair_match(self, phone: PlayingPhone, station: ListeningStation, offset_s: float) -> PairMatch:
        """``offset_s`` moves the phone's own clock onto the station's timeline."""
        config = self._config
        flight_s, flight_std_s = self._flight(phone.station, station)
        tolerance = self._tolerance(flight_std_s)
        predicted = phone.own_sweep_times_s + offset_s + flight_s
        expected = np.flatnonzero(station.covers(predicted))
        detections = station.detection_times_s
        if expected.size == 0:
            return PairMatch(0.0, (), None)
        if detections.size == 0:
            return PairMatch(config.inaudible_pair_cost, (), None)
        misfit = detections[None, :] - predicted[expected][:, None]
        shift_s = self._earliest_run_shift(misfit[np.abs(misfit) <= tolerance])
        nearest = np.abs(misfit - shift_s).argmin(axis=1)
        residual = misfit[np.arange(expected.size), nearest]
        hit = np.abs(residual - shift_s) <= config.base_match_tolerance_seconds
        miss_cost = config.missed_sweep_cost * float(np.count_nonzero(~hit))
        if np.count_nonzero(hit) < max(config.minimum_votes, 0.5 * expected.size) or miss_cost > (
            config.inaudible_pair_cost + config.unexplained_detection_cost * np.count_nonzero(hit)
        ):
            return PairMatch(config.inaudible_pair_cost, (), None)
        matched = tuple((int(expected[i]), int(nearest[i])) for i in np.flatnonzero(hit))
        return PairMatch(miss_cost, matched, float(np.median(residual[hit])))

    def _earliest_run_shift(self, misfits_s: NDArray[np.float64]) -> float:
        """The common flight-time error of one path's sweeps."""
        if misfits_s.size == 0:
            return 0.0
        ordered = np.sort(misfits_s)
        votes = _run_votes(ordered, self._config.base_match_tolerance_seconds)
        first = int(np.flatnonzero(votes >= self._config.earliest_run_vote_fraction * votes.max())[0])
        return float(np.median(ordered[first : first + votes[first]]))

    def _cached_match(self, phone_index: int, choice: int, station_key: int, other_choice: int) -> PairMatch:
        key = (phone_index, choice, station_key, other_choice)
        if key not in self._pair_cache:
            phone = self._phones[phone_index]
            offset = float(self._candidates[phone_index][choice])
            if station_key >= 0:
                station = self._stations[station_key]
            else:
                other_index = -station_key - 1
                station = self._phones[other_index].station
                offset -= float(self._candidates[other_index][other_choice])
            self._pair_cache[key] = self._pair_match(phone, station, offset)
        return self._pair_cache[key]

    def _phone_pairs(self, phone_index: int, choices: dict[int, int]) -> list[tuple[ListeningStation, PairMatch]]:
        choice = choices[phone_index]
        pairs = [
            (station, self._cached_match(phone_index, choice, key, 0)) for key, station in enumerate(self._stations)
        ]
        for other_index, other_choice in choices.items():
            if other_index != phone_index:
                match = self._cached_match(phone_index, choice, -other_index - 1, other_choice)
                pairs.append((self._phones[other_index].station, match))
        return pairs

    def _timing_cost(self, phone: PlayingPhone, pairs: list[tuple[ListeningStation, PairMatch]]) -> float:
        """Penalty when one offset cannot serve all stations within the position priors."""
        residuals, stds = [], []
        for station, match in pairs:
            if match.median_residual_s is not None:
                residuals.append(match.median_residual_s)
                stds.append(np.hypot(self._flight(phone.station, station)[1], self._config.pair_timing_std_floor_seconds))
        if len(residuals) < 2:
            return 0.0
        weights = 1.0 / np.square(stds)
        centred = np.asarray(residuals) - np.average(residuals, weights=weights)
        return 0.5 * float(np.sum(weights * centred**2))

    def _extend(self, state: _Explanation, order: list[int], phone_index: int, choice: int) -> _Explanation:
        phone = self._phones[phone_index]
        offset = float(self._candidates[phone_index][choice])
        choices = dict(zip(order, state.choice)) | {phone_index: choice}
        pairs = self._phone_pairs(phone_index, choices)
        # The phones already placed are heard by this one too.
        reverse = [
            (phone.station, self._cached_match(other, other_choice, -phone_index - 1, choice))
            for other, other_choice in zip(order, state.choice)
        ]
        cost = state.cost + self._seed_cost(phone, offset)
        cost += self._timing_cost(phone, pairs)
        used = dict(state.used)
        for station, match in [*pairs, *reverse]:
            detections = frozenset(detection for _, detection in match.matched)
            already = used.get(station.station_id, frozenset())
            # One sound cannot be two phones' sweeps: the second claim is a miss.
            cost += match.cost + self._config.missed_sweep_cost * len(detections & already)
            used[station.station_id] = already | detections
        return _Explanation(cost, (*state.choice, choice), used)

    def _unexplained_times(self, state: _Explanation, station: ListeningStation) -> NDArray[np.float64]:
        times = station.detection_times_s
        is_leftover = np.r_[True, np.diff(times) > self._config.echo_window_seconds][: times.size]
        is_leftover[list(state.used.get(station.station_id, frozenset()))] = False
        return times[is_leftover & station.covers(times)]

    def _unexplained_cost(self, state: _Explanation, stations: list[ListeningStation]) -> float:
        return self._config.unexplained_detection_cost * sum(
            self._unexplained_times(state, station).size for station in stations
        )

    def _is_beside_used_sweep(
        self, state: _Explanation, station: ListeningStation, times_s: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        """Sweeps that fall together with another phone's are heard as one sound."""
        used = station.detection_times_s[sorted(state.used.get(station.station_id, frozenset()))]
        return np.any(np.abs(times_s[:, None] - used[None, :]) <= self._config.merged_sweeps_seconds, axis=1)

    def _is_same_explanation(self, phone_index: int, choice: int, other_choice: int) -> bool:
        """Clocks a few ms apart that name the same sweeps do not disagree about identity."""
        first, second = (
            {
                (key, *pair)
                for key in range(len(self._stations))
                for pair in self._cached_match(phone_index, item, key, 0).matched
            }
            for item in (choice, other_choice)
        )
        return len(first & second) >= self._config.same_explanation_fraction * max(len(first | second), 1)

    def _contradiction_reasons(self, best: _Explanation, choices: dict[int, int]) -> dict[str, str]:
        """Phones whose best clock says "not heard there" where a leftover run of sweeps was heard.

        Two phones with swapped positions fit every other receiver when their
        identities are swapped too; only their own recordings of each other object.
        """
        config = self._config
        reasons: dict[str, str] = {}
        for phone_index, choice in choices.items():
            phone = self._phones[phone_index]
            for station, match in self._phone_pairs(phone_index, choices):
                if match.matched:
                    continue
                own = phone.own_sweep_times_s + float(self._candidates[phone_index][choice])
                partner = next(
                    (index for index in choices if self._phones[index].station is station and index != phone_index), None
                )
                if partner is not None:
                    own = own - float(self._candidates[partner][choices[partner]])
                arrival = own + self._flight(phone.station, station)[0]
                expected = own[station.covers(arrival) & ~self._is_beside_used_sweep(best, station, arrival)]
                shifts = np.sort((self._unexplained_times(best, station)[:, None] - expected[None, :]).ravel())
                if shifts.size == 0:
                    continue
                run = int(_run_votes(shifts, config.base_match_tolerance_seconds).max())
                if run < max(config.minimum_votes, config.unexplained_run_fraction * expected.size):
                    continue
                phone_id = phone.station.station_id
                reason = (
                    f"contradictory arrivals: with the clocks that fit best, {station.station_id} should not have heard "
                    f"{phone_id}, yet it heard a run of {run} sweeps no listed phone explains; check which phone stood "
                    "where, the taped positions, that every playing phone is listed, and that no two phones play at the same moment"
                )
                reasons[phone_id] = reason
                if partner is not None:
                    reasons[station.station_id] = reason
        return reasons

    def _ambiguity_reason(self, phone: PlayingPhone, offset_s: float, other_offset_s: float, margin: float) -> str:
        shift_s = other_offset_s - offset_s
        problem = (
            f"ambiguous sweep identity: a clock {shift_s:+.3f} s away explains the sweeps about as well "
            f"(log-likelihood margin {margin:.1f}, need {self._config.minimum_log_likelihood_margin:g})"
        )
        if not np.isfinite(phone.seed_std_s):
            return (
                f"{problem}, and the recording holds no wall-clock time to decide between them; "
                "start and stop the phone's sweeps inside the capture, and have a second tetra hear them"
            )
        if self._is_beyond_seed(phone, offset_s) or self._is_beyond_seed(phone, other_offset_s):
            stated_s = 0.0 - phone.seed_offset_s
            return (
                f"the phone's clock is too far off to say which sweep is which: the sweeps fit a phone clock about "
                f"{-offset_s:+.1f} s or {-other_offset_s:+.1f} s from true time, but {stated_s:+.1f} "
                f"+/-{phone.seed_std_s:g} s was assumed; {problem}. Measure phone time minus true time (the session "
                "runner's session_manifest.json has phone_minus_laptop_clock_s) and give it as phone_minus_true_clock_s "
                f"with a clock_seed_std_s well below the sweep period ({float(np.median(np.diff(phone.own_sweep_times_s))):.1f} s)"
            )
        return f"{problem}; give a better clock seed, or start and stop the phone inside the capture"

    def identify(self) -> SweepIdentification:
        config = self._config
        self._candidates = [self._phone_candidates(phone) for phone in self._phones]
        reasons = {
            phone.station.station_id: "no shared sweeps: no GPS-timed node heard a run of this phone's sweeps, "
            "however far off the phone's clock may be"
            for phone, candidates in zip(self._phones, self._candidates)
            if candidates.size == 0
        }
        order = sorted(
            (index for index, candidates in enumerate(self._candidates) if candidates.size),
            key=lambda index: self._candidates[index].size,
        )
        if not order:
            return SweepIdentification({}, {}, {}, reasons, None, self._speed)
        beam = [_Explanation(0.0)]
        placed: list[int] = []
        for phone_index in order:
            grown = [
                self._extend(state, placed, phone_index, choice)
                for state in beam
                for choice in range(self._candidates[phone_index].size)
            ]
            placed.append(phone_index)
            beam = sorted(grown, key=lambda state: state.cost)[: config.beam_width]
        stations = self._stations + [self._phones[index].station for index in order]
        final = sorted(
            ((state.cost + self._unexplained_cost(state, stations), state) for state in beam), key=lambda item: item[0]
        )
        best_cost, best = final[0]
        margin: float | None = None
        for cost, state in final[1:]:
            if all(
                self._is_same_explanation(index, choice, best_choice)
                for index, choice, best_choice in zip(order, state.choice, best.choice)
            ):
                continue
            margin = cost - best_cost if margin is None else margin
            if cost - best_cost >= config.minimum_log_likelihood_margin:
                break
            for phone_index, choice, best_choice in zip(order, state.choice, best.choice):
                if not self._is_same_explanation(phone_index, choice, best_choice):
                    phone = self._phones[phone_index]
                    candidates = self._candidates[phone_index]
                    # Best first, so the first reason names the closest rival.
                    reasons.setdefault(
                        phone.station.station_id,
                        self._ambiguity_reason(
                            phone, float(candidates[best_choice]), float(candidates[choice]), cost - best_cost
                        ),
                    )
        choices = dict(zip(order, best.choice))
        contradictions = self._contradiction_reasons(best, choices)
        if contradictions:
            # Who played what is then open for every phone, and an unplaced
            # phone's sweeps can shift the timing of the others unnoticed.
            first_reason = next(iter(contradictions.values()))
            contradictions = {self._phones[index].station.station_id: first_reason for index in order} | contradictions
            return SweepIdentification({}, {}, {}, reasons | contradictions, margin, self._speed)
        offsets: dict[str, float] = {}
        unsure_offsets: dict[str, float] = {}
        matches: dict[str, dict[str, PairMatch]] = {}
        errors_beyond_seed: dict[str, float] = {}
        for phone_index, choice in choices.items():
            phone_id = self._phones[phone_index].station.station_id
            if phone_id in reasons:
                unsure_offsets[phone_id] = float(self._candidates[phone_index][choice])
                continue
            offsets[phone_id] = float(self._candidates[phone_index][choice])
            if self._is_beyond_seed(self._phones[phone_index], offsets[phone_id]):
                errors_beyond_seed[phone_id] = -offsets[phone_id]
            matches[phone_id] = {
                station.station_id: match for station, match in self._phone_pairs(phone_index, choices) if match.matched
            }
        return SweepIdentification(offsets, unsure_offsets, matches, reasons, margin, self._speed, errors_beyond_seed)
