"""The highest place where the camera can point by now, whatever its last answers say.

The camera can tell a place it left a while ago, or the same one for ever. So every upward order counts on
top of a told position until that position must include it: after as long as answers were seen to lag, and
not before the told position changed. Pan orders change nothing here, and a move down lowers the height only
once a position shows it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from minimappr.core.effectors.closed_loop_slew import PAN_AXIS, TILT_AXIS
from minimappr.core.effectors.motor_turns import MotorTurn, most_counts_turned
from minimappr.core.effectors.reolink_http import ReolinkPosition


@dataclass(frozen=True, slots=True)
class PositionLagConfig:
    # Positions are taken to be this old until a move from rest has shown how soon they follow.
    longest_lag_seconds: float = 5.0
    # A start without an answer counts for so long while the told position stays the same. An accepted one always does.
    unanswered_start_seconds: float = 15.0


@dataclass(frozen=True, slots=True)
class _ToldPosition:
    position: ReolinkPosition
    asked: float
    # Since when each answer told this same tilt. Pan may work while tilt does not.
    unchanged_since: float
    # When the first of those answers came.
    first_answered: float


class HighestPossibleTilt:
    def __init__(self, *, speed_margin: float, config: PositionLagConfig | None = None) -> None:
        self._speed_margin = speed_margin
        self._config = config or PositionLagConfig()
        self._last: _ToldPosition | None = None
        # The one that allows the lowest height. Told before a move, it can beat a late one from during it.
        self._best: _ToldPosition | None = None
        self._lag_seconds = self._config.longest_lag_seconds
        # The first move after a rest longer than any lag, and what was told before it.
        self._first_turn: MotorTurn | None = None
        self._before_first_turn: _ToldPosition | None = None

    @property
    def needs_turns_since(self) -> float:
        """Turns that ended before this do not matter any more."""
        known = [told for told in (self._last, self._best) if told is not None]
        return min((min(told.asked - self._config.longest_lag_seconds, told.unchanged_since) for told in known), default=math.inf)

    def turn_begins(self, turn: MotorTurn, earlier: list[MotorTurn]) -> None:
        """``earlier``: the turns before it that are still known."""
        rested_since = max((known.ended for known in earlier if known.direction is not None), default=-math.inf)
        if turn.direction is not None and turn.began - rested_since > self._config.longest_lag_seconds:
            self._first_turn, self._before_first_turn = turn, self._last
            self._lag_seconds = self._config.longest_lag_seconds

    def observe(self, position: ReolinkPosition, *, asked: float, answered: float, turns: list[MotorTurn]) -> None:
        """Call with the answers in the order of their questions."""
        previous = self._last
        is_same_tilt = previous is not None and previous.position.tilt_counts == position.tilt_counts
        first = (previous.unchanged_since, previous.first_answered) if is_same_tilt else (asked, answered)
        told = _ToldPosition(position, asked, *first)
        if previous is None or previous.position != position:
            self._learn_lag(told, turns)
        known = [earlier for earlier in (self._best, self._last) if earlier is not None]
        # Higher than an earlier one allows: somebody else moved the camera, or it turns faster than measured.
        believable = [earlier for earlier in known if self._highest(earlier, answered, turns) >= position.tilt_counts]
        self._best = min((told, *believable), key=lambda each: self._highest(each, answered, turns))
        self._last = told

    def at(self, now: float, turns: list[MotorTurn]) -> float | None:
        """In counts. None: no position is known."""
        known = [told for told in (self._best, self._last) if told is not None]
        return min((self._highest(told, now, turns) for told in known), default=None)

    def unseen_upward_moves(self, turns: list[MotorTurn]) -> int:
        """Accepted ones, all of which the told position does not show."""
        if self._last is None:
            return 0
        since = self._last.unchanged_since
        return sum(
            turn.is_accepted and turn.began > since and turn.rate(TILT_AXIS, 1) > 0.0 and turn.ended < self._last.asked
            for turn in turns
        )

    def _highest(self, told: _ToldPosition, now: float, turns: list[MotorTurn]) -> float:
        ordered = [turn for turn in turns if turn.direction is not None]
        includes_all_before = told.asked - self._lag_seconds
        counts = most_counts_turned(TILT_AXIS, 1, ordered, includes_all_before, now)
        if told.unchanged_since < includes_all_before:
            unseen = [
                turn
                for turn in ordered
                if (turn.is_accepted or now - turn.ended < self._config.unanswered_start_seconds)
                # It can be the place where that turn ended: it was told after the Stop left.
                and not (turn.began < told.unchanged_since and turn.stop_sent < told.first_answered)
            ]
            counts += most_counts_turned(TILT_AXIS, 1, unseen, told.unchanged_since, includes_all_before)
        # Somebody else's, only until the next answer: nobody knows its direction.
        others = [turn for turn in turns if turn.direction is None]
        counts += most_counts_turned(TILT_AXIS, 1, others, told.asked, now)
        return told.position.tilt_counts + self._speed_margin * counts

    def _learn_lag(self, told: _ToldPosition, turns: list[MotorTurn]) -> None:
        """A place that the first move led to cannot be told sooner than the motor can have been there."""
        first, before = self._first_turn, self._before_first_turn
        if first is None or before is None or told.asked < first.began:
            return
        travel_seconds = 0.0
        if all(turn is first or turn.began >= told.asked for turn in turns if turn.began >= first.began):
            travels = (
                (PAN_AXIS, PAN_AXIS.error(before.position.pan_counts, told.position.pan_counts)),
                (TILT_AXIS, TILT_AXIS.error(before.position.tilt_counts, told.position.tilt_counts)),
            )
            for axis, counts in travels:
                rate = first.rate(axis, 1 if counts > 0 else -1)
                if counts != 0 and rate > 0.0:
                    travel_seconds = max(travel_seconds, abs(counts) / (self._speed_margin * rate))
        self._lag_seconds = min(self._lag_seconds, max(0.0, told.asked - first.began - travel_seconds))
