"""Notices when a camera's motor count changes more than the motor can have turned.

An RLC-823S1 once shifted its pan count by about 480 (108 degrees) in the middle
of a turn, some hours after a power cut. Everything that relates counts to
directions was wrong from then on, and the aiming loop "corrected" the head away
from its target. A blocked head whose count runs on cannot be seen here; only a
look at a known tag shows that.

Each reading is compared with the one before it and with the last one at rest. The
second finds what late answers hide from the first: over a whole move the delay of
one answer weighs little.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from minimappr.core.effectors.closed_loop_slew import PAN_AXIS, TILT_AXIS, PtzAxis
from minimappr.core.effectors.highest_possible_tilt import HighestPossibleTilt
from minimappr.core.effectors.motor_turns import MotorTurn, most_counts_turned
from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkPosition
from minimappr.core.effectors.upward_reach import MOTOR_SPEED_MARGIN


@dataclass(frozen=True, slots=True)
class MotorCountMonitorConfig:
    speed_margin: float = MOTOR_SPEED_MARGIN
    # Beyond the time the motor needs to halt after a Stop was answered, until a reading counts as
    # one at rest.
    halt_margin_seconds: float = 0.2
    # While it turns, so much more; a slow move needs less.
    moving_slack_seconds: float = 0.3
    moving_slack_counts: int = 40
    resting_slack_counts: int = 6


@dataclass(frozen=True, slots=True)
class _Reading:
    position: ReolinkPosition
    asked: float
    answered: float


class MotorCountMonitor:
    def __init__(self, config: MotorCountMonitorConfig | None = None) -> None:
        self._config = config or MotorCountMonitorConfig()
        self._last: _Reading | None = None
        self._last_at_rest: _Reading | None = None
        self._turns: list[MotorTurn] = []
        self._height = HighestPossibleTilt(speed_margin=self._config.speed_margin)
        self.jumped = False

    @property
    def is_moving(self) -> bool:
        return any(turn.ended == math.inf for turn in self._turns)

    def movement_started(self, speed: int, direction: PtzDirection | None = None, *, now: float = -math.inf) -> None:
        """Call before the request is sent: the camera may obey one whose answer is lost."""
        if any((turn.speed, turn.direction, turn.ended) == (speed, direction, math.inf) for turn in self._turns):
            # Already possible since then. With a Stop never confirmed they would pile up.
            return
        turn = MotorTurn(speed, direction, now)
        self._height.turn_begins(turn, self._turns)
        self._turns.append(turn)

    def start_accepted(self) -> None:
        """The camera obeyed the last start."""
        self._turns[-1].is_accepted = True

    def may_turn_since_before(self) -> None:
        """In any way: somebody else may have started it."""
        fastest_speed, _ = PAN_AXIS.measured_rates[-1]
        self.movement_started(fastest_speed)

    def stop_answered(self, *, sent: float) -> None:
        """Also for a Stop that a start may have overtaken."""
        for turn in self._turns:
            turn.stop_sent = min(turn.stop_sent, max(sent, turn.began))

    def movement_stopped(self, now: float) -> None:
        for turn in self._turns:
            if turn.ended == math.inf:
                halt_seconds = max(axis.halt_delay_seconds(turn.speed) for axis in (PAN_AXIS, TILT_AXIS))
                turn.ended = now + halt_seconds

    def seconds_until_rest(self, now: float) -> float:
        """After ``movement_stopped``."""
        return max([0.0, *(turn.ended + self._config.halt_margin_seconds - now for turn in self._turns)])

    def highest_possible_tilt(self, now: float) -> float | None:
        """As ``HighestPossibleTilt`` reckons it. None: no position is known."""
        return self._height.at(now, self._turns)

    @property
    def unseen_upward_moves(self) -> int:
        """How many upward moves since the told position last changed, though the camera accepted them."""
        return self._height.unseen_upward_moves(self._turns)

    @property
    def last_tilt_counts(self) -> int | None:
        return None if self._last is None else self._last.position.tilt_counts

    def seconds_since_position(self, now: float) -> float:
        """The age of the last known one, as old as it can be."""
        return math.inf if self._last is None else now - self._last.asked

    def trust_again(self) -> None:
        self.jumped = False

    def observe(self, position: ReolinkPosition, *, asked: float, answered: float) -> bool:
        """True when this reading cannot follow from an earlier one.

        The camera read its count at an unknown moment between the two times. With a slow
        camera or server they are seconds apart, which must not look like a shift.
        """
        if self._last is not None and asked < self._last.asked:
            # Overtaken by the answer to a later question, which already tells of any shift.
            return False
        reading = _Reading(position, asked, answered)
        earlier = [known for known in (self._last, self._last_at_rest) if known is not None]
        jumped = any(not self._can_follow(known, reading) for known in earlier)
        self._last = reading
        self._height.observe(position, asked=asked, answered=answered, turns=self._turns)
        if jumped or self.seconds_until_rest(asked) == 0.0:
            # After a jump the next readings follow the new count; ``jumped`` keeps it known.
            self._last_at_rest = reading
        oldest_asked = asked if self._last_at_rest is None else self._last_at_rest.asked
        oldest_needed = min(oldest_asked, self._height.needs_turns_since)
        self._turns = [turn for turn in self._turns if turn.ended > oldest_needed]
        self.jumped = self.jumped or jumped
        return jumped

    def _can_follow(self, known: _Reading, reading: _Reading) -> bool:
        return self._is_within_reach(
            PAN_AXIS, known.position.pan_counts, reading.position.pan_counts, known, reading
        ) and self._is_within_reach(
            TILT_AXIS, known.position.tilt_counts, reading.position.tilt_counts, known, reading
        )

    def _is_within_reach(self, axis: PtzAxis, before: int, after: int, known: _Reading, reading: _Reading) -> bool:
        config = self._config
        turns = [turn for turn in self._turns if turn.ended > known.asked and turn.began < reading.answered]

        def _most_counts_to(sign: int) -> float:
            turned = most_counts_turned(axis, sign, turns, known.asked, reading.answered)
            # Two questions at the same time: the camera may have read the later one first, and
            # then the count seems to run backwards.
            turned_back = most_counts_turned(axis, -sign, turns, reading.asked, min(known.answered, reading.answered))
            return slack + config.speed_margin * max(turned, turned_back)

        fastest_rate = max((PAN_AXIS.rate(turn.speed) for turn in turns), default=0.0)
        slack = min(
            config.moving_slack_counts, config.resting_slack_counts + config.moving_slack_seconds * fastest_rate
        )
        change = axis.error(before, after)
        most, least = _most_counts_to(1), -_most_counts_to(-1)
        if axis.counts_per_turn is None:
            return least <= change <= most
        # The other way round, or once more around.
        return math.ceil((least - change) / axis.counts_per_turn) * axis.counts_per_turn + change <= most
