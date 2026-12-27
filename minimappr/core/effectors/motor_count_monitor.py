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
from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkPosition


@dataclass(frozen=True, slots=True)
class MotorCountMonitorConfig:
    # Measured motor speeds repeat to within a few percent.
    speed_margin: float = 1.15
    # Beyond the time the motor needs to halt after a Stop was answered, until a reading counts as
    # one at rest.
    halt_margin_seconds: float = 0.2
    # While it turns, so much more; a slow move needs less.
    moving_slack_seconds: float = 0.3
    moving_slack_counts: int = 40
    resting_slack_counts: int = 6


@dataclass(slots=True)
class _Turn:
    """The motor may turn like this in the meantime."""

    speed: int
    direction: PtzDirection | None
    began: float
    ended: float = math.inf

    def rate(self, axis: PtzAxis, sign: int) -> float:
        """Counts per second to that side. An unknown direction may be any."""
        if self.direction is not None:
            heading = axis.increase if sign > 0 else axis.decrease
            if heading.value not in self.direction.value:
                return 0.0
        return axis.rate(self.speed)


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
        self._turns: list[_Turn] = []
        self.jumped = False
        # Of all orders to turn.
        self.start_count = 0

    @property
    def is_moving(self) -> bool:
        return any(turn.ended == math.inf for turn in self._turns)

    def movement_started(self, speed: int, direction: PtzDirection | None = None, *, now: float = -math.inf) -> None:
        """Call before the request is sent: the camera may obey one whose answer is lost."""
        self.start_count += 1
        if any((turn.speed, turn.direction, turn.ended) == (speed, direction, math.inf) for turn in self._turns):
            # Already possible since then. With a Stop never confirmed they would pile up.
            return
        self._turns.append(_Turn(speed, direction, now))

    def may_turn_since_before(self) -> None:
        """In any way: somebody else may have started it."""
        fastest_speed, _ = PAN_AXIS.measured_rates[-1]
        self.movement_started(fastest_speed)

    def movement_stopped(self, now: float) -> None:
        for turn in self._turns:
            if turn.ended == math.inf:
                halt_seconds = max(axis.halt_delay_seconds(turn.speed) for axis in (PAN_AXIS, TILT_AXIS))
                turn.ended = now + halt_seconds

    def seconds_until_rest(self, now: float) -> float:
        """After ``movement_stopped``."""
        return max([0.0, *(turn.ended + self._config.halt_margin_seconds - now for turn in self._turns)])

    def fastest_rate(self, axis: PtzAxis, speed: int) -> float:
        """Counts per second, with what the motor may exceed the measured rate by."""
        return self._config.speed_margin * axis.rate(speed)

    def highest_possible_tilt(self, now: float) -> float | None:
        """After all that was ordered since the last position. None: no position is known."""
        if self._last is None:
            return None
        turned = _counts_turned(TILT_AXIS, 1, self._turns, self._last.asked, now)
        return self._last.position.tilt_counts + self._config.speed_margin * turned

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
        if jumped or self.seconds_until_rest(asked) == 0.0:
            # After a jump the next readings follow the new count; ``jumped`` keeps it known.
            self._last_at_rest = reading
        oldest_asked = asked if self._last_at_rest is None else self._last_at_rest.asked
        self._turns = [turn for turn in self._turns if turn.ended > oldest_asked]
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
            turned = _counts_turned(axis, sign, turns, known.asked, reading.answered)
            # Two questions at the same time: the camera may have read the later one first, and
            # then the count seems to run backwards.
            turned_back = _counts_turned(axis, -sign, turns, reading.asked, min(known.answered, reading.answered))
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


def _counts_turned(axis: PtzAxis, sign: int, turns: list[_Turn], since: float, until: float) -> float:
    """The most that is possible; turns can overlap when nobody knows which order the camera obeyed last."""
    if until <= since:
        return 0.0
    times = sorted({since, until, *(time for turn in turns for time in (turn.began, turn.ended) if since < time < until)})
    return sum(
        (end - start) * max((turn.rate(axis, sign) for turn in turns if turn.began <= start and end <= turn.ended), default=0.0)
        for start, end in zip(times, times[1:])
    )
