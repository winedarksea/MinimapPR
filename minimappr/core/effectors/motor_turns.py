"""When the motor may have turned, and which way: each order from its request until the motor halted."""

from __future__ import annotations

import math
from dataclasses import dataclass

from minimappr.core.effectors.closed_loop_slew import PtzAxis
from minimappr.core.effectors.reolink_http import PtzDirection


@dataclass(slots=True)
class MotorTurn:
    speed: int
    # None: any, somebody else may have started it.
    direction: PtzDirection | None
    began: float
    # When it rested: a moment after the Stop was answered.
    ended: float = math.inf
    # When the first answered Stop after it left. The start may have overtaken it; ``ended`` waits for one
    # that is beyond doubt.
    stop_sent: float = math.inf
    # Without this nobody knows whether the camera obeyed.
    is_accepted: bool = False

    def rate(self, axis: PtzAxis, sign: int) -> float:
        """Counts per second to that side. An unknown direction may be any."""
        if self.direction is not None:
            heading = axis.increase if sign > 0 else axis.decrease
            if heading.value not in self.direction.value:
                return 0.0
        return axis.rate(self.speed)


def most_counts_turned(axis: PtzAxis, sign: int, turns: list[MotorTurn], since: float, until: float) -> float:
    """The most that is possible; turns can overlap when nobody knows which order the camera obeyed last."""
    if until <= since:
        return 0.0
    times = sorted({since, until, *(time for turn in turns for time in (turn.began, turn.ended) if since < time < until)})
    return sum(
        (end - start) * max((turn.rate(axis, sign) for turn in turns if turn.began <= start and end <= turn.ended), default=0.0)
        for start, end in zip(times, times[1:])
    )
