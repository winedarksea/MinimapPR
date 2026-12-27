"""Keeps a held "up" clear of the top, where the camera flips over.

The camera tells its position 0.2 to 1.2 s late. So this reckons with the highest place where the motor
can be by now, from the last answer and all that was ordered since, and leaves time for the Stop.
Answers that lag behind the ordered move, or never change, are not believed.
A mover the server does not know, such as the camera's own app, shows only in the next answer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from minimappr.core.effectors.closed_loop_slew import TILT_AXIS
from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor

NEAR_THE_TOP = "near_the_top"
POSITION_UNKNOWN = "position_unknown"


@dataclass(frozen=True, slots=True)
class UpwardMoveConfig:
    # Without a position by then, nothing is started. Measured: median 0.32 s, longest 1.2 s.
    first_position_limit_seconds: float = 1.5
    # Whoever moves the camera from elsewhere is unseen until the next answer.
    longest_without_position_seconds: float = 2.5
    # From the decision to stop until the motor rests. The slowest Stop took 1.1 s to its answer.
    stop_seconds: float = 1.0
    # A start needs this until it is answered (measured 0.37 to 0.77 s) and is not worth less.
    shortest_start_seconds: float = 0.5
    # The motor turns at least at this share of its measured rate; it needs a moment to speed up.
    slowest_rate_share: float = 0.8
    # Positions that lag further behind the ordered move than the motor turns in this time are wrong.
    longest_lag_seconds: float = 1.0


class UpwardMoveLimit:
    def __init__(self, motor_count: MotorCountMonitor, *, speed: int, config: UpwardMoveConfig) -> None:
        self._motor_count, self._speed, self._config = motor_count, speed, config
        self._rate = TILT_AXIS.rate(speed)
        self._started_monotonic: float | None = None
        self._counts_at_start: int | None = None

    def motor_started(self) -> None:
        """Call when the camera has accepted the start: it turns at least since now."""
        self._counts_at_start = self._motor_count.last_tilt_counts
        self._started_monotonic = time.monotonic()

    def seconds_left(self) -> float:
        """How long the motor may still go up at this speed before it must be told to stop."""
        now = time.monotonic()
        highest_counts = self._motor_count.highest_possible_tilt(now)
        if highest_counts is None:
            return 0.0
        if self._started_monotonic is not None:
            # Holds also while the answers lag behind.
            reckoned_counts = self._counts_at_start + self._rate * (now - self._started_monotonic)
            highest_counts = max(highest_counts, reckoned_counts)
        counts_left = TILT_AXIS.highest_counts - highest_counts
        return counts_left / self._motor_count.fastest_rate(TILT_AXIS, self._speed) - self._config.stop_seconds

    def why_not_start(self) -> str | None:
        return None if self.seconds_left() >= self._config.shortest_start_seconds else NEAR_THE_TOP

    def why_not_go_on(self) -> str | None:
        if not self._position_can_be_right():
            return POSITION_UNKNOWN
        return None if self.seconds_left() > 0.0 else NEAR_THE_TOP

    def _position_can_be_right(self) -> bool:
        age_seconds = self._motor_count.seconds_since_position(time.monotonic())
        if age_seconds > self._config.longest_without_position_seconds:
            return False
        if self._started_monotonic is None:
            return True
        turned_seconds = time.monotonic() - age_seconds - self._started_monotonic
        least_seconds = self._config.slowest_rate_share * turned_seconds - self._config.longest_lag_seconds
        return self._motor_count.last_tilt_counts >= self._counts_at_start + self._rate * least_seconds
