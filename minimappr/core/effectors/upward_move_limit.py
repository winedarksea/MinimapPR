"""Keeps every upward move clear of the top, where the camera flips over.

One rule for all of them: a held button, a click, an aim, Follow. The camera tells its position 0.2 to 1.2 s
late, so this reckons with the highest place where the motor can be by now (``HighestPossibleTilt``), and
leaves time for the Stop. A mover the server does not know, such as the camera's own app, shows only in the
next answer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from minimappr.core.effectors.base import EffectorDriverError
from minimappr.core.effectors.closed_loop_slew import TILT_AXIS
from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.reolink_http import PtzDirection
from minimappr.core.effectors.upward_reach import UpwardReach

NEAR_THE_TOP = "near_the_top"
POSITION_UNKNOWN = "position_unknown"
UPWARD = {PtzDirection.UP, PtzDirection.LEFT_UP, PtzDirection.RIGHT_UP}


class UpwardMoveRefused(EffectorDriverError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason, reason=reason)


@dataclass(frozen=True, slots=True)
class UpwardMoveConfig:
    # Without a position by then, nothing is started. Measured: median 0.32 s, longest 1.2 s.
    first_position_limit_seconds: float = 1.5
    # Whoever moves the camera from elsewhere is unseen until the next answer.
    longest_without_position_seconds: float = 2.5
    # The motor turns at least at this share of its measured rate; it needs a moment to speed up.
    slowest_rate_share: float = 0.8
    # Positions that lag further behind the ordered move than the motor turns in this time are wrong.
    longest_lag_seconds: float = 1.0
    # So many accepted upward moves without a trace in the position: it is no news of where the camera is.
    # The shortest pulse can turn out as nothing once.
    unseen_moves_limit: int = 2
    check_seconds: float = 0.05
    # An aim waits so long for its own last move to show in the position before it goes up again.
    clear_limit_seconds: float = 6.0
    clear_check_seconds: float = 0.1


class UpwardMoveLimit:
    """Of one move. Create it right before the start."""

    def __init__(self, motor_count: MotorCountMonitor, *, speed: int, config: UpwardMoveConfig, reach: UpwardReach) -> None:
        self._motor_count, self._speed, self._config, self._reach = motor_count, speed, config, reach
        self._started_monotonic: float | None = None
        self._counts_at_start = motor_count.last_tilt_counts

    def motor_started(self) -> None:
        """Call when the camera has accepted the start: it turns at least since now."""
        self._started_monotonic = time.monotonic()

    def seconds_left(self) -> float:
        """How long the motor may still go up at this speed before it must be told to stop."""
        highest_counts = self._motor_count.highest_possible_tilt(time.monotonic())
        return 0.0 if highest_counts is None else self._reach.seconds_left(highest_counts, self._speed)

    def why_not_start(self) -> str | None:
        if self._is_position_too_old() or self._motor_count.unseen_upward_moves >= self._config.unseen_moves_limit:
            return POSITION_UNKNOWN
        return None if self.seconds_left() >= self._reach.config.shortest_start_seconds else NEAR_THE_TOP

    def why_not_go_on(self) -> str | None:
        if self._is_position_too_old() or self._lags_behind():
            return POSITION_UNKNOWN
        return None if self.seconds_left() > 0.0 else NEAR_THE_TOP

    def is_height_uncertain(self) -> bool:
        """The last moves may still show in the position, and the height go down with that."""
        highest_counts = self._motor_count.highest_possible_tilt(time.monotonic())
        return highest_counts is not None and highest_counts > self._motor_count.last_tilt_counts

    def _is_position_too_old(self) -> bool:
        age_seconds = self._motor_count.seconds_since_position(time.monotonic())
        return age_seconds > self._config.longest_without_position_seconds

    def _lags_behind(self) -> bool:
        if self._started_monotonic is None:
            return False
        now = time.monotonic()
        turned_seconds = now - self._motor_count.seconds_since_position(now) - self._started_monotonic
        least_seconds = self._config.slowest_rate_share * turned_seconds - self._config.longest_lag_seconds
        least_counts = self._counts_at_start + TILT_AXIS.rate(self._speed) * least_seconds
        return self._motor_count.last_tilt_counts < least_counts
