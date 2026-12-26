"""Notices when a camera's motor count changes more than the motor can have turned.

An RLC-823S1 once shifted its pan count by about 480 (108 degrees) in the middle
of a turn, some hours after a power cut. Everything that relates counts to
directions was wrong from then on, and the aiming loop "corrected" the head away
from its target. A blocked head whose count runs on cannot be seen here; only a
look at a known tag shows that.
"""

from __future__ import annotations

from dataclasses import dataclass

from minimappr.core.effectors.closed_loop_slew import PAN_AXIS, TILT_AXIS, PtzAxis
from minimappr.core.effectors.reolink_http import ReolinkPosition


@dataclass(frozen=True, slots=True)
class MotorCountMonitorConfig:
    # Measured motor speeds repeat to within a few percent.
    speed_margin: float = 1.15
    # A count can be this much older or newer than the time between two answers suggests:
    # requests take 0.2 to 0.45 s, and a status poll can overlap with the aiming loop's reads.
    answer_age_spread_seconds: float = 0.35
    # The camera may still act on a command, or coast, this long after it was answered.
    command_tail_seconds: float = 0.8
    moving_slack_counts: int = 40
    resting_slack_counts: int = 6


class MotorCountMonitor:
    def __init__(self, config: MotorCountMonitorConfig | None = None) -> None:
        self._config = config or MotorCountMonitorConfig()
        self._last: tuple[ReolinkPosition, float] | None = None
        self._moving = False
        self._active_until = float("-inf")
        self._fastest_speed = 0
        self.jumped = False

    def movement_started(self, speed: int) -> None:
        """Call before the request is sent: the camera may obey one whose answer is lost."""
        self._moving = True
        self._fastest_speed = max(self._fastest_speed, speed)

    def movement_stopped(self, now: float) -> None:
        self._moving = False
        self._active_until = now + self._config.command_tail_seconds

    def trust_again(self) -> None:
        self.jumped = False

    def observe(self, position: ReolinkPosition, now: float) -> bool:
        """True when this reading cannot follow from the last one."""
        previous, self._last = self._last, (position, now)
        active = self._moving or (previous is not None and self._active_until >= previous[1])
        speed = self._fastest_speed
        if not self._moving and now >= self._active_until:
            self._fastest_speed = 0
        if previous is None:
            return False
        last_position, last_seen = previous
        jumped = any(
            abs(axis.error(before, after)) > self._largest_change(axis, active, speed, now - last_seen)
            for axis, before, after in (
                (PAN_AXIS, last_position.pan_counts, position.pan_counts),
                (TILT_AXIS, last_position.tilt_counts, position.tilt_counts),
            )
        )
        self.jumped = self.jumped or jumped
        return jumped

    def _largest_change(self, axis: PtzAxis, active: bool, speed: int, seconds: float) -> float:
        if not active:
            return self._config.resting_slack_counts
        turning_seconds = seconds + self._config.answer_age_spread_seconds
        return self._config.moving_slack_counts + self._config.speed_margin * axis.rate(speed) * turning_seconds
