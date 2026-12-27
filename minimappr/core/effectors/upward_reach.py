"""How high the camera can go at which speed and still be stopped below the top."""

from __future__ import annotations

from dataclasses import dataclass

# What the motor may exceed its measured rates by. They repeat to within a few percent.
MOTOR_SPEED_MARGIN = 1.15


@dataclass(frozen=True, slots=True)
class UpwardReachConfig:
    """Together the longest way from the last moment for a Stop until the motor rests. Each one is at least
    the longest seen on an RLC-823S1 (2026-12-27, 356 Stops), because they can all come at once."""

    # Below the flip at 460: where the camera rests at the very highest.
    highest_rest_counts: int = 450
    # The height is checked every 0.05 s; a busy server is later.
    longest_check_seconds: float = 0.1
    # Until a Stop is answered. The camera obeys it at the latest then. Longest: 1.11 s.
    slowest_stop_seconds: float = 1.15
    # It turns on after that answer. Longest: 0.16 s (at slow speed one count is 0.05 s, so 0.1 to 0.2).
    coasting_seconds: float = 0.2
    # Going up may begin so long before the start is answered (seen: 0.1 s), and no move is worth less.
    shortest_start_seconds: float = 0.5
    speed_margin: float = MOTOR_SPEED_MARGIN
    slowest_speed: int = 1

    @property
    def stop_seconds(self) -> float:
        return self.longest_check_seconds + self.slowest_stop_seconds + self.coasting_seconds


class UpwardReach:
    def __init__(self, axis, config: UpwardReachConfig | None = None) -> None:
        """``axis``: the ``PtzAxis`` for tilt."""
        self._axis, self.config = axis, config or UpwardReachConfig()

    def seconds_left(self, highest_counts: float, speed: int) -> float:
        return (self.end_counts(speed) - highest_counts) / self._fastest_rate(speed)

    def end_counts(self, speed: int) -> float:
        """Where a move at this speed is told to stop at the latest. It rests higher, typically by 0.4 s of travel."""
        return self.config.highest_rest_counts - self.config.stop_seconds * self._fastest_rate(speed)

    def start_counts(self, speed: int) -> float:
        """From above this, no move starts at this speed."""
        return self.end_counts(speed) - self.config.shortest_start_seconds * self._fastest_rate(speed)

    @property
    def highest_aim_counts(self) -> int:
        """Higher targets cannot be corrected from below, not even at the slowest speed."""
        return int(self.start_counts(self.config.slowest_speed))

    def _fastest_rate(self, speed: int) -> float:
        return self.config.speed_margin * self._axis.rate(speed)
