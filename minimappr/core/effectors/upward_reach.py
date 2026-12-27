"""How high the camera can go at which speed and still be stopped below the top."""

from __future__ import annotations

from dataclasses import dataclass

# What the motor may exceed its measured rates by. They repeat to within a few percent.
MOTOR_SPEED_MARGIN = 1.15


@dataclass(frozen=True, slots=True)
class UpwardReachConfig:
    # From the decision to stop until the motor rests. The slowest Stop took 1.1 s to its answer.
    stop_seconds: float = 1.0
    # A start needs this until it is answered (measured 0.37 to 0.77 s) and is not worth less.
    shortest_start_seconds: float = 0.5
    speed_margin: float = MOTOR_SPEED_MARGIN
    slowest_speed: int = 1


class UpwardReach:
    def __init__(self, axis, config: UpwardReachConfig | None = None) -> None:
        """``axis``: a ``PtzAxis`` with ``highest_counts``."""
        self._axis, self.config = axis, config or UpwardReachConfig()

    def seconds_left(self, highest_counts: float, speed: int) -> float:
        return (self._axis.highest_counts - highest_counts) / self._fastest_rate(speed) - self.config.stop_seconds

    def end_counts(self, speed: int) -> float:
        """Where a move at this speed must be told to stop at the latest."""
        return self._axis.highest_counts - self.config.stop_seconds * self._fastest_rate(speed)

    def start_counts(self, speed: int) -> float:
        """From above this, no move starts at this speed."""
        return self.end_counts(speed) - self.config.shortest_start_seconds * self._fastest_rate(speed)

    @property
    def highest_aim_counts(self) -> int:
        """Higher targets cannot be corrected from below, not even at the slowest speed."""
        return int(self.start_counts(self.config.slowest_speed))

    def _fastest_rate(self, speed: int) -> float:
        return self.config.speed_margin * self._axis.rate(speed)
