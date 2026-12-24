"""Recent localized solves, including those that never reach a track (in memory, bounded).

A single array's far-field solve gives a direction and no range, so the tracker never sees it.
Speech capture still has to know that somebody may be talking in that direction
(``speech_untracked_directions.py``), and whether a track's position was ever measured or is a
placeholder on a ray (``speech_track_activity_sources.py``). ``PositionObservationPipeline``
fills this for both ingest paths; nothing here is stored or sent.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from minimappr.core.position_observation import PositionObservation

Vector3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class RecentSolveMemoryConfig:
    """``max_entries`` (~0.5 kB each) must span the wait between a solve and the transcription
    of the speech it belongs to: at 16 solves per second, 4096 last over 4 minutes."""

    max_entries: int = 4096

    def __post_init__(self) -> None:
        if self.max_entries < 1:
            raise ValueError("max_entries must be >= 1")


@dataclass(slots=True)
class RecentSolve:
    solve_id: str
    reporting_node_id: str
    sensor_ids: frozenset[str]
    first_time_ns: int
    last_time_ns: int
    # Solved position, or a placeholder on the ray from ``ray_origin_m`` when the range was not observed.
    position_m: Vector3
    ray_origin_m: Vector3 | None
    range_observed: bool
    track_id: str | None = None
    # Every category its classifications gave; empty until (unless) one arrives.
    label_categories: set[str] = field(default_factory=set)

    def is_near(self, *, start_ns: int, end_ns: int, margin_ns: int) -> bool:
        return self.first_time_ns <= end_ns + margin_ns and self.last_time_ns >= start_ns - margin_ns


class RecentSolveMemory:
    def __init__(self, config: RecentSolveMemoryConfig = RecentSolveMemoryConfig()) -> None:
        self._config = config
        self._solves: OrderedDict[str, RecentSolve] = OrderedDict()

    def remember(self, observation: "PositionObservation") -> None:
        times_ns = (observation.event_time_ns, observation.window_center_time_ns)
        solve = RecentSolve(
            solve_id=observation.solve_id,
            reporting_node_id=observation.reporting_node_id,
            sensor_ids=frozenset(observation.contributing_sensor_ids),
            first_time_ns=min(times_ns),
            last_time_ns=max(times_ns),
            position_m=observation.position_m,
            ray_origin_m=observation.ray_origin_m,
            range_observed=observation.range_observed,
        )
        known = self._solves.get(solve.solve_id)
        if known is not None:
            if solve.range_observed or not known.range_observed:
                return
            # A covering render repeats its event's solve; the delivery that admits it has no range counts.
            solve.track_id, solve.label_categories = known.track_id, known.label_categories
        self._solves[solve.solve_id] = solve
        while len(self._solves) > self._config.max_entries:
            self._solves.popitem(last=False)

    def note_track(self, solve_id: str | None, track_id: str) -> None:
        solve = self._solves.get(solve_id) if solve_id is not None else None
        if solve is not None:
            solve.track_id = track_id

    def note_label_category(self, solve_id: str | None, label_category: str) -> None:
        solve = self._solves.get(solve_id) if solve_id is not None else None
        if solve is not None:
            solve.label_categories.add(label_category)

    def solves_near(self, *, start_ns: int, end_ns: int, margin_ns: int) -> list[RecentSolve]:
        return [
            solve for solve in self._solves.values() if solve.is_near(start_ns=start_ns, end_ns=end_ns, margin_ns=margin_ns)
        ]

    def solves_of_track(self, track_id: str) -> list[RecentSolve]:
        """Oldest first."""
        return sorted(
            (solve for solve in self._solves.values() if solve.track_id == track_id), key=lambda solve: solve.last_time_ns
        )
