"""Where speech attribution learns which tracks were active during an utterance (S5).

Two sources, each reporting ``SpeechTrackActivityCandidate``s for one node and
one audio-time window:

* :class:`StoredTrackActivitySource` reads C2's ``track_activity_intervals`` and
  ``source_trajectory_points`` (through a ``SourceTrajectoryQuery``): activity
  and a position at the utterance time.
* :class:`LiveTrackManagerActivitySource` reads the live ``TrackManager``
  snapshot: a track's span from first to last detection, and its current
  position. Covers tracks whose stored trajectory rows are not written yet: the
  speech pipeline runs seconds behind live, so the live snapshot still covers it.

A position is "solved" only when its ``capability_tier`` is in
``positioned_capability_tiers`` and its range was measured; otherwise it is a
placeholder along a ray (prior / far-field range), which the attributor turns
into a direction instead of a zone-test position: a fabricated range must never
decide a capture-policy zone. A stored point says so itself
(``range_projection_mode``). Live ``TrackState`` does not, so the live source asks
the recent solves the track was built from (``RecentSolveMemory``). When they
disagree or are gone, the position is reported with ``range_doubtful`` set and
both readings of it are tested.

Each candidate carries the track's ``label_category`` (live track, or the stored
intervals' categories via :func:`merged_label_category`) so the attributor can
keep speech off non-speech tracks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

from minimappr.core.range_projection import range_mode_is_unobservable
from minimappr.core.recent_solve_memory import RecentSolveMemory
from minimappr.core.source_trajectory import SourceTrajectoryQuery
from minimappr.object_render.types import ActivityInterval

NANOSECONDS_PER_SECOND = 1_000_000_000
ACTIVITY_SOURCE_STORED_INTERVALS = "stored_track_activity_intervals"
ACTIVITY_SOURCE_LIVE_TRACKS = "live_track_manager"

Vector3 = tuple[float, float, float]
UNKNOWN_LABEL_CATEGORY = "unknown"


@dataclass(frozen=True, slots=True)
class SpeechTrackActivitySourceConfig:
    """``positioned_capability_tiers``: track/solve tiers whose position is a real
    solve (zone test allowed). ``trajectory_point_search_margin_seconds``: solves
    are sparse, so the position lookup window is the utterance widened by this.
    ``live_track_detection_span_seconds``: one detection stands for about one
    classifier window of audio after its event time, so a live track's activity
    runs to ``last_seen_ns`` plus this."""

    positioned_capability_tiers: frozenset[str] = frozenset({"full_3d", "2d"})
    trajectory_point_search_margin_seconds: float = 2.0
    live_track_detection_span_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.trajectory_point_search_margin_seconds < 0.0:
            raise ValueError("trajectory_point_search_margin_seconds must be >= 0")
        if self.live_track_detection_span_seconds < 0.0:
            raise ValueError("live_track_detection_span_seconds must be >= 0")


@dataclass(frozen=True, slots=True)
class SpeechTrackActivityCandidate:
    track_id: str
    activity_intervals: tuple[ActivityInterval, ...]
    # Solved site ENU position near the utterance time (positioned tier only).
    position_site_m: Vector3 | None
    # Range-unobserved placeholder on the bearing ray (site ENU), when no solved position.
    bearing_ray_point_site_m: Vector3 | None
    activity_source: str
    # Taxonomy category of the track's label (None = the source did not say).
    label_category: str | None = None
    # The range was not measured, or may not have been: the talker may be anywhere around the node.
    range_doubtful: bool = False


def merged_label_category(categories: Iterable[str | None]) -> str | None:
    """One category for a track from several observations: the first known
    (non-``unknown``) one, else ``unknown`` if any said so, else None."""
    seen_unknown = False
    for category in categories:
        normalized = (category or "").strip().lower()
        if not normalized:
            continue
        if normalized != UNKNOWN_LABEL_CATEGORY:
            return normalized
        seen_unknown = True
    return UNKNOWN_LABEL_CATEGORY if seen_unknown else None


class SpeechTrackActivitySource(Protocol):
    source_name: str

    async def candidates(self, *, node_id: str, start_ns: int, end_ns: int) -> list[SpeechTrackActivityCandidate]: ...


def _split_position(
    position: Vector3,
    capability_tier: str | None,
    config: SpeechTrackActivitySourceConfig,
    *,
    range_observed: bool = True,
) -> tuple[Vector3 | None, Vector3 | None]:
    if capability_tier in config.positioned_capability_tiers and range_observed:
        return position, None
    return None, position


class StoredTrackActivitySource:
    source_name = ACTIVITY_SOURCE_STORED_INTERVALS

    def __init__(
        self, *, trajectory_query: SourceTrajectoryQuery, config: SpeechTrackActivitySourceConfig = SpeechTrackActivitySourceConfig()
    ) -> None:
        self._trajectory_query = trajectory_query
        self._config = config

    async def candidates(self, *, node_id: str, start_ns: int, end_ns: int) -> list[SpeechTrackActivityCandidate]:
        intervals = await self._trajectory_query.activity_intervals(start_ns=start_ns, end_ns=end_ns)
        # An interval without a node id is a track-level observation (the recorder
        # did not know the node); one tagged with another node was heard elsewhere.
        intervals_by_track: dict[str, list[ActivityInterval]] = {}
        categories_by_track: dict[str, list[str | None]] = {}
        for interval in intervals:
            if interval.node_id is not None and interval.node_id != node_id:
                continue
            intervals_by_track.setdefault(interval.track_id, []).append(
                ActivityInterval(start_ns=int(interval.start_ns), end_ns=int(interval.end_ns))
            )
            categories_by_track.setdefault(interval.track_id, []).append(interval.label_category)
        if not intervals_by_track:
            return []
        margin_ns = int(self._config.trajectory_point_search_margin_seconds * NANOSECONDS_PER_SECOND)
        points = await self._trajectory_query.trajectory_points(
            start_ns=start_ns - margin_ns, end_ns=end_ns + margin_ns, track_ids=sorted(intervals_by_track)
        )
        midpoint_ns = (start_ns + end_ns) // 2
        nearest_geometry_by_track: dict[str, tuple[int, Vector3 | None, Vector3 | None]] = {}
        tracks_with_unmeasured_range: set[str] = set()
        for point in points:
            position, ray_point = _split_position(
                (point.x_m, point.y_m, point.z_m),
                point.capability_tier,
                self._config,
                range_observed=not range_mode_is_unobservable(point.range_projection_mode),
            )
            if position is None:
                tracks_with_unmeasured_range.add(point.track_id)
                # A ray placeholder lies on the reporting node's bearing ray; seen from
                # another node it points nowhere meaningful, so only this node's count.
                if point.reporting_node_id not in (None, node_id):
                    continue
            distance_ns = abs(point.time_ns - midpoint_ns)
            current = nearest_geometry_by_track.get(point.track_id)
            if current is None or distance_ns < current[0]:
                nearest_geometry_by_track[point.track_id] = (distance_ns, position, ray_point)
        candidates = []
        for track_id in sorted(intervals_by_track):
            _, position, ray_point = nearest_geometry_by_track.get(track_id, (0, None, None))
            candidates.append(
                SpeechTrackActivityCandidate(
                    track_id=track_id,
                    activity_intervals=tuple(intervals_by_track[track_id]),
                    position_site_m=position,
                    bearing_ray_point_site_m=ray_point,
                    activity_source=self.source_name,
                    label_category=merged_label_category(categories_by_track[track_id]),
                    range_doubtful=position is None and track_id in tracks_with_unmeasured_range,
                )
            )
        return candidates


class LiveTrackManagerActivitySource:
    source_name = ACTIVITY_SOURCE_LIVE_TRACKS

    def __init__(
        self,
        *,
        track_manager: Any,
        recent_solves_getter: Callable[[], RecentSolveMemory | None],
        config: SpeechTrackActivitySourceConfig = SpeechTrackActivitySourceConfig(),
    ) -> None:
        self._track_manager = track_manager
        self._recent_solves_getter = recent_solves_getter
        self._config = config

    async def candidates(self, *, node_id: str, start_ns: int, end_ns: int) -> list[SpeechTrackActivityCandidate]:
        span_ns = int(self._config.live_track_detection_span_seconds * NANOSECONDS_PER_SECOND)
        candidates = []
        for track in await self._track_manager.snapshot():
            # Only tracks this node contributed to can have produced its utterance.
            if node_id not in (track.contributor_node_ids or []):
                continue
            interval = ActivityInterval(start_ns=int(track.first_seen_ns), end_ns=int(track.last_seen_ns) + span_ns)
            if not interval.overlaps(start_ns, end_ns):
                continue
            position = tuple(float(value) for value in track.position_m)
            some_measured, some_unmeasured = self._ranges_behind_position(track.id, start_ns=start_ns)
            solved, ray_point = _split_position(
                position, track.capability_tier, self._config, range_observed=some_measured or not some_unmeasured
            )
            candidates.append(
                SpeechTrackActivityCandidate(
                    track_id=track.id,
                    activity_intervals=(interval,),
                    position_site_m=solved,
                    bearing_ray_point_site_m=ray_point,
                    activity_source=self.source_name,
                    label_category=merged_label_category((track.label_category,)),
                    range_doubtful=solved is None or some_unmeasured or not some_measured,
                )
            )
        return sorted(candidates, key=lambda candidate: candidate.track_id)

    def _ranges_behind_position(self, track_id: str, *, start_ns: int) -> tuple[bool, bool]:
        """Whether any solve behind the track's current position measured its range, and whether
        any did not: those since shortly before the utterance, else the latest. Neither = unknown."""
        recent_solves = self._recent_solves_getter()
        solves = recent_solves.solves_of_track(track_id) if recent_solves is not None else []
        margin_ns = int(self._config.trajectory_point_search_margin_seconds * NANOSECONDS_PER_SECOND)
        behind_position = [solve for solve in solves if solve.last_time_ns >= start_ns - margin_ns] or solves[-1:]
        return (
            any(solve.range_observed for solve in behind_position),
            any(not solve.range_observed for solve in behind_position),
        )
