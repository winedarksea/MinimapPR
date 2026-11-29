"""Where speech attribution learns which tracks were active during an utterance (S5).

Two sources, each reporting ``SpeechTrackActivityCandidate``s for one node and
one audio-time window:

* :class:`StoredTrackActivitySource` reads C2's ``track_activity_intervals`` and
  ``source_trajectory_points`` (through a ``SourceTrajectoryQuery``): activity
  and a position at the utterance time.
* :class:`LiveTrackManagerActivitySource` reads the live ``TrackManager``
  snapshot: a track's span from first to last detection, and its current
  position. Needed because the C2 recorder is a no-op until M8 lands, and the
  speech pipeline runs seconds behind live, so the live snapshot still covers it.

A position is "solved" only when its ``capability_tier`` is in
``positioned_capability_tiers``; other tiers store a placeholder point along
the bearing ray (range unobservable), which the attributor turns into a bearing
from the node instead of a zone-test position.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from minimappr.core.source_trajectory import SourceTrajectoryPoint, SourceTrajectoryQuery, TrackActivityInterval
from minimappr.object_render.types import ActivityInterval

NANOSECONDS_PER_SECOND = 1_000_000_000
ACTIVITY_SOURCE_STORED_INTERVALS = "stored_track_activity_intervals"
ACTIVITY_SOURCE_LIVE_TRACKS = "live_track_manager"

Vector3 = tuple[float, float, float]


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


class SpeechTrackActivitySource(Protocol):
    source_name: str

    async def candidates(self, *, node_id: str, start_ns: int, end_ns: int) -> list[SpeechTrackActivityCandidate]: ...


class StorageSourceTrajectoryQuery:
    """``SourceTrajectoryQuery`` over ``Storage``'s C2 methods (until M8's query module)."""

    def __init__(self, storage: Any) -> None:
        self._storage = storage

    async def trajectory_points(
        self, *, start_ns: int, end_ns: int, track_ids: Sequence[str] | None = None
    ) -> list[SourceTrajectoryPoint]:
        return await self._storage.query_source_trajectory_points(start_ns=start_ns, end_ns=end_ns, track_ids=track_ids)

    async def activity_intervals(
        self, *, start_ns: int, end_ns: int, track_ids: Sequence[str] | None = None
    ) -> list[TrackActivityInterval]:
        return await self._storage.query_track_activity_intervals(start_ns=start_ns, end_ns=end_ns, track_ids=track_ids)


def _split_position(
    position: Vector3, capability_tier: str | None, config: SpeechTrackActivitySourceConfig
) -> tuple[Vector3 | None, Vector3 | None]:
    if capability_tier in config.positioned_capability_tiers:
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
        for interval in intervals:
            if interval.node_id is not None and interval.node_id != node_id:
                continue
            intervals_by_track.setdefault(interval.track_id, []).append(
                ActivityInterval(start_ns=int(interval.start_ns), end_ns=int(interval.end_ns))
            )
        if not intervals_by_track:
            return []
        margin_ns = int(self._config.trajectory_point_search_margin_seconds * NANOSECONDS_PER_SECOND)
        points = await self._trajectory_query.trajectory_points(
            start_ns=start_ns - margin_ns, end_ns=end_ns + margin_ns, track_ids=sorted(intervals_by_track)
        )
        midpoint_ns = (start_ns + end_ns) // 2
        nearest_point_by_track: dict[str, SourceTrajectoryPoint] = {}
        for point in points:
            current = nearest_point_by_track.get(point.track_id)
            if current is None or abs(point.time_ns - midpoint_ns) < abs(current.time_ns - midpoint_ns):
                nearest_point_by_track[point.track_id] = point
        candidates = []
        for track_id in sorted(intervals_by_track):
            point = nearest_point_by_track.get(track_id)
            position, ray_point = (
                _split_position((point.x_m, point.y_m, point.z_m), point.capability_tier, self._config)
                if point is not None
                else (None, None)
            )
            candidates.append(
                SpeechTrackActivityCandidate(
                    track_id=track_id,
                    activity_intervals=tuple(intervals_by_track[track_id]),
                    position_site_m=position,
                    bearing_ray_point_site_m=ray_point,
                    activity_source=self.source_name,
                )
            )
        return candidates


class LiveTrackManagerActivitySource:
    source_name = ACTIVITY_SOURCE_LIVE_TRACKS

    def __init__(self, *, track_manager: Any, config: SpeechTrackActivitySourceConfig = SpeechTrackActivitySourceConfig()) -> None:
        self._track_manager = track_manager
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
            solved, ray_point = _split_position(position, track.capability_tier, self._config)
            candidates.append(
                SpeechTrackActivityCandidate(
                    track_id=track.id,
                    activity_intervals=(interval,),
                    position_site_m=solved,
                    bearing_ray_point_site_m=ray_point,
                    activity_source=self.source_name,
                )
            )
        return sorted(candidates, key=lambda candidate: candidate.track_id)
