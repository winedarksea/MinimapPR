"""Read side of the live trajectories (M8): stored points + activity for a render window.

``StorageSourceTrajectoryQuery`` implements the C2 ``SourceTrajectoryQuery``
protocol over ``Storage``. ``live_track_trajectories_for_window`` groups one
window's rows per track and converts them to R5's ``TimedSitePosition`` /
``ActivityInterval`` inputs for ``source_trajectory_from_site_positions``.

``distance_observed`` comes from each point's stored ``range_projection_mode``:
an unobservable mode (asymptotic, grid boundary, bearing-projected) placed the
position at a prior / far-field range, so only its direction is real. An
untagged solve (None) counts as observed, the same rule the COP display mode
uses (``models.spatial_display_mode_for_detection``).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from minimappr.core.range_projection import range_mode_is_unobservable
from minimappr.core.source_trajectory import SourceTrajectoryPoint, TrackActivityInterval
from minimappr.object_render.listener_frame_trajectories import TimedSitePosition
from minimappr.object_render.types import ActivityInterval

# Row cap per query (the storage default); a window that hits it is reported
# truncated rather than silently cut.
DEFAULT_TRAJECTORY_QUERY_ROW_LIMIT = 100_000


def trajectory_point_distance_observed(point: SourceTrajectoryPoint) -> bool:
    return not range_mode_is_unobservable(point.range_projection_mode)


def timed_site_position_from_trajectory_point(point: SourceTrajectoryPoint) -> TimedSitePosition:
    return TimedSitePosition(
        time_ns=int(point.time_ns),
        position_site_m=(float(point.x_m), float(point.y_m), float(point.z_m)),
        distance_observed=trajectory_point_distance_observed(point),
    )


def activity_interval_from_track_activity(interval: TrackActivityInterval) -> ActivityInterval:
    return ActivityInterval(start_ns=int(interval.start_ns), end_ns=int(interval.end_ns))


class StorageSourceTrajectoryQuery:
    """``SourceTrajectoryQuery`` over the C2 storage methods."""

    def __init__(self, storage: Any, *, row_limit: int = DEFAULT_TRAJECTORY_QUERY_ROW_LIMIT) -> None:
        self._storage = storage
        self.row_limit = row_limit

    async def trajectory_points(
        self, *, start_ns: int, end_ns: int, track_ids: Sequence[str] | None = None
    ) -> list[SourceTrajectoryPoint]:
        return await self._storage.query_source_trajectory_points(
            start_ns=start_ns, end_ns=end_ns, track_ids=track_ids, limit=self.row_limit
        )

    async def activity_intervals(
        self, *, start_ns: int, end_ns: int, track_ids: Sequence[str] | None = None
    ) -> list[TrackActivityInterval]:
        return await self._storage.query_track_activity_intervals(
            start_ns=start_ns, end_ns=end_ns, track_ids=track_ids, limit=self.row_limit
        )


@dataclass(frozen=True, slots=True)
class LiveTrackTrajectoryWindow:
    """One track's live trajectory inside a render window, in R5 input types."""

    track_id: str
    positions: tuple[TimedSitePosition, ...]
    activity_intervals: tuple[ActivityInterval, ...]
    # Label/category of the activity interval with the most audible time (None: never classified).
    label: str | None
    label_category: str | None
    reporting_node_ids: tuple[str, ...]
    observed_distance_point_count: int


@dataclass(frozen=True, slots=True)
class LiveTrajectoryWindowResult:
    tracks: tuple[LiveTrackTrajectoryWindow, ...]
    # A query hit its row limit: the window holds more rows than were read.
    points_truncated: bool
    intervals_truncated: bool


def _dominant_label(intervals: Sequence[TrackActivityInterval]) -> tuple[str | None, str | None]:
    duration_by_label: dict[tuple[str, str | None], int] = defaultdict(int)
    for interval in intervals:
        if interval.label is not None:
            duration_by_label[(interval.label, interval.label_category)] += interval.end_ns - interval.start_ns
    if not duration_by_label:
        return None, None
    # Ties break on the label text so the result is deterministic.
    return max(duration_by_label.items(), key=lambda item: (item[1], item[0][0]))[0]


async def live_track_trajectories_for_window(
    query: StorageSourceTrajectoryQuery,
    *,
    start_ns: int,
    end_ns: int,
    track_ids: Sequence[str] | None = None,
    node_ids: Sequence[str] | None = None,
) -> LiveTrajectoryWindowResult:
    """Per-track points + activity in ``[start_ns, end_ns)``.

    ``node_ids`` keeps tracks with at least one point reported by one of those
    nodes (all of that track's points are kept: a track heard by a listed node
    is in the recording even when another node reported some of its fixes).
    A track with activity but no point in the window is left out: it has no
    position to render.
    """
    points = await query.trajectory_points(start_ns=start_ns, end_ns=end_ns, track_ids=track_ids)
    intervals = await query.activity_intervals(start_ns=start_ns, end_ns=end_ns, track_ids=track_ids)
    points_by_track: dict[str, list[SourceTrajectoryPoint]] = defaultdict(list)
    for point in points:
        points_by_track[point.track_id].append(point)
    intervals_by_track: dict[str, list[TrackActivityInterval]] = defaultdict(list)
    for interval in intervals:
        intervals_by_track[interval.track_id].append(interval)
    wanted_nodes = None if node_ids is None else frozenset(node_ids)
    tracks: list[LiveTrackTrajectoryWindow] = []
    for track_id in sorted(points_by_track):
        track_points = sorted(points_by_track[track_id], key=lambda point: point.time_ns)
        reporting_nodes = tuple(sorted({point.reporting_node_id for point in track_points if point.reporting_node_id}))
        if wanted_nodes is not None and wanted_nodes.isdisjoint(reporting_nodes):
            continue
        track_intervals = sorted(intervals_by_track.get(track_id, ()), key=lambda interval: interval.start_ns)
        label, label_category = _dominant_label(track_intervals)
        positions = tuple(timed_site_position_from_trajectory_point(point) for point in track_points)
        tracks.append(
            LiveTrackTrajectoryWindow(
                track_id=track_id,
                positions=positions,
                activity_intervals=tuple(activity_interval_from_track_activity(item) for item in track_intervals),
                label=label,
                label_category=label_category,
                reporting_node_ids=reporting_nodes,
                observed_distance_point_count=sum(1 for position in positions if position.distance_observed),
            )
        )
    return LiveTrajectoryWindowResult(
        tracks=tuple(tracks),
        points_truncated=len(points) >= query.row_limit,
        intervals_truncated=len(intervals) >= query.row_limit,
    )
