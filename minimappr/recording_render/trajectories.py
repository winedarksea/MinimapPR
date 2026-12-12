"""Where a recording render's source trajectories come from (injectable).

The renderer asks a ``SourceTrajectoryProvider`` for node-local
``SourceTrajectory`` objects; it never reads tracks itself. Providers:

* ``LiveTrackSourceTrajectoryProvider``: live tracker output stored during the
  recording. Per track, positions come from C2's ``source_trajectory_points``
  (tier ``source_trajectory_points``) or, for tracks that have no persisted
  points (sessions recorded before the trajectory recorder), from the track's
  detection waypoints (tier ``detection_waypoints``). Activity comes from
  ``track_activity_intervals``, else from detection report windows, else from
  the padded span of the position samples. Every choice is recorded per track
  in ``TrajectoryProviderResult.track_sources``; nothing is silently dropped
  (skipped tracks are listed in ``notes``).
* ``InjectedSourceTrajectoryProvider``: fixed trajectories (tests inject ground
  truth).
* ``recording_trajectory_sources``: M7's offline localizer (the default) and the
  policy that chooses between it and the live tracks.

Site ENU positions become node-local through R5
(``source_trajectory_from_site_positions``); the listener is the node itself.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from minimappr.core.object_recording_config import ObjectRecordingConfig
from minimappr.core.range_projection import range_mode_is_unobservable
from minimappr.core.source_trajectory import TrackActivityInterval
from minimappr.core.source_trajectory_query import timed_site_position_from_trajectory_point
from minimappr.object_render.listener_frame_trajectories import (
    NodePose,
    TimedSitePosition,
    source_trajectory_from_site_positions,
)
from minimappr.object_render.types import ActivityInterval, SourceTrajectory, TrajectoryOrigin

NANOSECONDS_PER_SECOND = 1_000_000_000
TRACK_SOURCE_TRAJECTORY_POINTS = "source_trajectory_points"
TRACK_SOURCE_DETECTION_WAYPOINTS = "detection_waypoints"
ACTIVITY_SOURCE_ACTIVITY_INTERVALS = "track_activity_intervals"
ACTIVITY_SOURCE_REPORT_WINDOWS = "detection_report_windows"
ACTIVITY_SOURCE_PADDED_SAMPLE_SPAN = "padded_sample_span"


@dataclass(frozen=True, slots=True)
class LiveTrajectorySourceConfig:
    """Constants of the live-track trajectory provider.

    - ``activity_padding_seconds``: when a track has no stored activity
      interval, it is treated as active from its first to its last position
      sample widened by this much on each side (a lone detection still covers
      one BirdNET-scale window).

    ``distance_observed`` of a stored point is M8's rule
    (``source_trajectory_query.trajectory_point_distance_observed``: the solve's
    ``range_projection_mode``), not a node count, so the render and the
    trajectory query agree (a near-field single-tetra solve can refine range; a
    multi-node far-field solve can still be bearing-projected).
    """

    activity_padding_seconds: float = 1.5

    def __post_init__(self) -> None:
        if self.activity_padding_seconds < 0.0:
            raise ValueError("activity_padding_seconds must be >= 0")


@dataclass(frozen=True, slots=True, eq=False)
class TrajectoryRequest:
    node_id: str
    node_pose: NodePose | None
    start_time_ns: int
    end_time_ns: int
    object_recording_config: ObjectRecordingConfig | None = None
    # The node's render audio (``recording_render.node_render_audio.NodeRenderAudio``) and
    # capsule geometry: audio-derived providers (the offline localizer) need them.
    node_audio: Any = None
    microphone_positions_node_local_m: Any = None


@dataclass(frozen=True, slots=True)
class TrajectoryProviderResult:
    provider_kind: str
    trajectories: tuple[SourceTrajectory, ...]
    # source_id -> {"positions": tier, "activity": tier}
    track_sources: dict[str, dict[str, str]] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


class SourceTrajectoryProvider(Protocol):
    provider_kind: str

    async def source_trajectories(self, request: TrajectoryRequest) -> TrajectoryProviderResult: ...


class InjectedSourceTrajectoryProvider:
    """Returns fixed node-local trajectories (ground truth, offline localizer output)."""

    provider_kind = "injected"

    def __init__(self, trajectories: Sequence[SourceTrajectory]) -> None:
        self._trajectories = tuple(trajectories)

    async def source_trajectories(self, request: TrajectoryRequest) -> TrajectoryProviderResult:
        own = tuple(t for t in self._trajectories if t.node_id == request.node_id)
        foreign = len(self._trajectories) - len(own)
        notes = (f"{foreign} injected trajectories belong to other nodes and were not rendered",) if foreign else ()
        return TrajectoryProviderResult(self.provider_kind, own, notes=notes)


@dataclass(slots=True)
class _TrackPositions:
    positions: list[TimedSitePosition]
    position_source: str
    report_windows: list[ActivityInterval] = field(default_factory=list)
    label: str | None = None


class LiveTrackSourceTrajectoryProvider:
    """Live tracker output stored during the recording -> node-local trajectories."""

    provider_kind = "live_track"

    def __init__(self, storage: Any, config: LiveTrajectorySourceConfig | None = None) -> None:
        self._storage = storage
        self._config = config or LiveTrajectorySourceConfig()

    async def source_trajectories(self, request: TrajectoryRequest) -> TrajectoryProviderResult:
        if self._storage is None:
            return TrajectoryProviderResult(self.provider_kind, (), notes=("no storage: no live tracks",))
        tracks = await self._track_positions(request.start_time_ns, request.end_time_ns)
        if not tracks:
            return TrajectoryProviderResult(self.provider_kind, ())
        if request.node_pose is None:
            return TrajectoryProviderResult(
                self.provider_kind,
                (),
                notes=(f"node {request.node_id!r} has no site pose; {len(tracks)} live tracks not rendered",),
            )
        stored_intervals = await self._storage.query_track_activity_intervals(
            start_ns=request.start_time_ns, end_ns=request.end_time_ns
        )
        intervals_by_track: dict[str, list[TrackActivityInterval]] = defaultdict(list)
        for interval in stored_intervals:
            intervals_by_track[interval.track_id].append(interval)

        trajectories: list[SourceTrajectory] = []
        track_sources: dict[str, dict[str, str]] = {}
        notes: list[str] = []
        for track_id, track in sorted(tracks.items()):
            stored = intervals_by_track.get(track_id, [])
            activity, activity_source = self._activity_for_track(track, stored)
            label = track.label or next((i.label for i in stored if i.label), None)
            category = next((i.label_category for i in stored if i.label_category), None)
            try:
                trajectory = source_trajectory_from_site_positions(
                    source_id=track_id,
                    track_id=track_id,
                    origin=TrajectoryOrigin.LIVE_TRACK,
                    positions=track.positions,
                    activity_intervals=activity,
                    node_pose=request.node_pose,
                    label=label,
                    label_category=category,
                )
            except ValueError as exc:
                notes.append(f"track {track_id!r} not rendered: {exc}")
                continue
            trajectories.append(trajectory)
            track_sources[track_id] = {"positions": track.position_source, "activity": activity_source}
        return TrajectoryProviderResult(self.provider_kind, tuple(trajectories), track_sources, tuple(notes))

    async def _track_positions(self, start_ns: int, end_ns: int) -> dict[str, _TrackPositions]:
        points = await self._storage.query_source_trajectory_points(start_ns=start_ns, end_ns=end_ns)
        tracks: dict[str, _TrackPositions] = {}
        for point in points:
            entry = tracks.setdefault(point.track_id, _TrackPositions([], TRACK_SOURCE_TRAJECTORY_POINTS))
            entry.positions.append(timed_site_position_from_trajectory_point(point))
        for row in await self._storage.query_tracks_in_window(start_ns, end_ns):
            track_id = str(row["track_id"])
            if track_id in tracks:
                if not tracks[track_id].label:
                    tracks[track_id].label = str(row.get("label") or "") or None
                continue
            detections = await self._storage.query_detections_for_track(track_id, start_ns, end_ns)
            waypoint_track = _track_from_detections(detections)
            if waypoint_track.positions:
                waypoint_track.label = str(row.get("label") or "") or None
                tracks[track_id] = waypoint_track
        return tracks

    def _activity_for_track(
        self, track: _TrackPositions, stored: list[TrackActivityInterval]
    ) -> tuple[tuple[ActivityInterval, ...], str]:
        if stored:
            return tuple(ActivityInterval(i.start_ns, i.end_ns) for i in stored), ACTIVITY_SOURCE_ACTIVITY_INTERVALS
        if track.report_windows:
            return tuple(track.report_windows), ACTIVITY_SOURCE_REPORT_WINDOWS
        padding_ns = round(self._config.activity_padding_seconds * NANOSECONDS_PER_SECOND)
        times = [position.time_ns for position in track.positions]
        return (ActivityInterval(min(times) - padding_ns, max(times) + padding_ns),), ACTIVITY_SOURCE_PADDED_SAMPLE_SPAN


def _track_from_detections(detections: Sequence[dict[str, Any]]) -> _TrackPositions:
    """Detection rows -> site positions at their report-window edges (or TOA) + report windows."""
    track = _TrackPositions([], TRACK_SOURCE_DETECTION_WAYPOINTS)
    for detection in detections:
        # An unlocalized detection has no position; placing it at the site
        # origin would render a fabricated direction, so it contributes nothing.
        if detection.get("x") is None or detection.get("y") is None:
            continue
        # z None = a 2-D solve (ground plane), the COP convention.
        position = (float(detection["x"]), float(detection["y"]), float(detection.get("z") or 0.0))
        distance_observed = _detection_distance_observed(detection)
        window_start = _optional_int(detection.get("report_window_start_ns"))
        window_end = _optional_int(detection.get("report_window_end_ns"))
        if window_start is not None and window_end is not None and window_end > window_start:
            track.report_windows.append(ActivityInterval(window_start, window_end))
            track.positions.append(TimedSitePosition(window_start, position, distance_observed=distance_observed))
            track.positions.append(TimedSitePosition(window_end - 1, position, distance_observed=distance_observed))
            continue
        arrival_ns = _optional_int(detection.get("toa_ns")) or _optional_int(detection.get("timestamp_ns"))
        if arrival_ns is not None:
            track.positions.append(TimedSitePosition(arrival_ns, position, distance_observed=distance_observed))
    return track


def _detection_distance_observed(detection: dict[str, Any]) -> bool:
    """The solve's range projection mode (same rule as stored trajectory points): a
    bearing-projected / asymptotic solve placed the position at a prior range."""
    features = detection.get("feature_summary_json") or detection.get("feature_summary") or {}
    if isinstance(features, str):
        features = json.loads(features)
    return not range_mode_is_unobservable(features.get("localization_range_projection_mode"))


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
