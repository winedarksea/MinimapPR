"""Score a drone flyby replay as the operator would have seen it.

Three views of the tracks, each a list of ``VisibleTrackUpdate`` (a track
position and the wall instant it became visible):

* ``live_feed``: ``/ws/live`` messages the frontend renders as tracks
  (``track_update``; today the backend sends none, so this view is empty until
  Wave 3's live publisher);
* ``live_detection``: ``detection`` messages that carry a track (the frontend
  only pulses an existing marker for these; reported to show what the backend
  already pushes);
* ``storage_poll``: the frontend's 3 s ``/api/v1/tracks`` poll (a new
  position or ``last_seen_ns`` of a track in a later poll is one update).

An update belongs to the drone when the drone is audible at its position time
(within the slop) and it lies within the association radius of the truth
position. Continuity, fragmentations and identity switches come from
``replay_track_metrics.compute_track_metrics`` against the audible part of the
flyby.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from minimappr.calibration.ground_truth_events import GroundTruthEvent
from minimappr.sim.drone_flyby_gate_config import DRONE_LABEL_TOKEN, FlybyScoringConfig, LiveFeedObservationConfig
from minimappr.sim.drone_flyby_live_feed_recorder import LiveFeedRecording, PostedUpload
from minimappr.sim.replay_gate_config import TrackMetricsConfig
from minimappr.sim.replay_track_metrics import TrackUpdate, compute_track_metrics

NANOSECONDS_PER_SECOND = 1_000_000_000
TRAJECTORY_SAMPLE_COUNT = 2001
VIEW_LIVE_FEED = "live_feed"
VIEW_LIVE_DETECTION = "live_detection"
VIEW_STORAGE_POLL = "storage_poll"
TRACK_TIME_KEYS = ("last_update_ns", "last_seen_ns", "timestamp_ns")


@dataclass(frozen=True, slots=True)
class VisibleTrackUpdate:
    track_id: str
    visible_wall_ns: int
    # Position time on the bundle clock (replay clock minus the packet shift).
    position_time_ns: int
    position_m: tuple[float, float, float]
    label: str | None
    label_category: str | None

    @property
    def is_drone_labelled(self) -> bool:
        return DRONE_LABEL_TOKEN in (self.label or "").lower()


def _track_update_from_mapping(
    track: dict[str, Any], visible_wall_ns: int, packet_time_shift_ns: int
) -> VisibleTrackUpdate | None:
    track_id = track.get("track_id") or track.get("id")
    position = track.get("position_m")
    if position is None and isinstance(track.get("position"), dict):
        position = track["position"].get("local_m")
    replay_time_ns = next((track[key] for key in TRACK_TIME_KEYS if track.get(key) is not None), None)
    if not track_id or position is None or len(position) < 3 or replay_time_ns is None:
        return None
    return VisibleTrackUpdate(
        track_id=str(track_id),
        visible_wall_ns=int(visible_wall_ns),
        position_time_ns=int(replay_time_ns) - packet_time_shift_ns,
        position_m=(float(position[0]), float(position[1]), float(position[2])),
        label=track.get("label"),
        label_category=track.get("label_category"),
    )


def _without_repeats(updates: Iterable[VisibleTrackUpdate]) -> list[VisibleTrackUpdate]:
    """Drop updates that repeat a track's previous state (several messages, one fix)."""
    last_state_by_track: dict[str, tuple[int, tuple[float, float, float]]] = {}
    kept = []
    for update in sorted(updates, key=lambda item: item.visible_wall_ns):
        state = (update.position_time_ns, update.position_m)
        if last_state_by_track.get(update.track_id) == state:
            continue
        last_state_by_track[update.track_id] = state
        kept.append(update)
    return kept


def live_feed_track_updates(
    recording: LiveFeedRecording, packet_time_shift_ns: int, config: LiveFeedObservationConfig
) -> list[VisibleTrackUpdate]:
    """Track messages the frontend accepts: internally tagged, so the track's
    fields sit flat beside ``type`` (``api/live_track_event_shapes.py``). A
    nested ``track`` fails the browser's deserialization, so it is not visible."""
    updates = []
    for message in recording.messages:
        if message.payload.get("type") not in config.frontend_track_event_types:
            continue
        if "track" in message.payload:
            continue
        update = _track_update_from_mapping(message.payload, message.received_wall_ns, packet_time_shift_ns)
        if update is not None:
            updates.append(update)
    return _without_repeats(updates)


def live_detection_track_updates(recording: LiveFeedRecording, packet_time_shift_ns: int) -> list[VisibleTrackUpdate]:
    """``detection`` messages with a track: the track state, else the detection's own fix."""
    updates = []
    for message in recording.messages:
        if message.payload.get("type") != "detection":
            continue
        detection = message.payload.get("detection") or {}
        track = message.payload.get("track")
        if isinstance(track, dict):
            update = _track_update_from_mapping(track, message.received_wall_ns, packet_time_shift_ns)
        elif detection.get("track_id"):
            # ``track_id`` is read before the detection's own ``id``.
            update = _track_update_from_mapping(detection, message.received_wall_ns, packet_time_shift_ns)
        else:
            continue
        if update is not None:
            updates.append(update)
    return _without_repeats(updates)


def storage_poll_track_updates(recording: LiveFeedRecording, packet_time_shift_ns: int) -> list[VisibleTrackUpdate]:
    updates = []
    for snapshot in recording.storage_snapshots:
        for track in snapshot.tracks:
            update = _track_update_from_mapping(track, snapshot.polled_wall_ns, packet_time_shift_ns)
            if update is not None:
                updates.append(update)
    return _without_repeats(updates)


def audio_instant_wall_ns(uploads: Sequence[PostedUpload], replay_time_ns: int, frame_duration_ns: int) -> int | None:
    """Wall instant the first upload holding audio at ``replay_time_ns`` was answered."""
    covering = [
        upload.posted_wall_ns
        for upload in uploads
        if upload.first_packet_time_ns + upload.frame_count * frame_duration_ns >= replay_time_ns
    ]
    return min(covering) if covering else None


def audible_drone_event(
    ground_truth_events: Sequence[GroundTruthEvent], individual_id: str, audible_start_ns: int, audible_end_ns: int
) -> GroundTruthEvent:
    """One event spanning the audible part of the flyby (the scene splits it into segments)."""
    segments = sorted(
        (event for event in ground_truth_events if event.individual_id == individual_id and not event.is_echo_source),
        key=lambda event: event.start_ns,
    )
    if not segments:
        raise ValueError(f"no ground-truth emission of {individual_id}")
    return dataclasses.replace(
        segments[0], event_id=f"{individual_id}-audible", start_ns=int(audible_start_ns), end_ns=int(audible_end_ns)
    )


def closest_approach_m(trajectory_rows: Sequence[Sequence[float]], reference_point_m: Sequence[float]) -> float:
    """Smallest distance from ``reference_point_m`` to a piecewise-linear ``[t, x, y, z]`` path."""
    rows = np.asarray(trajectory_rows, dtype=np.float64)
    times = np.linspace(rows[0, 0], rows[-1, 0], TRAJECTORY_SAMPLE_COUNT)
    path = np.column_stack([np.interp(times, rows[:, 0], rows[:, axis]) for axis in (1, 2, 3)])
    return float(np.min(np.linalg.norm(path - np.asarray(reference_point_m, dtype=np.float64), axis=1)))


def trajectory_speed_mps(trajectory_rows: Sequence[Sequence[float]]) -> float:
    """Largest segment speed of a ``[t, x, y, z]`` path."""
    rows = np.asarray(trajectory_rows, dtype=np.float64)
    spans = np.diff(rows[:, 0])
    lengths = np.linalg.norm(np.diff(rows[:, 1:4], axis=0), axis=1)
    return float(np.max(np.where(spans > 0.0, lengths / np.where(spans > 0.0, spans, 1.0), 0.0)))


def association_radius_m(closest_approach_distance_m: float, config: FlybyScoringConfig) -> float:
    return max(
        config.association_radius_minimum_m,
        config.association_radius_fraction_of_closest_approach * closest_approach_distance_m,
    )


def _error_m(update: VisibleTrackUpdate, event: GroundTruthEvent, horizontal_only: bool) -> float:
    axes = slice(0, 2) if horizontal_only else slice(0, 3)
    difference = np.asarray(update.position_m) - event.position_at(update.position_time_ns)
    return float(np.linalg.norm(difference[axes]))


def _median(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


def track_count_metrics(updates: Sequence[VisibleTrackUpdate]) -> dict[str, Any]:
    return {
        "update_count": len(updates),
        "total_track_count": len({update.track_id for update in updates}),
        "drone_labelled_track_count": len({update.track_id for update in updates if update.is_drone_labelled}),
    }


def score_flyby_view(
    updates: Sequence[VisibleTrackUpdate],
    drone_event: GroundTruthEvent,
    audible_onset_wall_ns: int | None,
    radius_m: float,
    config: FlybyScoringConfig,
) -> dict[str, Any]:
    """Visibility latency, update interval, continuity and accuracy of one view."""
    slop_ns = int(config.association_time_slop_seconds * NANOSECONDS_PER_SECOND)
    active = [update for update in updates if drone_event.is_active_at(update.position_time_ns, slop_ns)]
    attributed = [update for update in active if _error_m(update, drone_event, config.horizontal_only) <= radius_m]
    drone_track_ids = {update.track_id for update in attributed}
    visible_wall_times_ns = sorted(update.visible_wall_ns for update in attributed)
    # Rate and accuracy are those of the dominant drone track (most attributed
    # updates): pooled over tracks, two interleaved duplicates would halve the
    # interval and a ghost's far-off fixes would leak into the error.
    attributed_count_by_track = Counter(update.track_id for update in attributed)
    dominant_track_id = max(attributed_count_by_track, key=attributed_count_by_track.get, default=None)
    dominant_visible_wall_times_ns = sorted(
        update.visible_wall_ns for update in attributed if update.track_id == dominant_track_id
    )
    intervals_seconds = [float(value) / NANOSECONDS_PER_SECOND for value in np.diff(dominant_visible_wall_times_ns)]
    errors_m = [
        _error_m(update, drone_event, config.horizontal_only) for update in active if update.track_id == dominant_track_id
    ]
    report = compute_track_metrics(
        [TrackUpdate(update.track_id, update.position_time_ns, update.position_m) for update in updates],
        [drone_event],
        TrackMetricsConfig(
            association_radius_m=radius_m,
            association_time_slop_seconds=config.association_time_slop_seconds,
            fragment_break_gap_seconds=config.fragment_break_gap_seconds,
            horizontal_only=config.horizontal_only,
        ),
    )
    first_visible_latency_seconds = None
    if visible_wall_times_ns and audible_onset_wall_ns is not None:
        first_visible_latency_seconds = (visible_wall_times_ns[0] - audible_onset_wall_ns) / NANOSECONDS_PER_SECOND
    return {
        **track_count_metrics(updates),
        "attributed_update_count": len(attributed),
        "drone_track_count": len(drone_track_ids),
        "first_visible_track_latency_seconds": first_visible_latency_seconds,
        "median_update_interval_seconds": _median(intervals_seconds),
        "max_update_interval_seconds": max(intervals_seconds) if intervals_seconds else None,
        "tracked_time_fraction": report.min_tracked_time_fraction,
        "fragmentations": report.total_fragmentations,
        "identity_switches": report.total_identity_switches,
        "max_position_time_gap_seconds": report.max_update_gap_seconds,
        "position_error_median_m": _median(errors_m),
        "position_error_percentile_m": float(np.percentile(errors_m, config.position_error_percentile))
        if errors_m
        else None,
    }


def prefixed(view_name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{view_name}.{key}": value for key, value in metrics.items()}

