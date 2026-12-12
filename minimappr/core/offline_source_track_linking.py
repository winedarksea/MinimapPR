"""Link per-span offline detections into source tracks across a recording (one node).

Each span of ``offline_multi_source_localization`` is one step. Per step, live
tracks and the step's detections are associated by Hungarian assignment on
great-circle angle, gated on angle and on the time since the track's last
detection. A detection left over that still falls inside the gate of a track
already fed this step is a duplicate cluster of that source (absorbed);
anything else births a track. A track not fed within ``max_link_gap_seconds``
ends. At the end, tracks with too little support (detections / distinct
onsets) are rejected with an explicit reason: this is where persistence is
enforced, since the localizer accepts single-onset clusters within a span.

Output per confirmed track: node-local bearings timestamped at the observed
onsets (``TimedNodeLocalBearing``, R5's input) and activity intervals followed
on the recording's sub-band SNR timeline from those onsets. A single tetra
observes no range, so R8/R13 build ``SourceTrajectory`` objects with
``source_trajectory_from_node_local_bearings`` (``distance_observed=False``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from minimappr.core.offline_multi_source_localization import OfflineNodeLocalizationResult, OfflineSourceDetection
from minimappr.core.offline_source_track_stitching import (
    FragmentStitch,
    TrackFragmentStitchingConfig,
    stitch_track_fragments,
)
from minimappr.core.offline_source_activity import (
    NANOSECONDS_PER_SECOND,
    BandSnrTimeline,
    SourceActivityFollowConfig,
    follow_activity_from_onset,
    merge_activity_intervals,
)
from minimappr.object_render.listener_frame_trajectories import (
    NodePose,
    TimedNodeLocalBearing,
    TimedSiteBearing,
    cartesian_from_polar,
    node_local_position_to_site,
    polar_from_cartesian,
)
from minimappr.object_render.types import ActivityInterval

TRACK_STATUS_CONFIRMED = "confirmed"
TRACK_STATUS_REJECTED = "rejected"
REJECTION_INSUFFICIENT_DETECTIONS = "insufficient_detections"
REJECTION_INSUFFICIENT_ONSETS = "insufficient_onsets"
DETECTION_ASSOCIATED = "associated"
DETECTION_ABSORBED_DUPLICATE = "absorbed_duplicate"
DETECTION_BIRTHED_TRACK = "birthed_track"
TRACK_END_LINK_GAP_EXCEEDED = "link_gap_exceeded"
TRACK_END_RECORDING_ENDED = "recording_ended"
# Hungarian cost for a gated-out pair; any value above the gate works, it is never accepted.
_GATED_OUT_COST_DEG = 1e6


@dataclass(frozen=True, slots=True)
class OfflineSourceTrackLinkingConfig:
    """``association_gate_deg``: max great-circle angle between a detection and a track's direction
    (below the smallest separation to keep apart, above per-span scatter: probe D ~2 deg).
    ``max_link_gap_seconds``: longest silence a track survives (a bird calling every few seconds).
    ``min_detection_count`` / ``min_onset_count``: support needed to confirm a track (persistence
    across spans; a single stray onset is never a source).
    ``single_span_min_onset_count``: distinct onsets that confirm a track seen in fewer than
    ``min_detection_count`` spans -- one multi-note song inside a single span (the three-bird
    scene's 1.8 s robin song: 6 onsets, one span) is persistent within itself; stray and
    duplicate-lobe clusters carry one or two onsets.
    ``direction_update_weight``: share of a new detection in the track direction (moving birds).
    ``gate_elevation_weight``: elevation differences count this much in the gating angle: a single
    tetra's elevation carries a ground-image bias that varies call to call (probe D: up to ~9 deg on
    a sustained call over reflective ground) while azimuth stays within ~2 deg, so one bird's
    first-note and mid-trill clusters must not split into two tracks over elevation alone.
    ``stitching``: re-joins fragments of one source after step linking (moving birds outrunning the
    fixed gate, perched birds calling less often than the link gap); ``offline_source_track_stitching``."""

    association_gate_deg: float = 8.0
    max_link_gap_seconds: float = 8.0
    min_detection_count: int = 2
    min_onset_count: int = 2
    single_span_min_onset_count: int = 4
    direction_update_weight: float = 0.5
    gate_elevation_weight: float = 0.5
    activity: SourceActivityFollowConfig = field(default_factory=SourceActivityFollowConfig)
    stitching: TrackFragmentStitchingConfig = field(default_factory=TrackFragmentStitchingConfig)

    def __post_init__(self) -> None:
        if not 0.0 < self.association_gate_deg < 180.0:
            raise ValueError("association_gate_deg must be in (0, 180)")
        if not (math.isfinite(self.max_link_gap_seconds) and self.max_link_gap_seconds > 0.0):
            raise ValueError("max_link_gap_seconds must be finite and > 0")
        if self.min_detection_count < 1 or self.min_onset_count < 1 or self.single_span_min_onset_count < 1:
            raise ValueError("minimum support counts must be >= 1")
        if not 0.0 <= self.gate_elevation_weight <= 1.0:
            raise ValueError("gate_elevation_weight must be in [0, 1]")
        if not 0.0 < self.direction_update_weight <= 1.0:
            raise ValueError("direction_update_weight must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class OfflineSourceTrack:
    track_id: str
    node_id: str
    status: str
    status_reasons: tuple[str, ...]
    end_reason: str
    detection_ids: tuple[str, ...]
    onset_count: int
    bearings: tuple[TimedNodeLocalBearing, ...]  # node-local, strictly increasing time
    activity_intervals: tuple[ActivityInterval, ...]
    mean_azimuth_deg: float
    mean_elevation_deg: float
    band_min_hz: float
    band_max_hz: float
    # Step-linker fragments stitched into this track (its own id first when nothing was stitched).
    fragment_track_ids: tuple[str, ...] = ()

    def site_bearings(self, node_pose: NodePose) -> tuple[TimedSiteBearing, ...]:
        """The same bearings as site ENU direction vectors (for multi-node association)."""
        origin = np.asarray(node_pose.position_site_m, dtype=np.float64)
        result = []
        for bearing in self.bearings:
            local = cartesian_from_polar(bearing.azimuth_deg, bearing.elevation_deg, 1.0)
            direction = node_local_position_to_site(local, node_pose) - origin
            result.append(TimedSiteBearing(bearing.time_ns, (float(direction[0]), float(direction[1]), float(direction[2]))))
        return tuple(result)


@dataclass(frozen=True)
class OfflineSourceTrackLinkingResult:
    node_id: str
    confirmed_tracks: tuple[OfflineSourceTrack, ...]
    rejected_tracks: tuple[OfflineSourceTrack, ...]
    detection_outcomes: dict[str, str]  # detection_id -> DETECTION_* reason
    fragment_stitches: tuple[FragmentStitch, ...] = ()


@dataclass
class _TrackState:
    track_id: str
    direction: np.ndarray
    last_time_ns: int
    detections: list[OfflineSourceDetection]
    end_reason: str | None = None

    def absorb(self, detection: OfflineSourceDetection, update_weight: float) -> None:
        blended = (1.0 - update_weight) * self.direction + update_weight * np.asarray(detection.direction_node_local)
        self.direction = blended / np.linalg.norm(blended)
        self.last_time_ns = max(self.last_time_ns, detection.onset_times_ns[-1])
        self.detections.append(detection)


def _gating_angle_deg(first: Sequence[float], second: Sequence[float], elevation_weight: float) -> float:
    """Great-circle angle after scaling both elevations by ``elevation_weight`` (1 = plain angle)."""
    compressed = []
    for vector in (first, second):
        azimuth_deg, elevation_deg, _ = polar_from_cartesian(vector)
        compressed.append(cartesian_from_polar(azimuth_deg, elevation_weight * elevation_deg, 1.0))
    return math.degrees(math.acos(float(np.clip(np.dot(compressed[0], compressed[1]), -1.0, 1.0))))


class _StepLinker:
    def __init__(self, node_id: str, config: OfflineSourceTrackLinkingConfig) -> None:
        self.node_id = node_id
        self.config = config
        self.max_gap_ns = int(round(config.max_link_gap_seconds * NANOSECONDS_PER_SECOND))
        self.live: list[_TrackState] = []
        self.ended: list[_TrackState] = []
        self.outcomes: dict[str, str] = {}

    def gating_angle_deg(self, track_direction: np.ndarray, detection_direction: Sequence[float]) -> float:
        return _gating_angle_deg(track_direction, detection_direction, self.config.gate_elevation_weight)

    def step(self, detections: list[OfflineSourceDetection]) -> None:
        step_time_ns = min(detection.first_onset_time_ns for detection in detections)
        for track in [track for track in self.live if step_time_ns - track.last_time_ns > self.max_gap_ns]:
            track.end_reason = TRACK_END_LINK_GAP_EXCEEDED
            self.live.remove(track)
            self.ended.append(track)
        fed: list[_TrackState] = []
        leftovers = list(detections)
        if self.live:
            cost = np.array([[self.gating_angle_deg(track.direction, detection.direction_node_local) for detection in detections]
                             for track in self.live])
            cost = np.where(cost <= self.config.association_gate_deg, cost, _GATED_OUT_COST_DEG)
            for track_index, detection_index in zip(*linear_sum_assignment(cost)):
                if cost[track_index, detection_index] >= _GATED_OUT_COST_DEG:
                    continue
                track, detection = self.live[track_index], detections[detection_index]
                track.absorb(detection, self.config.direction_update_weight)
                self.outcomes[detection.detection_id] = DETECTION_ASSOCIATED
                fed.append(track)
                leftovers.remove(detection)
        for detection in sorted(leftovers, key=lambda item: -item.weight):
            nearest = min(fed, key=lambda track: self.gating_angle_deg(track.direction, detection.direction_node_local), default=None)
            if nearest is not None and self.gating_angle_deg(nearest.direction, detection.direction_node_local) <= self.config.association_gate_deg:
                nearest.absorb(detection, self.config.direction_update_weight)
                self.outcomes[detection.detection_id] = DETECTION_ABSORBED_DUPLICATE
                continue
            track = _TrackState(
                track_id=f"{self.node_id}:offline{len(self.live) + len(self.ended)}",
                direction=np.asarray(detection.direction_node_local, dtype=np.float64),
                last_time_ns=detection.onset_times_ns[-1],
                detections=[detection],
            )
            self.live.append(track)
            fed.append(track)
            self.outcomes[detection.detection_id] = DETECTION_BIRTHED_TRACK

    def finish(self) -> list[_TrackState]:
        for track in self.live:
            track.end_reason = TRACK_END_RECORDING_ENDED
        return sorted(self.ended + self.live, key=lambda track: track.detections[0].first_onset_time_ns)


def _timed_bearings(detections: list[OfflineSourceDetection]) -> tuple[TimedNodeLocalBearing, ...]:
    """One bearing per observed onset frame; when two detections share a time the heavier wins."""
    by_time: dict[int, OfflineSourceDetection] = {}
    for detection in detections:
        for time_ns in detection.bearing_times_ns:
            if time_ns not in by_time or detection.weight > by_time[time_ns].weight:
                by_time[time_ns] = detection
    return tuple(
        TimedNodeLocalBearing(time_ns, by_time[time_ns].azimuth_deg, by_time[time_ns].elevation_deg)
        for time_ns in sorted(by_time)
    )


def _stitched_states(states: list[_TrackState], config: OfflineSourceTrackLinkingConfig,
                     ) -> tuple[list[tuple[_TrackState, tuple[str, ...]]], list[FragmentStitch]]:
    """Merge step-linker fragments per ``stitch_track_fragments``; each result keeps its fragment ids."""
    chains, stitches = stitch_track_fragments(
        [state.detections for state in states], [state.track_id for state in states], config.stitching,
        lambda first, second: _gating_angle_deg(first, second, config.gate_elevation_weight),
    )
    merged = []
    for chain in chains:
        parts = [states[index] for index in chain]
        head = parts[0]
        merged.append((
            _TrackState(
                track_id=head.track_id,
                direction=parts[-1].direction,
                last_time_ns=max(part.last_time_ns for part in parts),
                detections=[detection for part in parts for detection in part.detections],
                end_reason=parts[-1].end_reason,
            ),
            tuple(part.track_id for part in parts),
        ))
    return merged, stitches


def _finalise_track(state: _TrackState, node_id: str, timeline: BandSnrTimeline,
                    config: OfflineSourceTrackLinkingConfig, fragment_track_ids: tuple[str, ...]) -> OfflineSourceTrack:
    detections = state.detections
    onset_times = sorted({time_ns for detection in detections for time_ns in detection.onset_times_ns})
    reasons = []
    # Persistence is across spans: an absorbed duplicate-lobe cluster adds a
    # detection in the same span, so counting detections would confirm one span.
    span_count = len({detection.span_index for detection in detections})
    if span_count < config.min_detection_count and len(onset_times) < config.single_span_min_onset_count:
        reasons.append(REJECTION_INSUFFICIENT_DETECTIONS)
    if len(onset_times) < config.min_onset_count:
        reasons.append(REJECTION_INSUFFICIENT_ONSETS)
    # Each onset is followed in its own detection's band (the sub-bands that rose at that onset):
    # songs change band from note to note, so one track-wide band either misses notes or is wide.
    intervals = [
        follow_activity_from_onset(timeline, onset_time_ns=time_ns, band_min_hz=detection.band_min_hz,
                                   band_max_hz=detection.band_max_hz, config=config.activity)
        for detection in detections
        for time_ns in detection.onset_times_ns
    ]
    band_min_hz = float(np.median([detection.band_min_hz for detection in detections]))
    band_max_hz = float(np.median([detection.band_max_hz for detection in detections]))
    weights = np.array([detection.weight for detection in detections])
    mean_direction = (weights[:, None] * np.array([detection.direction_node_local for detection in detections])).sum(axis=0)
    mean_azimuth_deg, mean_elevation_deg, _ = polar_from_cartesian(mean_direction)
    return OfflineSourceTrack(
        track_id=state.track_id,
        node_id=node_id,
        status=TRACK_STATUS_REJECTED if reasons else TRACK_STATUS_CONFIRMED,
        status_reasons=tuple(reasons),
        end_reason=state.end_reason or TRACK_END_RECORDING_ENDED,
        detection_ids=tuple(detection.detection_id for detection in detections),
        onset_count=len(onset_times),
        bearings=_timed_bearings(detections),
        activity_intervals=merge_activity_intervals(
            intervals, int(round(config.activity.activity_merge_gap_seconds * NANOSECONDS_PER_SECOND))
        ),
        mean_azimuth_deg=mean_azimuth_deg,
        mean_elevation_deg=mean_elevation_deg,
        band_min_hz=band_min_hz,
        band_max_hz=band_max_hz,
        fragment_track_ids=fragment_track_ids,
    )


def link_offline_source_tracks(
    localization: OfflineNodeLocalizationResult,
    config: OfflineSourceTrackLinkingConfig = OfflineSourceTrackLinkingConfig(),
) -> OfflineSourceTrackLinkingResult:
    linker = _StepLinker(localization.node_id, config)
    by_span: dict[int, list[OfflineSourceDetection]] = {}
    for detection in localization.detections:
        by_span.setdefault(detection.span_index, []).append(detection)
    for span_index in sorted(by_span):
        linker.step(by_span[span_index])
    merged, stitches = _stitched_states(linker.finish(), config)
    tracks = [
        _finalise_track(state, localization.node_id, localization.band_snr_timeline, config, fragment_ids)
        for state, fragment_ids in merged
    ]
    return OfflineSourceTrackLinkingResult(
        node_id=localization.node_id,
        confirmed_tracks=tuple(track for track in tracks if track.status == TRACK_STATUS_CONFIRMED),
        rejected_tracks=tuple(track for track in tracks if track.status == TRACK_STATUS_REJECTED),
        detection_outcomes=linker.outcomes,
        fragment_stitches=tuple(stitches),
    )
