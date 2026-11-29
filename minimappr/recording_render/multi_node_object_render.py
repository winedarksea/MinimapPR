"""Multi-node object stems: each positioned source taken from its nearest node (built, not gated).

When a session has more than one node with a site pose in its raw store, every
source whose trajectory carries an *observed* site position (multi-node live
solves; a single tetra observes bearing only) is extracted at every node and
rendered from the nearest one (R11):

1. The listener-node trajectory gives site positions (``node_local_position_to_site``)
   and a propagation model; the listener is the recording node's capsule
   centroid (``RecordingRenderRequest.listener_node_id``, the session's stream
   key: the node the bed comes from, so object and bed directions share one
   listener frame).
2. For each other node, the trajectory is re-expressed in that node's frame on
   *its* capture timeline (sample times and activity edges mapped through the
   retarded-time model), and all positioned sources are extracted jointly
   there with the same LCMV extractor (the residual is discarded: the bed
   always comes from the listener node).
3. ``select_nearest_node_segments`` + ``align_stems_to_listener_timeline`` build
   one listener-timeline stem per source (fractional-delay read, crossfaded
   switches; levels are not matched across nodes, owner decision).

Bearing-only sources (offline localizer) stay single-node at the listener node
and are listed in the notes. Bed + objects no longer reproduce the listener
capture exactly once a stem comes from another node; a note records that.
Time positions of live-track samples are used as emission times (an error of
range/c, ~30 ms at 10 m, negligible for perched or slow birds).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from minimappr.core.object_recording_config import ObjectExtractionConfig
from minimappr.object_render.cross_node_alignment import (
    CrossNodeAlignmentConfig,
    NodeTimeQualitySummary,
    align_stems_to_listener_timeline,
)
from minimappr.object_render.listener_frame_trajectories import (
    ListenerPose,
    NodePose,
    TimedSitePosition,
    node_local_position_of_sample,
    node_local_position_to_site,
    source_trajectory_from_site_positions,
)
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.nearest_node_selection import NearestNodeSelectionConfig, select_nearest_node_segments
from minimappr.object_render.source_propagation_timing import (
    NANOSECONDS_PER_SECOND,
    SourcePositionTrack,
    SourcePropagationConfig,
    SourcePropagationModel,
    seconds_relative_to,
)
from minimappr.object_render.types import ActivityInterval, ExtractedStem, MultiSourceExtractor, SourceTrajectory
from minimappr.recording_render.node_render_audio import NodeRenderAudio
from minimappr.recording_render.node_render_geometry import NodeRenderGeometry
from minimappr.recording_render.single_node_object_render import RenderedSourceObject
from minimappr.spatial_audio.geometry import SPEED_OF_SOUND_MPS

BED_NOT_EXACT_NOTE = "bed + objects do not reproduce the listener capture exactly: some stems come from other nodes"


@dataclass(frozen=True, slots=True)
class MultiNodeRenderConfig:
    """``enabled``: multi-node object stems are built but not gated by acceptance; off renders
    every source from the listener node. ``sound_speed_mps``: propagation speed of the alignment."""

    enabled: bool = True
    sound_speed_mps: float = SPEED_OF_SOUND_MPS
    selection: NearestNodeSelectionConfig = field(default_factory=NearestNodeSelectionConfig)
    alignment: CrossNodeAlignmentConfig = field(default_factory=CrossNodeAlignmentConfig)


@dataclass(frozen=True, slots=True, eq=False)
class RenderNodeInputs:
    """One node's render audio, geometry and packet-time quality (None = not from a raw store)."""

    audio: NodeRenderAudio
    geometry: NodeRenderGeometry
    time_quality: NodeTimeQualitySummary | None

    @property
    def node_id(self) -> str:
        return self.geometry.node_id


@dataclass(frozen=True, slots=True, eq=False)
class MultiNodeObjectStems:
    stems_by_source: dict[str, ExtractedStem]
    details_by_source: dict[str, dict[str, Any]]
    notes: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {"objects": self.details_by_source, "notes": list(self.notes)}


def acoustic_centre_pose(geometry: NodeRenderGeometry) -> NodePose:
    """Site position of the capsule centroid (where the extractor's stem estimate lives)."""
    pose = geometry.node_pose
    assert pose is not None
    centroid_local = np.mean(geometry.microphone_positions_node_local_m, axis=0)
    centre = node_local_position_to_site(centroid_local, pose)
    return NodePose(pose.node_id, (float(centre[0]), float(centre[1]), float(centre[2])), pose.orientation)


def render_multi_node_object_stems(
    *,
    listener: RenderNodeInputs,
    other_nodes: Sequence[RenderNodeInputs],
    listener_objects: Sequence[RenderedSourceObject],
    extraction_config: ObjectExtractionConfig,
    config: MultiNodeRenderConfig,
    extractor: MultiSourceExtractor | None = None,
) -> MultiNodeObjectStems:
    """Listener-timeline stems for every positioned source (blocking; run in a worker thread).

    ``extractor`` extracts at the other nodes (the engine passes the time-chunked one); R4's
    whole-signal extractor when omitted."""
    notes: list[str] = []
    usable = [node for node in other_nodes if node.geometry.node_pose is not None and node.time_quality is not None]
    notes += [f"node {node.node_id} skipped: no site pose or no raw-store timing" for node in other_nodes if node not in usable]
    positioned = [obj for obj in listener_objects if _has_observed_positions(obj.trajectory)]
    notes += [f"source {obj.source_id} is bearing-only: rendered from the listener node" for obj in listener_objects
              if obj not in positioned]
    if not config.enabled or not usable or not positioned or listener.geometry.node_pose is None or listener.time_quality is None:
        reason = "disabled" if not config.enabled else "needs >1 posed raw-store node and positioned sources"
        return MultiNodeObjectStems({}, {}, tuple(notes + [f"multi-node object render not applied ({reason})"]))
    listener_node_pose = listener.geometry.node_pose
    listener_centre = acoustic_centre_pose(listener.geometry)
    listener_pose = ListenerPose(listener.node_id, listener_centre.position_site_m, listener_centre.orientation)
    start_ns, rate = listener.audio.start_time_ns, listener.audio.sample_rate_hz
    propagation_config = SourcePropagationConfig(speed_of_sound_mps=config.sound_speed_mps)
    propagation = {
        obj.source_id: SourcePropagationModel(
            SourcePositionTrack.from_timed_site_positions(_site_positions(obj.trajectory, listener_node_pose), reference_time_ns=start_ns),
            propagation_config,
        )
        for obj in positioned
    }
    node_stems: dict[str, dict[str, ExtractedStem]] = {obj.source_id: {listener.node_id: obj.stem} for obj in positioned}
    for node in usable:
        node_centre = acoustic_centre_pose(node.geometry)
        trajectories = tuple(
            _trajectory_at_node(obj.trajectory, listener_node_pose, node.geometry.node_pose, propagation[obj.source_id],
                                listener_centre, node_centre)
            for obj in positioned
        )
        extraction = (extractor or LcmvMultiSourceExtractor(extraction_config)).extract(
            node_id=node.node_id,
            microphone_signals=node.audio.samples,
            sample_rate_hz=node.audio.sample_rate_hz,
            start_time_ns=node.audio.start_time_ns,
            microphone_positions_node_local_m=node.geometry.microphone_positions_node_local_m,
            trajectories=trajectories,
        )
        for stem in extraction.stems:
            node_stems[stem.source_id][node.node_id] = stem
    all_nodes = [listener, *usable]
    centre_poses = {node.node_id: acoustic_centre_pose(node.geometry) for node in all_nodes}
    coverages = {node.node_id: node.audio.node_coverage() for node in all_nodes}
    qualities = {node.node_id: node.time_quality for node in all_nodes}
    stems_by_source: dict[str, ExtractedStem] = {}
    details: dict[str, dict[str, Any]] = {}
    for obj in positioned:
        selection = select_nearest_node_segments(
            source_id=obj.source_id, propagation=propagation[obj.source_id], node_poses=list(centre_poses.values()),
            listener_pose=listener_pose, node_coverages=coverages, start_time_ns=start_ns,
            end_time_ns=listener.audio.end_time_ns, config=config.selection,
        )
        aligned = align_stems_to_listener_timeline(
            selection=selection, node_stems=node_stems[obj.source_id], node_poses=centre_poses,
            listener_pose=listener_pose, propagation=propagation[obj.source_id], node_time_quality=qualities,
            sample_rate_hz=rate, config=config.alignment,
        )
        samples = np.zeros(listener.audio.sample_count, dtype=np.float32)
        offset = int(round((aligned.start_time_ns - start_ns) * rate / NANOSECONDS_PER_SECOND))
        usable_count = max(0, min(aligned.samples.size, samples.size - offset))
        samples[offset : offset + usable_count] = aligned.samples[:usable_count]
        segment_text = "; ".join(
            f"{segment.node_id or 'none'}[{seconds_relative_to(segment.start_time_ns, start_ns):.2f}-"
            f"{seconds_relative_to(segment.end_time_ns, start_ns):.2f} s {segment.reason.value}]"
            for segment in selection.segments
        )
        stems_by_source[obj.source_id] = replace(
            obj.stem, samples=samples, start_time_ns=start_ns,
            gain_notes=obj.stem.gain_notes + (f"multi_node segments: {segment_text}",) + aligned.notes,
        )
        details[obj.source_id] = {
            "segments": [
                {"node_id": s.node_id, "start_time_ns": s.start_time_ns, "end_time_ns": s.end_time_ns,
                 "reason": s.reason.value, "distance_at_start_m": s.distance_at_start_m}
                for s in selection.segments
            ],
            "switch_count": selection.switch_count,
            "suppressed_switch_count": selection.suppressed_switch_count,
            "all_used_nodes_gps_pps": aligned.all_used_nodes_gps_pps,
            "node_usage": [
                {"node_id": u.node_id, "rendered_sample_count": u.rendered_sample_count,
                 "outside_stem_sample_count": u.outside_stem_sample_count}
                for u in aligned.node_usage
            ],
        }
    if any(len({s["node_id"] for s in d["segments"]} - {listener.node_id}) for d in details.values()):
        notes.append(BED_NOT_EXACT_NOTE)
    return MultiNodeObjectStems(stems_by_source, details, tuple(notes))


def _has_observed_positions(trajectory: SourceTrajectory) -> bool:
    return bool(trajectory.samples) and all(sample.distance_observed for sample in trajectory.samples)


def _site_positions(trajectory: SourceTrajectory, node_pose: NodePose) -> list[TimedSitePosition]:
    positions = []
    for sample in trajectory.samples:
        site = node_local_position_to_site(node_local_position_of_sample(sample), node_pose)
        positions.append(TimedSitePosition(sample.time_ns, (float(site[0]), float(site[1]), float(site[2])), True))
    return positions


def _trajectory_at_node(
    trajectory: SourceTrajectory,
    listener_node_pose: NodePose,
    node_pose: NodePose,
    propagation: SourcePropagationModel,
    listener_centre: NodePose,
    node_centre: NodePose,
) -> SourceTrajectory:
    """The listener trajectory re-expressed in ``node_pose``'s frame on that node's capture timeline."""
    reference_ns = propagation.reference_time_ns

    def to_node_time(times_ns: Sequence[int]) -> list[int]:
        listener_seconds = np.array([seconds_relative_to(t, reference_ns) for t in times_ns], dtype=np.float64)
        node_seconds = propagation.receiver_times_for_listener_times(
            listener_seconds, listener_site_m=listener_centre.position_site_m, receiver_site_m=node_centre.position_site_m
        )
        return [reference_ns + int(round(s * NANOSECONDS_PER_SECOND)) for s in node_seconds]

    site_positions = _site_positions(trajectory, listener_node_pose)
    mapped_times = to_node_time([p.time_ns for p in site_positions])
    positions = [TimedSitePosition(t, p.position_site_m, True) for t, p in zip(mapped_times, site_positions, strict=True)]
    activity = []
    for interval in trajectory.activity_intervals:
        start, end = to_node_time([interval.start_ns, interval.end_ns])
        activity.append(ActivityInterval(start, max(end, start + 1)))
    return source_trajectory_from_site_positions(
        source_id=trajectory.source_id, track_id=trajectory.track_id, origin=trajectory.origin, positions=positions,
        activity_intervals=activity, node_pose=node_pose, label=trajectory.label, label_category=trajectory.label_category,
    )
