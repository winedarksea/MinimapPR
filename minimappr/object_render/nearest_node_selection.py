"""Which node to extract each source from, per stretch of the listener timeline.

Multi-node object rendering (R11) takes each source from the node nearest to
it (best SNR, least reverberant path), not from the listener node. Decisions
are made on a fixed grid of listener times: the listener time maps to the
emission time, which gives the source position and every node's distance and
capture time (``source_propagation_timing``).

Rules, applied in order at every decision step:

1. The current node no longer covers the audio the next step needs (raw-store
   coverage gap, outside its recording) -> switch to the nearest node that does
   (``current_node_unavailable``), or to no node (``no_node_available``).
2. A different covering node is nearer by the hysteresis ratio and the current
   node has been held for the minimum dwell -> switch
   (``closer_node_beyond_hysteresis``). A nearer node that fails either test is
   counted as a suppressed switch, so flapping control is measurable.

Every segment carries its reason; nothing is chosen silently.
"""

from __future__ import annotations

import enum
import math
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from minimappr.object_render.listener_frame_trajectories import ListenerPose, NodePose
from minimappr.object_render.source_propagation_timing import (
    NANOSECONDS_PER_SECOND,
    SourcePropagationModel,
    seconds_relative_to,
)
from minimappr.recording_store.listener_timeline_placement import ListenerTimeline
from minimappr.recording_store.timeline_block_reader import TimelineAudioBlock


@dataclass(frozen=True, slots=True)
class NearestNodeSelectionConfig:
    # Decision grid on the listener timeline; 10 ms keeps a switch within
    # half a crossfade of the ideal point at bird flight speeds.
    decision_step_seconds: float = 0.010
    # A challenger must be at most this fraction of the current node's distance
    # (0.8 = 20 % nearer) before a switch: the equidistant midpoint never flaps.
    switch_distance_ratio: float = 0.8
    # Minimum time on one node before a hysteresis switch (not before an
    # unavailability switch, which cannot wait).
    minimum_dwell_seconds: float = 0.5
    # Node audio needed either side of each step's capture span: fractional-delay
    # kernel half-width plus half the switch crossfade (cross_node_alignment).
    coverage_margin_seconds: float = 0.012

    def __post_init__(self) -> None:
        if self.decision_step_seconds <= 0.0:
            raise ValueError("decision_step_seconds must be > 0")
        if not 0.0 < self.switch_distance_ratio <= 1.0:
            raise ValueError("switch_distance_ratio must be in (0, 1]")
        if self.minimum_dwell_seconds < 0.0:
            raise ValueError("minimum_dwell_seconds must be >= 0")
        if self.coverage_margin_seconds < 0.0:
            raise ValueError("coverage_margin_seconds must be >= 0")


class NodeSelectionReason(str, enum.Enum):
    INITIAL_NEAREST = "initial_nearest"
    CLOSER_NODE_BEYOND_HYSTERESIS = "closer_node_beyond_hysteresis"
    CURRENT_NODE_UNAVAILABLE = "current_node_unavailable"
    NO_NODE_AVAILABLE = "no_node_available"
    NODE_AVAILABLE_AGAIN = "node_available_again"


@dataclass(frozen=True, slots=True)
class NodeCoverage:
    """Half-open ``[start_ns, end_ns)`` spans of packet time a node has audio for (sorted, disjoint)."""

    node_id: str
    covered_intervals_ns: tuple[tuple[int, int], ...]

    def covers(self, start_ns: int, end_ns: int) -> bool:
        # Bisect, not a scan: a lossy node over a long session has thousands of
        # spans and this runs once per node per 10 ms decision step.
        index = bisect_right(self.covered_intervals_ns, (start_ns, math.inf)) - 1
        if index < 0:
            return False
        interval_start, interval_end = self.covered_intervals_ns[index]
        return interval_start <= start_ns and end_ns <= interval_end


def node_coverage_from_timeline_blocks(
    node_id: str, blocks: Iterable[TimelineAudioBlock], *, timeline: ListenerTimeline
) -> NodeCoverage:
    """Covered spans of a ``TimelineBlockReader`` stream (pass ``reader.timeline``); runs merge across blocks."""
    intervals: list[list[int]] = []
    for block in blocks:
        coverage = np.asarray(block.coverage, dtype=np.bool_)
        if not coverage.any():
            continue
        edges = np.flatnonzero(np.diff(np.concatenate(([False], coverage, [False])).astype(np.int8)))
        for run_start, run_end in zip(edges[0::2], edges[1::2], strict=True):
            start_ns = timeline.time_ns_for_sample_index(block.block_start_sample_index + int(run_start))
            end_ns = timeline.time_ns_for_sample_index(block.block_start_sample_index + int(run_end))
            if intervals and intervals[-1][1] == start_ns:
                intervals[-1][1] = end_ns
            else:
                intervals.append([start_ns, end_ns])
    return NodeCoverage(node_id, tuple((start, end) for start, end in intervals))


@dataclass(frozen=True, slots=True)
class NodeSelectionSegment:
    """Listener-timeline span ``[start_time_ns, end_time_ns)`` rendered from ``node_id`` (None = silence)."""

    node_id: str | None
    start_time_ns: int
    end_time_ns: int
    reason: NodeSelectionReason
    # Source distance to the chosen node at the segment start (None without a node).
    distance_at_start_m: float | None


@dataclass(frozen=True, slots=True)
class NearestNodeSelection:
    source_id: str
    listener_id: str
    segments: tuple[NodeSelectionSegment, ...]
    decision_step_count: int
    switch_count: int
    # Steps where a covering node was nearer than the current one but the
    # hysteresis ratio or dwell held the switch back.
    suppressed_switch_count: int

    @property
    def node_ids_used(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(s.node_id for s in self.segments if s.node_id is not None))


@dataclass(frozen=True, slots=True)
class _StepCandidates:
    distances_m: dict[str, float]  # covering nodes only


def select_nearest_node_segments(
    *,
    source_id: str,
    propagation: SourcePropagationModel,
    node_poses: Sequence[NodePose],
    listener_pose: ListenerPose,
    node_coverages: Mapping[str, NodeCoverage],
    start_time_ns: int,
    end_time_ns: int,
    config: NearestNodeSelectionConfig = NearestNodeSelectionConfig(),
) -> NearestNodeSelection:
    """Segments covering ``[start_time_ns, end_time_ns)`` of the listener timeline, contiguous and in order."""
    if end_time_ns <= start_time_ns:
        raise ValueError("end_time_ns must be after start_time_ns")
    missing = [pose.node_id for pose in node_poses if pose.node_id not in node_coverages]
    if missing:
        raise ValueError(f"no coverage given for nodes {missing}")
    step_ns = int(round(config.decision_step_seconds * NANOSECONDS_PER_SECOND))
    step_count = max(1, math.ceil((end_time_ns - start_time_ns) / step_ns))
    step_edges_ns = [min(start_time_ns + index * step_ns, end_time_ns) for index in range(step_count + 1)]
    candidates = _candidates_per_step(propagation, node_poses, listener_pose, node_coverages, step_edges_ns, config)

    segments: list[NodeSelectionSegment] = []
    current: str | None = None
    current_since_ns = start_time_ns
    suppressed = 0
    dwell_ns = int(round(config.minimum_dwell_seconds * NANOSECONDS_PER_SECOND))
    for index, step in enumerate(candidates):
        step_start_ns = step_edges_ns[index]
        nearest = min(step.distances_m, key=step.distances_m.__getitem__) if step.distances_m else None
        chosen, reason = current, None
        if not segments:
            chosen = nearest
            reason = NodeSelectionReason.INITIAL_NEAREST if nearest is not None else NodeSelectionReason.NO_NODE_AVAILABLE
        elif current is None:
            if nearest is not None:
                chosen, reason = nearest, NodeSelectionReason.NODE_AVAILABLE_AGAIN
        elif current not in step.distances_m:
            chosen = nearest
            reason = NodeSelectionReason.CURRENT_NODE_UNAVAILABLE if nearest is not None else NodeSelectionReason.NO_NODE_AVAILABLE
        elif nearest != current:
            nearer_by_ratio = step.distances_m[nearest] <= config.switch_distance_ratio * step.distances_m[current]
            dwelled = step_start_ns - current_since_ns >= dwell_ns
            if nearer_by_ratio and dwelled:
                chosen, reason = nearest, NodeSelectionReason.CLOSER_NODE_BEYOND_HYSTERESIS
            else:
                suppressed += 1
        if reason is not None:
            if segments:
                segments[-1] = _closed(segments[-1], step_start_ns)
            distance = step.distances_m.get(chosen) if chosen is not None else None
            segments.append(NodeSelectionSegment(chosen, step_start_ns, end_time_ns, reason, distance))
            current, current_since_ns = chosen, step_start_ns
    return NearestNodeSelection(
        source_id=source_id,
        listener_id=listener_pose.listener_id,
        segments=tuple(segments),
        decision_step_count=step_count,
        switch_count=len(segments) - 1,
        suppressed_switch_count=suppressed,
    )


def _closed(segment: NodeSelectionSegment, end_time_ns: int) -> NodeSelectionSegment:
    return NodeSelectionSegment(segment.node_id, segment.start_time_ns, end_time_ns, segment.reason, segment.distance_at_start_m)


def _candidates_per_step(
    propagation: SourcePropagationModel,
    node_poses: Sequence[NodePose],
    listener_pose: ListenerPose,
    node_coverages: Mapping[str, NodeCoverage],
    step_edges_ns: list[int],
    config: NearestNodeSelectionConfig,
) -> list[_StepCandidates]:
    reference_ns = propagation.reference_time_ns
    edges_seconds = np.array([seconds_relative_to(t, reference_ns) for t in step_edges_ns], dtype=np.float64)
    emission_seconds = propagation.emission_times(edges_seconds, listener_pose.position_site_m)
    margin_ns = int(round(config.coverage_margin_seconds * NANOSECONDS_PER_SECOND))
    step_count = len(step_edges_ns) - 1
    per_step: list[dict[str, float]] = [{} for _ in range(step_count)]
    for pose in node_poses:
        capture_seconds = propagation.arrival_times(emission_seconds, pose.position_site_m)
        capture_ns = reference_ns + np.round(capture_seconds * NANOSECONDS_PER_SECOND).astype(np.int64)
        distances = propagation.track.distances_to(emission_seconds, pose.position_site_m)
        coverage = node_coverages[pose.node_id]
        for index in range(step_count):
            needed_start = int(min(capture_ns[index], capture_ns[index + 1])) - margin_ns
            needed_end = int(max(capture_ns[index], capture_ns[index + 1])) + margin_ns
            if coverage.covers(needed_start, needed_end):
                per_step[index][pose.node_id] = float(distances[index])
    return [_StepCandidates(distances) for distances in per_step]
