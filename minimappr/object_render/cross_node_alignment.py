"""Place stems extracted at different nodes onto one listener timeline.

A stem extracted at node N sits on N's packet-timestamp timeline (GPS-PPS
stamped by the firmware; the server clock is never used): its sample at
capture time ``t_N`` was emitted at ``t_e`` with ``t_N = t_e + |p(t_e) - N| / c``.
The listener (a reference node or a site point, R5 ``ListenerPose``) hears
that emission at ``t_L = t_e + |p(t_e) - L| / c``. For every listener sample
the retarded-time solve (``source_propagation_timing``) gives ``t_N``, and a
windowed-sinc fractional-delay read of the stem at ``t_N`` produces the
listener-timeline sample. The delay is re-solved per sample, so a moving
source (time-varying delay, Doppler) is resampled exactly, block by block.

Node switches from ``nearest_node_selection`` become complementary
raised-cosine crossfades centred on the switch time. Levels are not matched
across nodes (owner decision: gain matching out of scope); a note says so.
The time quality of every node used is recorded with the stem.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from minimappr.models import SyncGrade, TimeQuality, sync_grade_from_time_quality
from minimappr.object_render.listener_frame_trajectories import ListenerPose, NodePose
from minimappr.object_render.nearest_node_selection import NearestNodeSelection, NodeSelectionSegment
from minimappr.object_render.source_propagation_timing import (
    NANOSECONDS_PER_SECOND,
    SourcePropagationModel,
    seconds_relative_to,
)
from minimappr.object_render.types import ExtractedStem
from minimappr.recording_store.raw_store_reader import NodeRawStreamReader

UNKNOWN_TIME_QUALITY = "unknown"
LEVELS_NOT_MATCHED_NOTE = "levels not matched across nodes (gain matching out of scope)"


@dataclass(frozen=True, slots=True)
class CrossNodeAlignmentConfig:
    # Windowed-sinc fractional-delay kernel (even tap count). 64 taps with a
    # Kaiser beta of 8.6 keep the interpolation error below -80 dB up to 0.8 x Nyquist.
    fractional_delay_kernel_taps: int = 64
    fractional_delay_kaiser_beta: float = 8.6
    # Complementary raised-cosine crossfade centred on each node switch.
    switch_crossfade_seconds: float = 0.020
    # Listener samples resolved per block (bounds the per-block working set).
    block_sample_count: int = 4800

    def __post_init__(self) -> None:
        if self.fractional_delay_kernel_taps < 2 or self.fractional_delay_kernel_taps % 2:
            raise ValueError("fractional_delay_kernel_taps must be an even number >= 2")
        if self.fractional_delay_kaiser_beta < 0.0:
            raise ValueError("fractional_delay_kaiser_beta must be >= 0")
        if self.switch_crossfade_seconds < 0.0:
            raise ValueError("switch_crossfade_seconds must be >= 0")
        if self.block_sample_count <= 0:
            raise ValueError("block_sample_count must be > 0")


@dataclass(frozen=True, slots=True)
class NodeTimeQualitySummary:
    """Packet-timestamp quality of one node's stored frames over the rendered span."""

    node_id: str
    frame_count_by_time_quality: Mapping[str, int]

    @property
    def frame_count(self) -> int:
        return sum(self.frame_count_by_time_quality.values())

    @property
    def all_frames_gps_pps(self) -> bool:
        if not self.frame_count:
            return False
        return all(_sync_grade(quality) is SyncGrade.GPS_PPS for quality in self.frame_count_by_time_quality)


def _sync_grade(time_quality: str) -> SyncGrade:
    try:
        return sync_grade_from_time_quality(TimeQuality(time_quality))
    except ValueError:
        return SyncGrade.FREE


def node_time_quality_summary(
    node_reader: NodeRawStreamReader, *, start_time_ns: int | None = None, end_time_ns: int | None = None
) -> NodeTimeQualitySummary:
    """Count ``time_quality`` over the node's stored frames overlapping ``[start, end)`` (streams the log)."""
    counts: Counter[str] = Counter()
    sample_rate_hz = node_reader.sample_rate_hz
    for record in node_reader.iter_frame_records():
        frame_end_ns = record.start_time_ns + record.sample_count * NANOSECONDS_PER_SECOND // sample_rate_hz
        if start_time_ns is not None and frame_end_ns <= start_time_ns:
            continue
        if end_time_ns is not None and record.start_time_ns >= end_time_ns:
            continue
        counts[record.time_quality or UNKNOWN_TIME_QUALITY] += 1
    return NodeTimeQualitySummary(node_reader.node_id, dict(counts))


@dataclass(slots=True)
class NodeAlignmentUsage:
    node_id: str
    rendered_sample_count: int = 0  # listener samples with non-zero weight from this node
    # Listener samples whose capture time fell outside the stem (read as silence).
    outside_stem_sample_count: int = 0
    # Capture-minus-listener time range: the propagation compensation applied.
    minimum_capture_offset_seconds: float = float("inf")
    maximum_capture_offset_seconds: float = float("-inf")


@dataclass(frozen=True, slots=True)
class ListenerAlignedStem:
    source_id: str
    listener_id: str
    samples: NDArray[np.float32]
    sample_rate_hz: int
    start_time_ns: int
    segments: tuple[NodeSelectionSegment, ...]
    node_usage: tuple[NodeAlignmentUsage, ...]
    node_time_quality: tuple[NodeTimeQualitySummary, ...]
    crossfade_count: int
    notes: tuple[str, ...] = field(default=())

    @property
    def all_used_nodes_gps_pps(self) -> bool:
        return all(summary.all_frames_gps_pps for summary in self.node_time_quality)


def fractional_delay_read(
    samples: NDArray[np.floating],
    sample_positions: NDArray[np.float64],
    *,
    kernel_taps: int,
    kaiser_beta: float,
) -> tuple[NDArray[np.float64], int]:
    """Band-limited read of ``samples`` at fractional indices; outside the array reads as zero.

    Returns the values and how many positions fell outside ``[0, len - 1]``.
    """
    signal = np.asarray(samples, dtype=np.float64)
    positions = np.asarray(sample_positions, dtype=np.float64)
    half = kernel_taps // 2
    base = np.floor(positions).astype(np.int64)
    fraction = positions - base
    tap_offsets = np.arange(-half + 1, half + 1, dtype=np.int64)
    distance = fraction[:, None] - tap_offsets[None, :]  # position - tap index
    window_argument = np.clip(1.0 - (distance / half) ** 2, 0.0, None)
    weights = np.sinc(distance) * np.i0(kaiser_beta * np.sqrt(window_argument)) / np.i0(kaiser_beta)
    weights /= weights.sum(axis=1, keepdims=True)  # unity DC gain at every fraction
    indices = base[:, None] + tap_offsets[None, :]
    inside = (indices >= 0) & (indices < signal.size)
    gathered = np.where(inside, signal[np.clip(indices, 0, max(signal.size - 1, 0))], 0.0) if signal.size else 0.0
    values = np.sum(weights * gathered, axis=1)
    outside_count = int(np.count_nonzero((positions < 0.0) | (positions > signal.size - 1)))
    return values, outside_count


def align_stems_to_listener_timeline(
    *,
    selection: NearestNodeSelection,
    node_stems: Mapping[str, ExtractedStem],
    node_poses: Mapping[str, NodePose],
    listener_pose: ListenerPose,
    propagation: SourcePropagationModel,
    node_time_quality: Mapping[str, NodeTimeQualitySummary],
    sample_rate_hz: int,
    config: CrossNodeAlignmentConfig = CrossNodeAlignmentConfig(),
) -> ListenerAlignedStem:
    """Render ``selection`` (listener-timeline segments) from the per-node stems."""
    segments = selection.segments
    if not segments:
        raise ValueError("selection has no segments")
    used_node_ids = selection.node_ids_used
    for node_id in used_node_ids:
        for what, mapping in (("stem", node_stems), ("pose", node_poses), ("time quality", node_time_quality)):
            if node_id not in mapping:
                raise ValueError(f"node {node_id!r} is selected but has no {what}")
        if node_stems[node_id].sample_rate_hz != sample_rate_hz:
            raise ValueError(f"stem from {node_id!r} is at {node_stems[node_id].sample_rate_hz} Hz, not {sample_rate_hz} Hz")
    start_time_ns = segments[0].start_time_ns
    total_samples = int(round((segments[-1].end_time_ns - start_time_ns) * sample_rate_hz / NANOSECONDS_PER_SECOND))
    output = np.zeros(total_samples, dtype=np.float64)
    usage = {node_id: NodeAlignmentUsage(node_id) for node_id in used_node_ids}
    reference_ns = propagation.reference_time_ns
    output_start_seconds = seconds_relative_to(start_time_ns, reference_ns)
    boundaries_seconds = [seconds_relative_to(s.start_time_ns, reference_ns) for s in segments[1:]]
    for block_start in range(0, total_samples, config.block_sample_count):
        block_indices = np.arange(block_start, min(block_start + config.block_sample_count, total_samples))
        listener_seconds = output_start_seconds + block_indices / sample_rate_hz
        weights = _segment_weights(listener_seconds, len(segments), boundaries_seconds, config.switch_crossfade_seconds)
        emission_seconds = None
        for segment_index, segment in enumerate(segments):
            active = weights[segment_index] > 0.0
            if segment.node_id is None or not active.any():
                continue
            if emission_seconds is None:
                emission_seconds = propagation.emission_times(listener_seconds, listener_pose.position_site_m)
            stem = node_stems[segment.node_id]
            capture_seconds = propagation.arrival_times(emission_seconds[active], node_poses[segment.node_id].position_site_m)
            stem_positions = (capture_seconds - seconds_relative_to(stem.start_time_ns, reference_ns)) * sample_rate_hz
            values, outside = fractional_delay_read(
                stem.samples, stem_positions,
                kernel_taps=config.fractional_delay_kernel_taps, kaiser_beta=config.fractional_delay_kaiser_beta,
            )
            output[block_indices[active]] += weights[segment_index][active] * values
            _account_usage(usage[segment.node_id], capture_seconds - listener_seconds[active], outside)
    notes = [LEVELS_NOT_MATCHED_NOTE] if len(used_node_ids) > 1 else []
    summaries = tuple(node_time_quality[node_id] for node_id in used_node_ids)
    notes.extend(f"node {s.node_id} packet times are not all GPS-PPS: {dict(s.frame_count_by_time_quality)}"
                 for s in summaries if not s.all_frames_gps_pps)
    return ListenerAlignedStem(
        source_id=selection.source_id,
        listener_id=listener_pose.listener_id,
        samples=output.astype(np.float32),
        sample_rate_hz=sample_rate_hz,
        start_time_ns=start_time_ns,
        segments=segments,
        node_usage=tuple(usage.values()),
        node_time_quality=summaries,
        crossfade_count=sum(1 for a, b in zip(segments, segments[1:]) if a.node_id != b.node_id),
        notes=tuple(notes),
    )


def _account_usage(usage: NodeAlignmentUsage, capture_offsets_seconds: NDArray[np.float64], outside: int) -> None:
    usage.rendered_sample_count += int(capture_offsets_seconds.size)
    usage.outside_stem_sample_count += outside
    usage.minimum_capture_offset_seconds = min(usage.minimum_capture_offset_seconds, float(capture_offsets_seconds.min()))
    usage.maximum_capture_offset_seconds = max(usage.maximum_capture_offset_seconds, float(capture_offsets_seconds.max()))


def _segment_weights(
    listener_seconds: NDArray[np.float64],
    segment_count: int,
    boundaries_seconds: Sequence[float],
    crossfade_seconds: float,
) -> NDArray[np.float64]:
    """Partition-of-unity weights ``(segments, samples)``: raised-cosine ramps centred on each boundary."""
    fade_in = np.ones((segment_count, listener_seconds.size), dtype=np.float64)  # ramp into segment i
    for boundary_index, boundary in enumerate(boundaries_seconds):
        if crossfade_seconds > 0.0:
            progress = np.clip((listener_seconds - (boundary - crossfade_seconds / 2.0)) / crossfade_seconds, 0.0, 1.0)
            fade_in[boundary_index + 1] = 0.5 - 0.5 * np.cos(np.pi * progress)
        else:
            fade_in[boundary_index + 1] = (listener_seconds >= boundary).astype(np.float64)
    raw = fade_in.copy()
    raw[:-1] *= 1.0 - fade_in[1:]
    # Overlapping ramps (segments shorter than the crossfade) no longer sum to
    # one; normalising restores unity without changing any non-overlapped ramp.
    return raw / raw.sum(axis=0, keepdims=True)
