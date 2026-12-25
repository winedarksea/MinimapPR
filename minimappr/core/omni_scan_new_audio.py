"""Which part of a node's recent audio the omni scanner has not read yet.

Decided by received samples, never by time. During an outage the buffer's tail
stays the same while the wall clock runs on, and a clock step moves the buffer's
end time without any audio arriving; both would look like new audio to a rule
based on time. Counting covered samples per stream position also gives the right
answer for backfilled gaps (new), repeated frames (not new) and nodes with
different sample rates (samples are converted to seconds at the node's rate).

The comparison runs once per scan on the window the scanner reads anyway, so
the ingest path does no extra work.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum

import numpy as np

from minimappr.core.recent_sensor_windows import RecentSensorWindows


class OmniScanReadKind(str, Enum):
    # The usual read: the whole window.
    FULL_WINDOW = "full_window"
    # Much of the window was read before (an outage, a scan that ran early): only
    # the new part, so the old sound beside it is not reported again, late.
    NEW_PART_ONLY = "new_part_only"
    NOTHING_NEW = "nothing_new"


@dataclass(frozen=True, slots=True)
class OmniScanReadPolicy:
    # The shortest clip read; it also bounds the old audio read beside new audio.
    minimum_new_audio_seconds: float
    # Already read audio a scan repeats at the normal pace (window - interval).
    normal_overlap_seconds: float


@dataclass(frozen=True, slots=True)
class OmniScanReadPlan:
    """What to read: offsets ``[start, end)`` into the recent windows."""

    kind: OmniScanReadKind
    start_offset: int = 0
    end_offset: int = 0
    # Which samples of the whole window are new, on any microphone.
    window_sample_is_new: np.ndarray | None = None

    @property
    def reads_audio(self) -> bool:
        return self.kind in (OmniScanReadKind.FULL_WINDOW, OmniScanReadKind.NEW_PART_ONLY)


@dataclass(frozen=True, slots=True)
class _ReadCoverage:
    """The samples of one sensor already read, within the last window seen."""

    stream_epoch: int
    start_sample_index: int
    sample_count: int
    # One bit per sample: a mask per microphone is kept for as long as the node exists.
    packed_mask: np.ndarray

    def aligned_to(self, start_sample_index: int, sample_count: int) -> np.ndarray:
        aligned = np.zeros(sample_count, dtype=np.bool_)
        offset = start_sample_index - self.start_sample_index
        source_start, target_start = max(0, offset), max(0, -offset)
        length = min(self.sample_count - source_start, sample_count - target_start)
        if length > 0:
            mask = np.unpackbits(self.packed_mask, count=self.sample_count).view(np.bool_)
            aligned[target_start : target_start + length] = mask[source_start : source_start + length]
        return aligned


class OmniScanNewAudioTracker:
    """Remembers per node what was read. It outlives a scanner restart (site-origin
    change), which would otherwise read a stopped stream again."""

    def __init__(self) -> None:
        self._read_by_node: dict[str, dict[str, _ReadCoverage]] = {}

    def retain_nodes(self, node_ids: Collection[str]) -> None:
        for node_id in self._read_by_node.keys() - set(node_ids):
            del self._read_by_node[node_id]

    def plan_read(self, node_id: str, recent: RecentSensorWindows, policy: OmniScanReadPolicy) -> OmniScanReadPlan:
        window_samples = next(iter(recent.coverage.values())).size
        new_on_any_microphone = np.zeros(window_samples, dtype=np.bool_)
        read_on_any_microphone = np.zeros(window_samples, dtype=np.bool_)
        for sensor_id, covered in recent.coverage.items():
            already_read = self._already_read(node_id, sensor_id, recent)
            new_on_any_microphone |= covered & ~already_read
            read_on_any_microphone |= already_read
        if not new_on_any_microphone.any():
            return OmniScanReadPlan(OmniScanReadKind.NOTHING_NEW)
        # Never put off: with an interval longer than the window, or a stream that
        # stops again, this audio is out of the next scan's window.
        new_offsets = np.flatnonzero(new_on_any_microphone)
        first_new_offset, end_offset = int(new_offsets[0]), int(new_offsets[-1]) + 1
        # From where the old audio ends, not from the first new sample: a gap holds
        # nothing old, and lost packets must not shift the window.
        read_before = np.flatnonzero(read_on_any_microphone[:first_new_offset])
        old_audio_end_offset = int(read_before[-1]) + 1 if read_before.size else 0
        shortest_clip_samples = max(1, round(policy.minimum_new_audio_seconds * recent.sample_rate_hz))
        overlap_samples = round(policy.normal_overlap_seconds * recent.sample_rate_hz)
        start_offset = min(old_audio_end_offset - overlap_samples, end_offset - shortest_clip_samples)
        if start_offset < shortest_clip_samples:
            # Little old audio to leave out: scan times jitter, and unbroken
            # audio must keep its whole windows.
            start_offset = 0
        reads_whole_window = start_offset == 0 and end_offset == window_samples
        kind = OmniScanReadKind.FULL_WINDOW if reads_whole_window else OmniScanReadKind.NEW_PART_ONLY
        return OmniScanReadPlan(kind, start_offset, end_offset, new_on_any_microphone)

    def mark_read(self, node_id: str, recent: RecentSensorWindows, plan: OmniScanReadPlan) -> None:
        read_by_sensor: dict[str, _ReadCoverage] = {}
        for sensor_id, covered in recent.coverage.items():
            position = recent.positions[sensor_id]
            read = self._already_read(node_id, sensor_id, recent)
            read[plan.start_offset : plan.end_offset] |= covered[plan.start_offset : plan.end_offset]
            read_by_sensor[sensor_id] = _ReadCoverage(
                stream_epoch=position.stream_epoch,
                start_sample_index=position.start_sample_index,
                sample_count=read.size,
                packed_mask=np.packbits(read),
            )
        self._read_by_node[node_id] = read_by_sensor

    def _already_read(self, node_id: str, sensor_id: str, recent: RecentSensorWindows) -> np.ndarray:
        sample_count = recent.coverage[sensor_id].size
        previous = self._read_by_node.get(node_id, {}).get(sensor_id)
        # Another epoch numbers its samples afresh (reboot, large clock
        # correction, new sample rate) and holds only audio received since.
        if previous is None or previous.stream_epoch != recent.positions[sensor_id].stream_epoch:
            return np.zeros(sample_count, dtype=np.bool_)
        return previous.aligned_to(recent.positions[sensor_id].start_sample_index, sample_count)


__all__ = ["OmniScanNewAudioTracker", "OmniScanReadKind", "OmniScanReadPlan", "OmniScanReadPolicy"]
