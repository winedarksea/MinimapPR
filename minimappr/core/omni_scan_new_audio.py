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
    # Less new audio than the minimum, but it continues what was already read:
    # the last sound before an outage, or a scan that ran early.
    SHORT_CONTINUATION = "short_continuation"
    # Less than the minimum since the stream came back: wait for more.
    WAITING = "waiting"
    NOTHING_NEW = "nothing_new"


@dataclass(frozen=True, slots=True)
class OmniScanReadPolicy:
    minimum_new_audio_seconds: float
    # Already read audio a scan repeats at the normal pace (window - interval).
    normal_overlap_seconds: float


@dataclass(frozen=True, slots=True)
class OmniScanReadPlan:
    """What to read: offsets ``[start, end)`` into the recent windows."""

    kind: OmniScanReadKind
    start_offset: int = 0
    end_offset: int = 0

    @property
    def reads_audio(self) -> bool:
        return self.kind in (OmniScanReadKind.FULL_WINDOW, OmniScanReadKind.SHORT_CONTINUATION)


@dataclass(frozen=True, slots=True)
class _ReadCoverage:
    """The samples of one sensor already read, within the last window seen."""

    stream_epoch: int
    start_sample_index: int
    sample_count: int
    # One bit per sample: a mask per microphone is kept for as long as the node exists.
    packed_mask: np.ndarray
    read_end_sample_index: int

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
        # The microphone with the most new audio decides: a dead channel must not
        # hold back the others.
        sensor_id, new_mask, new_count = "", np.zeros(0, dtype=np.bool_), 0
        for candidate_sensor_id, covered in recent.coverage.items():
            candidate_mask = covered & ~self._already_read(node_id, candidate_sensor_id, recent)
            candidate_count = int(np.count_nonzero(candidate_mask))
            if candidate_count > new_count:
                sensor_id, new_mask, new_count = candidate_sensor_id, candidate_mask, candidate_count
        if new_count == 0:
            return OmniScanReadPlan(OmniScanReadKind.NOTHING_NEW)
        minimum_samples = max(1, round(policy.minimum_new_audio_seconds * recent.sample_rate_hz))
        if new_count >= minimum_samples:
            return OmniScanReadPlan(OmniScanReadKind.FULL_WINDOW, 0, new_mask.size)
        previous = self._previous_read(node_id, sensor_id, recent)
        new_offsets = np.flatnonzero(new_mask)
        first_new_offset = int(new_offsets[0])
        window_start_index = recent.positions[sensor_id].start_sample_index
        # A silence of the minimum's length separates "still the same stream" from
        # "came back after an outage"; shorter holes are ordinary packet loss.
        if (
            previous is None
            or window_start_index + first_new_offset - previous.read_end_sample_index >= minimum_samples
        ):
            return OmniScanReadPlan(OmniScanReadKind.WAITING)
        after_outage = np.flatnonzero(np.diff(new_offsets) > minimum_samples)
        last_new_offset = int(new_offsets[after_outage[0]] if after_outage.size else new_offsets[-1])
        end_offset = last_new_offset + 1
        # Not the whole window: at the end of an outage-shortened scan that is
        # mostly sound already reported, which would be reported again, late.
        overlap_samples = round(policy.normal_overlap_seconds * recent.sample_rate_hz)
        start_offset = max(0, min(first_new_offset - overlap_samples, end_offset - minimum_samples))
        return OmniScanReadPlan(OmniScanReadKind.SHORT_CONTINUATION, start_offset, end_offset)

    def mark_read(self, node_id: str, recent: RecentSensorWindows, plan: OmniScanReadPlan) -> None:
        read_by_sensor: dict[str, _ReadCoverage] = {}
        for sensor_id, covered in recent.coverage.items():
            position = recent.positions[sensor_id]
            read = self._already_read(node_id, sensor_id, recent)
            read[plan.start_offset : plan.end_offset] |= covered[plan.start_offset : plan.end_offset]
            previous = self._previous_read(node_id, sensor_id, recent)
            read_end = position.start_sample_index + plan.end_offset
            read_by_sensor[sensor_id] = _ReadCoverage(
                stream_epoch=position.stream_epoch,
                start_sample_index=position.start_sample_index,
                sample_count=read.size,
                packed_mask=np.packbits(read),
                read_end_sample_index=read_end if previous is None else max(read_end, previous.read_end_sample_index),
            )
        self._read_by_node[node_id] = read_by_sensor

    def _previous_read(self, node_id: str, sensor_id: str, recent: RecentSensorWindows) -> _ReadCoverage | None:
        previous = self._read_by_node.get(node_id, {}).get(sensor_id)
        # Another epoch numbers its samples afresh (reboot, large clock
        # correction, new sample rate) and holds only audio received since.
        if previous is None or previous.stream_epoch != recent.positions[sensor_id].stream_epoch:
            return None
        return previous

    def _already_read(self, node_id: str, sensor_id: str, recent: RecentSensorWindows) -> np.ndarray:
        sample_count = recent.coverage[sensor_id].size
        previous = self._previous_read(node_id, sensor_id, recent)
        if previous is None:
            return np.zeros(sample_count, dtype=np.bool_)
        return previous.aligned_to(recent.positions[sensor_id].start_sample_index, sample_count)


__all__ = ["OmniScanNewAudioTracker", "OmniScanReadKind", "OmniScanReadPlan", "OmniScanReadPolicy"]
