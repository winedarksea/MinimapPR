"""Groups per-sensor capture frames into one multichannel frame per node.

The capture buffer receives each channel of a node frame as its own mono
append (same packet timestamp and length, back to back). The RF64 file stores
interleaved frames, so the writer thread regroups them here. Frames leave in
arrival order so file order matches delivery order; an incomplete frame is
held until the per-node pending bound forces it out with its missing channels
zeroed and named (never silently dropped).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


class SensorFrame(NamedTuple):
    """One mono frame as handed to ``RawRecordingStoreWriter.append_sensor_frame``."""

    sensor_id: str
    sample_rate_hz: int
    start_time_ns: int
    samples: np.ndarray
    start_sample_index: int | None
    time_quality: str | None
    sequence: int | None


class AssembledNodeFrame(NamedTuple):
    sample_rate_hz: int
    start_time_ns: int
    channels_first: np.ndarray  # float32 (channel_count, sample_count)
    time_quality: str | None
    sequence: int | None
    source_start_sample_index: int | None
    missing_channel_indices: tuple[int, ...]


@dataclass(slots=True)
class _PendingNodeFrame:
    first_channel: SensorFrame
    samples_by_channel_index: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass(slots=True)
class NodeFrameAssembler:
    channel_sensor_ids: Sequence[str]
    max_pending_partial_frames: int
    duplicate_channel_writes: int = 0
    _channel_index_by_sensor_id: dict[str, int] = field(init=False)
    _pending: OrderedDict[tuple[int, int], _PendingNodeFrame] = field(init=False, default_factory=OrderedDict)

    def __post_init__(self) -> None:
        self._channel_index_by_sensor_id = {sensor_id: index for index, sensor_id in enumerate(self.channel_sensor_ids)}

    @property
    def channel_count(self) -> int:
        return len(self.channel_sensor_ids)

    def add(self, sensor_frame: SensorFrame) -> list[AssembledNodeFrame]:
        """Add one channel; returns frames ready to write, in arrival order."""
        channel_index = self._channel_index_by_sensor_id[sensor_frame.sensor_id]
        key = (sensor_frame.start_time_ns, int(sensor_frame.samples.size))
        pending = self._pending.get(key)
        if pending is None:
            pending = _PendingNodeFrame(first_channel=sensor_frame)
            self._pending[key] = pending
        elif channel_index in pending.samples_by_channel_index:
            # A re-delivered channel: the later write wins, as in the capture buffer.
            self.duplicate_channel_writes += 1
        pending.samples_by_channel_index[channel_index] = sensor_frame.samples
        ready: list[AssembledNodeFrame] = []
        while self._pending:
            head_key, head = next(iter(self._pending.items()))
            head_complete = len(head.samples_by_channel_index) == self.channel_count
            if not head_complete and len(self._pending) <= self.max_pending_partial_frames:
                break
            del self._pending[head_key]
            ready.append(self._assemble(head))
        return ready

    def drain(self) -> list[AssembledNodeFrame]:
        """Every pending frame (complete or not), in arrival order; used at close."""
        drained = [self._assemble(pending) for pending in self._pending.values()]
        self._pending.clear()
        return drained

    def _assemble(self, pending: _PendingNodeFrame) -> AssembledNodeFrame:
        first = pending.first_channel
        sample_count = int(first.samples.size)
        channels_first = np.zeros((self.channel_count, sample_count), dtype=np.float32)
        for channel_index, samples in pending.samples_by_channel_index.items():
            channels_first[channel_index] = samples
        missing = tuple(
            index for index in range(self.channel_count) if index not in pending.samples_by_channel_index
        )
        return AssembledNodeFrame(
            sample_rate_hz=first.sample_rate_hz,
            start_time_ns=first.start_time_ns,
            channels_first=channels_first,
            time_quality=first.time_quality,
            sequence=first.sequence,
            source_start_sample_index=first.start_sample_index,
            missing_channel_indices=missing,
        )
