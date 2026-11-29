"""One node's capture audio on the render timeline, wherever it was read from.

The object render reads per-node audio either from the session's in-memory
capture buffer or from the R6 raw store (``raw_store_audio_source``). Both end
up here: ``(channels, n)`` float32 samples (an ``np.memmap`` for raw-store
reads, so a 30-minute session never needs its input in RAM), a per-sample
coverage mask (False = no packet arrived; those samples are zeros) and the
timeline origin. Coverage feeds the offline localizer (gap-edge onsets are
rejected there) and the nearest-node selection (a node is not chosen where it
has no audio).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.core.offline_multi_source_localization import InMemoryAudioBlock
from minimappr.object_render.nearest_node_selection import NodeCoverage

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True, eq=False)
class NodeRenderAudio:
    node_id: str
    samples: NDArray[np.float32]  # (channels, n); ndarray or np.memmap
    coverage: NDArray[np.bool_]  # (n,)
    sample_rate_hz: int
    start_time_ns: int
    channel_sensor_ids: tuple[str, ...]
    audio_source: str  # CaptureRenderAudioSource value
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.samples.ndim != 2:
            raise ValueError(f"node {self.node_id!r}: samples must be (channels, n), got {self.samples.shape}")
        if self.coverage.shape != (self.samples.shape[1],):
            raise ValueError(f"node {self.node_id!r}: coverage must be ({self.samples.shape[1]},)")
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")

    @property
    def channel_count(self) -> int:
        return int(self.samples.shape[0])

    @property
    def sample_count(self) -> int:
        return int(self.samples.shape[1])

    @property
    def end_time_ns(self) -> int:
        return self.time_ns_for_sample_index(self.sample_count)

    @property
    def uncovered_sample_count(self) -> int:
        return int(self.coverage.size - np.count_nonzero(self.coverage))

    def time_ns_for_sample_index(self, sample_index: int) -> int:
        return self.start_time_ns + (int(sample_index) * NANOSECONDS_PER_SECOND + self.sample_rate_hz // 2) // self.sample_rate_hz

    def covered_intervals_ns(self) -> tuple[tuple[int, int], ...]:
        edges = np.flatnonzero(np.diff(np.concatenate(([False], self.coverage, [False])).astype(np.int8)))
        return tuple(
            (self.time_ns_for_sample_index(int(start)), self.time_ns_for_sample_index(int(stop)))
            for start, stop in zip(edges[0::2], edges[1::2], strict=True)
        )

    def node_coverage(self) -> NodeCoverage:
        return NodeCoverage(self.node_id, self.covered_intervals_ns())

    def audio_blocks(self, block_sample_count: int) -> Iterator[InMemoryAudioBlock]:
        """Contiguous blocks with their real coverage (the offline localizer's input)."""
        if block_sample_count <= 0:
            raise ValueError("block_sample_count must be positive")
        for first in range(0, self.sample_count, block_sample_count):
            stop = min(first + block_sample_count, self.sample_count)
            yield InMemoryAudioBlock(
                self.time_ns_for_sample_index(first),
                np.asarray(self.samples[:, first:stop], dtype=np.float32),
                np.asarray(self.coverage[first:stop], dtype=np.bool_),
            )

    def summary(self) -> dict[str, Any]:
        """Manifest/summary facts about the audio a render used."""
        return {
            "node_id": self.node_id,
            "audio_source": self.audio_source,
            "sample_rate_hz": self.sample_rate_hz,
            "channel_count": self.channel_count,
            "sample_count": self.sample_count,
            "start_time_ns": self.start_time_ns,
            "uncovered_sample_count": self.uncovered_sample_count,
            **self.diagnostics,
        }
