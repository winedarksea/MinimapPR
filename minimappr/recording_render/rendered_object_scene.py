"""The rendered scene every export reads: residual bed + listener-timeline objects.

One listener timeline: sample 0 of the first-order residual bed is at
``start_time_ns``; every object's stem is placed on it (single node: the
listener node's own capture timeline; multi-node: aligned by R11), with its
listener-frame trajectory and per-block directions (AmbiX listener frame,
``object_render/types.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.listener_frame_trajectory_resampling import ResampledSourceTrajectory
from minimappr.object_render.types import ExtractedStem, SourceTrajectory, StemExtractionSummary

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True, eq=False)
class SceneObject:
    stem: ExtractedStem
    trajectory: SourceTrajectory  # listener-frame samples (listener == recording node)
    block_directions: ResampledSourceTrajectory
    stem_summary: StemExtractionSummary | None

    @property
    def source_id(self) -> str:
        return self.stem.source_id


@dataclass(frozen=True, slots=True, eq=False)
class RenderedObjectScene:
    session_id: str
    listener_node_id: str
    sample_rate_hz: int
    start_time_ns: int
    bed_first_order: NDArray[np.float32]  # (4, n) AmbiX ACN/SN3D; ndarray or memmap
    objects: tuple[SceneObject, ...]
    direction_block_samples: int

    @property
    def sample_count(self) -> int:
        return int(self.bed_first_order.shape[1])

    def stem_on_timeline(self, scene_object: SceneObject) -> NDArray[np.float32]:
        """The object's stem placed on the bed timeline (zero-padded / cropped to the bed length)."""
        stem = scene_object.stem
        if stem.sample_rate_hz != self.sample_rate_hz:
            raise ValueError(f"stem {stem.source_id!r} is at {stem.sample_rate_hz} Hz, scene at {self.sample_rate_hz} Hz")
        offset = int(round((stem.start_time_ns - self.start_time_ns) * self.sample_rate_hz / NANOSECONDS_PER_SECOND))
        samples = np.asarray(stem.samples, dtype=np.float32)
        if offset == 0 and samples.shape[0] == self.sample_count:
            return samples
        placed = np.zeros(self.sample_count, dtype=np.float32)
        source_first = max(0, -offset)
        target_first = max(0, offset)
        count = max(0, min(samples.shape[0] - source_first, self.sample_count - target_first))
        placed[target_first : target_first + count] = samples[source_first : source_first + count]
        return placed
