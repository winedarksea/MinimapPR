"""Blockwise third-order (16-channel AmbiX) mixdown of a residual bed plus objects.

Layout of every output block (ACN / SN3D, listener frame of
:mod:`minimappr.spatial_audio.ambisonic_convention`):

* ACN 0-3: the first-order residual bed (A-to-B of the microphone-domain
  residual), copied unscaled -- SN3D first order is the same in a 1st- and a
  3rd-order stream.
* ACN 0-15: each object stem encoded with order-3 gains along its
  listener-frame trajectory, summed on top.

Why blockwise: a 30-minute 48 kHz 16-channel float mix is ~5.5 GB. Blocks are
generated on demand from a random-access bed source and the in-memory stems,
so a caller can run the mix twice (measure, then write conditioned output)
without ever holding the full array or a float intermediate on disk.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.listener_frame_trajectory_resampling import (
    ResampledSourceTrajectory,
)
from minimappr.object_render.types import ExtractedStem
from minimappr.spatial_audio.ambisonic_convention import ambisonic_channel_count_for_order
from minimappr.spatial_audio.higher_order_object_encoding import (
    ObjectEncodingConfig,
    encode_mono_stem_along_trajectory,
)

THIRD_ORDER: int = 3
THIRD_ORDER_CHANNEL_COUNT: int = ambisonic_channel_count_for_order(THIRD_ORDER)
FIRST_ORDER_CHANNEL_COUNT: int = ambisonic_channel_count_for_order(1)
NANOSECONDS_PER_SECOND: int = 1_000_000_000


@dataclass(frozen=True, slots=True)
class ThirdOrderMixdownRenderConfig:
    """Mixdown engine settings.

    processing_block_samples: 131072 (~2.7 s at 48 kHz) keeps one 16-channel
        float64 working block plus dither temporaries near 50 MB. Must be a
        multiple of the encoder's gain-interpolation block so block edges stay
        on the encoder's gain grid.
    apply_trajectory_activity_gain: False because the extractor already gates
        stems (R4: raised-cosine fades *outside* each interval). The trajectory
        gain (R5) ramps *inside* each interval and is 0 outside, so applying it
        would cut R4's fade tails and attenuate the first/last
        ``activity_fade_ms`` of every call. Leave False for extracted stems.
    """

    processing_block_samples: int = 131072
    object_encoding: ObjectEncodingConfig = field(default_factory=lambda: ObjectEncodingConfig(ambisonic_order=THIRD_ORDER))
    apply_trajectory_activity_gain: bool = False

    def __post_init__(self) -> None:
        if self.object_encoding.ambisonic_order != THIRD_ORDER:
            raise ValueError("third-order mixdown requires object_encoding.ambisonic_order == 3")
        if self.processing_block_samples <= 0:
            raise ValueError("processing_block_samples must be positive")
        if self.processing_block_samples % self.object_encoding.gain_interpolation_block_samples:
            raise ValueError("processing_block_samples must be a multiple of gain_interpolation_block_samples")


DEFAULT_THIRD_ORDER_MIXDOWN_RENDER_CONFIG = ThirdOrderMixdownRenderConfig()


class FirstOrderBedSource(Protocol):
    """Random-access first-order AmbiX bed (re-readable: the mix is generated twice)."""

    @property
    def sample_count(self) -> int: ...

    def read_samples(self, start_sample: int, stop_sample: int) -> NDArray[np.floating]:
        """Return ``(4, stop - start)`` ACN 0-3 rows."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class ArrayFirstOrderBedSource:
    """Bed held as a ``(4, n)`` array or ``np.memmap`` (a memmap keeps RAM flat)."""

    samples: NDArray[np.floating]

    def __post_init__(self) -> None:
        if self.samples.ndim != 2 or self.samples.shape[0] != FIRST_ORDER_CHANNEL_COUNT:
            raise ValueError(f"bed must have shape (4, n), got {self.samples.shape}")

    @property
    def sample_count(self) -> int:
        return int(self.samples.shape[1])

    def read_samples(self, start_sample: int, stop_sample: int) -> NDArray[np.floating]:
        return self.samples[:, start_sample:stop_sample]


@dataclass(frozen=True, slots=True)
class ThirdOrderMixdownTimeline:
    """Listener timeline: sample 0 of the bed is at ``start_time_ns``."""

    start_time_ns: int
    sample_rate_hz: int

    def sample_index_for_time_ns(self, time_ns: NDArray[np.int64] | int) -> NDArray[np.int64]:
        offset_ns = np.asarray(time_ns, dtype=np.int64) - np.int64(self.start_time_ns)
        # Integer rounding: float64 ns would lose sample accuracy after ~100 days of epoch time.
        return (offset_ns * self.sample_rate_hz + NANOSECONDS_PER_SECOND // 2) // NANOSECONDS_PER_SECOND


@dataclass(frozen=True, slots=True, eq=False)
class ThirdOrderObjectStem:
    """One object: a mono stem on the capture clock plus its per-block listener directions."""

    source_id: str
    samples: NDArray[np.floating]
    start_time_ns: int
    trajectory: ResampledSourceTrajectory

    @classmethod
    def from_extracted_stem(
        cls, stem: ExtractedStem, trajectory: ResampledSourceTrajectory
    ) -> ThirdOrderObjectStem:
        if trajectory.source_id != stem.source_id:
            raise ValueError(f"trajectory {trajectory.source_id!r} does not belong to stem {stem.source_id!r}")
        return cls(stem.source_id, stem.samples, stem.start_time_ns, trajectory)


@dataclass(frozen=True, slots=True)
class ObjectPlacementReport:
    """Where one object landed on the listener timeline (for the session manifest)."""

    source_id: str
    timeline_start_sample: int
    stem_sample_count: int
    rendered_sample_count: int
    samples_outside_timeline: int
    waypoint_count: int
    duplicate_waypoint_samples_dropped: int
    direction_provenance_counts: dict[str, int]


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedObject:
    source_id: str
    samples: NDArray[np.floating]
    timeline_start_sample: int
    waypoint_samples: NDArray[np.int64]
    waypoint_directions: NDArray[np.float64]
    waypoint_activity_gain: NDArray[np.float64]
    report: ObjectPlacementReport


class ThirdOrderMixdown:
    """Generates 16-channel mix blocks; iterate :meth:`blocks` once per pass."""

    def __init__(
        self,
        bed_source: FirstOrderBedSource,
        objects: Sequence[ThirdOrderObjectStem],
        timeline: ThirdOrderMixdownTimeline,
        config: ThirdOrderMixdownRenderConfig = DEFAULT_THIRD_ORDER_MIXDOWN_RENDER_CONFIG,
    ) -> None:
        if timeline.sample_rate_hz <= 0:
            raise ValueError("timeline sample_rate_hz must be positive")
        source_ids = [stem.source_id for stem in objects]
        if len(set(source_ids)) != len(source_ids):
            raise ValueError(f"duplicate object source ids: {source_ids}")
        self.bed_source = bed_source
        self.timeline = timeline
        self.config = config
        self.sample_count = int(bed_source.sample_count)
        self._objects = tuple(self._prepare_object(stem) for stem in objects)

    @property
    def channel_count(self) -> int:
        return THIRD_ORDER_CHANNEL_COUNT

    @property
    def sample_rate_hz(self) -> int:
        return self.timeline.sample_rate_hz

    def object_placement_reports(self) -> tuple[ObjectPlacementReport, ...]:
        return tuple(prepared.report for prepared in self._objects)

    def blocks(self) -> Iterator[NDArray[np.float32]]:
        """Yield consecutive ``(16, n)`` float32 blocks covering the whole timeline."""
        block = self.config.processing_block_samples
        for block_start in range(0, self.sample_count, block):
            yield self.render_block(block_start, min(block_start + block, self.sample_count))

    def render_block(self, block_start: int, block_stop: int) -> NDArray[np.float32]:
        output = np.zeros((THIRD_ORDER_CHANNEL_COUNT, block_stop - block_start), dtype=np.float32)
        bed = np.asarray(self.bed_source.read_samples(block_start, block_stop), dtype=np.float32)
        if bed.shape != (FIRST_ORDER_CHANNEL_COUNT, block_stop - block_start):
            raise ValueError(f"bed source returned {bed.shape} for samples [{block_start}, {block_stop})")
        output[:FIRST_ORDER_CHANNEL_COUNT] = bed
        for prepared in self._objects:
            self._add_object_into_block(prepared, block_start, block_stop, output)
        return output

    def _add_object_into_block(
        self, prepared: _PreparedObject, block_start: int, block_stop: int, output: NDArray[np.float32]
    ) -> None:
        object_start = prepared.timeline_start_sample
        overlap_start = max(block_start, object_start)
        overlap_stop = min(block_stop, object_start + prepared.samples.shape[0])
        if overlap_stop <= overlap_start:
            return
        mono = np.asarray(
            prepared.samples[overlap_start - object_start : overlap_stop - object_start], dtype=np.float64
        )
        waypoint_samples = prepared.waypoint_samples
        # Include the waypoints bracketing the slice so the encoder interpolates
        # exactly as it would on the whole stem instead of holding at the slice edge.
        first = max(int(np.searchsorted(waypoint_samples, overlap_start, side="right")) - 1, 0)
        stop = min(int(np.searchsorted(waypoint_samples, overlap_stop, side="left")) + 1, waypoint_samples.shape[0])
        if self.config.apply_trajectory_activity_gain:
            mono = mono * np.interp(
                np.arange(overlap_start, overlap_stop, dtype=np.float64),
                waypoint_samples.astype(np.float64),
                prepared.waypoint_activity_gain,
            )
        waypoints = [
            (int(waypoint_samples[index]) - overlap_start, tuple(prepared.waypoint_directions[index]))
            for index in range(first, stop)
        ]
        encoded = encode_mono_stem_along_trajectory(mono, waypoints, config=self.config.object_encoding)
        output[:, overlap_start - block_start : overlap_stop - block_start] += encoded

    def _prepare_object(self, stem: ThirdOrderObjectStem) -> _PreparedObject:
        samples = np.asarray(stem.samples).reshape(-1)
        trajectory = stem.trajectory
        if trajectory.block_count == 0:
            raise ValueError(f"object {stem.source_id!r} has an empty resampled trajectory")
        timeline_start = int(self.timeline.sample_index_for_time_ns(stem.start_time_ns))
        all_waypoint_samples = self.timeline.sample_index_for_time_ns(trajectory.block_times_ns)
        order = np.argsort(all_waypoint_samples, kind="stable")
        unique_samples, first_index = np.unique(all_waypoint_samples[order], return_index=True)
        kept = order[first_index]
        rendered_start = max(timeline_start, 0)
        rendered_stop = min(timeline_start + samples.shape[0], self.sample_count)
        rendered = max(rendered_stop - rendered_start, 0)
        report = ObjectPlacementReport(
            source_id=stem.source_id,
            timeline_start_sample=timeline_start,
            stem_sample_count=int(samples.shape[0]),
            rendered_sample_count=int(rendered),
            samples_outside_timeline=int(samples.shape[0] - rendered),
            waypoint_count=int(unique_samples.shape[0]),
            duplicate_waypoint_samples_dropped=int(all_waypoint_samples.shape[0] - unique_samples.shape[0]),
            direction_provenance_counts=trajectory.provenance_counts(),
        )
        return _PreparedObject(
            source_id=stem.source_id,
            samples=samples,
            timeline_start_sample=timeline_start,
            waypoint_samples=unique_samples.astype(np.int64),
            waypoint_directions=np.asarray(trajectory.listener_unit_direction, dtype=np.float64)[kept],
            waypoint_activity_gain=np.asarray(trajectory.activity_gain, dtype=np.float64)[kept],
            report=report,
        )
