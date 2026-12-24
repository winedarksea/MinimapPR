"""Memory-bounded multi-source extraction for long recordings: time chunks with crossfaded overlap.

R4's ``LcmvMultiSourceExtractor`` takes whole arrays and allocates one
full-length stem buffer per source plus a full-length residual, so its RAM grows
with duration x source count (30 minutes x 10 sources ~ 7 GB). This wrapper
implements the same ``MultiSourceExtractor`` protocol by running R4 on chunks:

* chunk ``k`` covers ``[k*C - V, (k+1)*C + V)`` (``C`` = ``chunk_seconds``,
  ``V`` = ``overlap_seconds``); only sources active in (or within
  ``activity_guard_seconds`` of) that window are extracted there;
* neighbouring chunks are combined with complementary raised-cosine weights over
  ``[k*C - V, k*C + V)``, applied identically to stems and residual, so
  ``residual + sum(re-projected stems) == capture`` still holds up to the
  (slow, 2V-long) weight variation;
* stems and residual accumulate in ``np.memmap`` files in the scratch dir: a
  stem file is sparse on disk outside its source's active chunks.

Per-chunk statistics change one thing: the noise covariance is estimated from
the target-silent frames of the chunk, not of the whole recording (it tracks
slowly changing noise). The tier used per chunk is counted in each stem's
notes. A recording no longer than one chunk calls R4 unchanged (bit-identical
to the whole-signal extractor).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from minimappr.core.object_recording_config import ObjectExtractionConfig
from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.types import (
    CovarianceTier,
    ExtractedStem,
    ExtractionReport,
    ExtractionResult,
    MultiSourceExtractor,
    SourceTrajectory,
    StemExtractionSummary,
)

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class TimeChunkedExtractionConfig:
    """``chunk_seconds``: 60 s keeps one chunk's R4 working set ~100 MB per source.
    ``overlap_seconds``: crossfade half-width; far above the 21 ms STFT frame so chunk-edge
    frames sit where their weight is ~0. ``activity_guard_seconds``: a source active this close
    to a chunk is still extracted there (its fade and covariance guard reach into the chunk)."""

    chunk_seconds: float = 60.0
    overlap_seconds: float = 0.5
    activity_guard_seconds: float = 0.5

    def __post_init__(self) -> None:
        if not self.chunk_seconds > 2.0 * self.overlap_seconds > 0.0:
            raise ValueError("need chunk_seconds > 2 * overlap_seconds > 0")
        if self.activity_guard_seconds < 0.0:
            raise ValueError("activity_guard_seconds must be >= 0")


@dataclass(slots=True)
class _SourceAccumulator:
    samples: NDArray[np.float32]
    summaries: list[StemExtractionSummary] = field(default_factory=list)


class TimeChunkedMultiSourceExtractor:
    """``MultiSourceExtractor`` over a per-chunk extractor, chunked in time; outputs are scratch-dir memmaps.

    ``base_extractor`` is the per-chunk extractor the ``object_render_backend`` selects
    (``multi_source_extractor_for_backend``); None = R4's Python LCMV extractor.
    """

    def __init__(
        self,
        extraction_config: ObjectExtractionConfig,
        scratch_dir: Path,
        *,
        tuning: LcmvExtractorTuning | None = None,
        config: TimeChunkedExtractionConfig = TimeChunkedExtractionConfig(),
        base_extractor: MultiSourceExtractor | None = None,
    ) -> None:
        self._base = base_extractor or LcmvMultiSourceExtractor(extraction_config, tuning)
        self._extraction_config = extraction_config
        self._scratch_dir = Path(scratch_dir)
        self._config = config

    def extract(
        self,
        *,
        node_id: str,
        microphone_signals: NDArray[np.float32],
        sample_rate_hz: int,
        start_time_ns: int,
        microphone_positions_node_local_m: NDArray[np.float64],
        trajectories: tuple[SourceTrajectory, ...],
    ) -> ExtractionResult:
        chunk = int(round(self._config.chunk_seconds * sample_rate_hz))
        overlap = int(round(self._config.overlap_seconds * sample_rate_hz))
        sample_count = int(microphone_signals.shape[1])
        if sample_count <= chunk + overlap:
            return self._base.extract(
                node_id=node_id, microphone_signals=microphone_signals, sample_rate_hz=sample_rate_hz,
                start_time_ns=start_time_ns, microphone_positions_node_local_m=microphone_positions_node_local_m,
                trajectories=trajectories,
            )
        self._scratch_dir.mkdir(parents=True, exist_ok=True)
        prefix = "".join(c if c.isalnum() or c in "-_." else "_" for c in node_id)
        residual = self._memmap(f"{prefix}_residual.npy", microphone_signals.shape)
        sources = {
            t.source_id: _SourceAccumulator(self._memmap(f"{prefix}_stem_{index}.npy", (sample_count,)))
            for index, t in enumerate(trajectories)
        }
        # The last chunk absorbs a tail shorter than the overlap, so every crossfade fits its window.
        chunk_count = max(1, -(-(sample_count - overlap) // chunk))
        fade = _raised_cosine_fade_in(2 * overlap)
        guard_ns = int(round(self._config.activity_guard_seconds * NANOSECONDS_PER_SECOND))
        base_notes: tuple[str, ...] = ()
        for index in range(chunk_count):
            window_start = max(0, index * chunk - overlap)
            window_stop = sample_count if index == chunk_count - 1 else (index + 1) * chunk + overlap
            weights = np.ones(window_stop - window_start, dtype=np.float32)
            if index > 0:
                weights[: 2 * overlap] = fade
            if index < chunk_count - 1:
                weights[-2 * overlap :] = fade[::-1]
            window_start_ns = start_time_ns + _samples_to_ns(window_start, sample_rate_hz)
            window_stop_ns = start_time_ns + _samples_to_ns(window_stop, sample_rate_hz)
            active = tuple(
                t for t in trajectories
                if any(i.overlaps(window_start_ns - guard_ns, window_stop_ns + guard_ns) for i in t.activity_intervals)
            )
            signals = np.asarray(microphone_signals[:, window_start:window_stop], dtype=np.float32)
            if not active:
                residual[:, window_start:window_stop] += signals * weights
                continue
            result = self._base.extract(
                node_id=node_id, microphone_signals=signals, sample_rate_hz=sample_rate_hz,
                start_time_ns=window_start_ns, microphone_positions_node_local_m=microphone_positions_node_local_m,
                trajectories=active,
            )
            base_notes = result.report.notes
            residual[:, window_start:window_stop] += result.residual_microphone_signals * weights
            summaries = {summary.source_id: summary for summary in result.report.stems}
            for stem in result.stems:
                accumulator = sources[stem.source_id]
                # Only the summary is kept per chunk: holding the chunk stems would keep every
                # source's full-length audio in RAM, which is what the memmaps avoid.
                accumulator.samples[window_start:window_stop] += stem.samples * weights
                accumulator.summaries.append(summaries[stem.source_id])
        residual.flush()
        stems, summaries = [], []
        for trajectory in trajectories:
            stem, summary = _merged_stem(trajectory, sources[trajectory.source_id], node_id, sample_rate_hz, start_time_ns, chunk_count)
            stems.append(stem)
            summaries.append(summary)
        report = ExtractionReport(
            node_id=node_id,
            sample_rate_hz=int(sample_rate_hz),
            stft_size=self._extraction_config.stft_size,
            stft_hop=self._extraction_config.stft_hop,
            stems=tuple(summaries),
            residual_bed_mic_domain=True,
            notes=base_notes + (
                f"time-chunked extraction: {chunk_count} chunks of {self._config.chunk_seconds:.0f} s, "
                f"{self._config.overlap_seconds:.2f} s crossfades; noise covariance per chunk",
            ),
        )
        return ExtractionResult(stems=tuple(stems), residual_microphone_signals=residual, report=report)

    def _memmap(self, name: str, shape: tuple[int, ...]) -> np.memmap:
        return np.lib.format.open_memmap(self._scratch_dir / name, mode="w+", dtype=np.float32, shape=shape)


def _merged_stem(trajectory, accumulator: _SourceAccumulator, node_id, sample_rate_hz, start_time_ns, chunk_count):
    accumulator.samples.flush()
    summaries = accumulator.summaries
    if not summaries:
        note = "time-chunked extraction: source never active in the recording (silent stem)"
        summary = StemExtractionSummary(trajectory.source_id, CovarianceTier.SPATIALLY_WHITE, 0, 0, 0.0, (), (), (note,))
    else:
        main = max(summaries, key=lambda s: s.target_active_frame_count)
        tiers = Counter(s.covariance_tier.value for s in summaries)
        note = f"time-chunked extraction: extracted in {len(summaries)}/{chunk_count} chunks, covariance tiers {dict(tiers)}"
        summary = StemExtractionSummary(
            source_id=trajectory.source_id,
            covariance_tier=main.covariance_tier,
            target_silent_frame_count=sum(s.target_silent_frame_count for s in summaries),
            target_active_frame_count=sum(s.target_active_frame_count for s in summaries),
            diagonal_loading_trace_relative=max(s.diagonal_loading_trace_relative for s in summaries),
            nulled_source_ids=tuple(dict.fromkeys(i for s in summaries for i in s.nulled_source_ids)),
            dropped_nulls=tuple(d for s in summaries for d in s.dropped_nulls),
            gain_notes=(note,) + tuple(dict.fromkeys(n for s in summaries for n in s.gain_notes)),
            every_output_frame_nulled_source_ids=_nulled_in_every_output_frame_of_every_chunk(summaries),
            contributing_output_frame_count=_total_contributing_output_frames(summaries),
        )
    stem = ExtractedStem(
        source_id=trajectory.source_id,
        track_id=trajectory.track_id,
        node_id=node_id,
        samples=accumulator.samples,
        sample_rate_hz=int(sample_rate_hz),
        start_time_ns=int(start_time_ns),
        covariance_tier=summary.covariance_tier,
        nulled_source_ids=summary.nulled_source_ids,
        dropped_nulls=summary.dropped_nulls,
        gain_notes=summary.gain_notes,
        every_output_frame_nulled_source_ids=summary.every_output_frame_nulled_source_ids,
    )
    return stem, summary


def _nulled_in_every_output_frame_of_every_chunk(summaries: list[StemExtractionSummary]) -> tuple[str, ...]:
    # A chunk that added no samples to the stem has no frames to null. A chunk that does not report
    # its frame count (None) may have added some, so it stays in and its empty list vetoes.
    contributing = [s for s in summaries if s.contributing_output_frame_count != 0]
    if not contributing:
        return ()
    nulled_everywhere = set.intersection(*(set(s.every_output_frame_nulled_source_ids) for s in contributing))
    return tuple(i for i in contributing[0].every_output_frame_nulled_source_ids if i in nulled_everywhere)


def _total_contributing_output_frames(summaries: list[StemExtractionSummary]) -> int | None:
    counts = [s.contributing_output_frame_count for s in summaries]
    return None if None in counts else sum(counts)


def _raised_cosine_fade_in(length: int) -> NDArray[np.float32]:
    phase = (np.arange(length, dtype=np.float64) + 0.5) / length
    return (0.5 - 0.5 * np.cos(np.pi * phase)).astype(np.float32)


def _samples_to_ns(sample_index: int, sample_rate_hz: int) -> int:
    return (int(sample_index) * NANOSECONDS_PER_SECOND + sample_rate_hz // 2) // sample_rate_hz
