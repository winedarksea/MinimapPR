"""Fixed-size blocks of one node's stored audio on a listener timeline.

Frames are streamed from disk in write order and placed by packet timestamp
(``listener_timeline_placement``); only frames overlapping the current block
(plus the fade margin) are held, so memory is bounded by the block size, not
the recording length. A first pass over the timing log only records, per chunk
of frames, the earliest placed start from that chunk onward: intake keeps
reading past a far-future frame (a clock glitch, a corrupt stamp) while later
frames still belong to the current block, instead of stalling on it and then
discarding every frame behind it as late. Uncovered samples are zeros with
``coverage == False`` and each block lists its gaps explicitly. Where frames
overlap the later write wins (as in the capture buffer); a frame that lands
before audio already emitted is counted as late.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from minimappr.recording_store.gap_crossfade import apply_gap_crossfades, find_coverage_gaps
from minimappr.recording_store.listener_timeline_placement import FrameTimelinePlacer, ListenerTimeline
from minimappr.recording_store.raw_store_config import GapCrossfadeConfig, ListenerTimelinePlacementConfig
from minimappr.recording_store.raw_store_reader import NodeRawStreamReader


class TimelineGap(NamedTuple):
    start_sample_index: int  # listener timeline index
    sample_count: int
    start_time_ns: int


class TimelineAudioBlock(NamedTuple):
    block_start_sample_index: int
    start_time_ns: int
    samples: np.ndarray  # float32 (channels, block_sample_count)
    coverage: np.ndarray  # bool (block_sample_count,)
    gaps: tuple[TimelineGap, ...]  # clipped to this block


@dataclass(slots=True)
class TimelineBlockReadReport:
    blocks_emitted: int = 0
    frames_placed: int = 0
    gap_count: int = 0  # gaps merged across block boundaries
    gap_sample_count: int = 0
    longest_gap_sample_count: int = 0
    overwritten_sample_count: int = 0  # covered samples replaced by a later overlapping frame
    late_sample_count: int = 0  # samples placed before audio already emitted (discarded)
    crossfade_samples: int = 0
    _open_gap_sample_count: int = field(default=0, repr=False)


class _PlacedFrame(NamedTuple):
    start_index: int
    write_sequence: int  # file order; the later write wins where frames overlap
    samples: np.ndarray

    @property
    def end_index(self) -> int:
        return self.start_index + self.samples.shape[1]


class TimelineBlockReader:
    def __init__(
        self,
        node_reader: NodeRawStreamReader,
        *,
        timeline_start_time_ns: int,
        block_sample_count: int,
        end_time_ns: int | None = None,
        placement_config: ListenerTimelinePlacementConfig | None = None,
        crossfade_config: GapCrossfadeConfig | None = None,
    ) -> None:
        if block_sample_count <= 0:
            raise ValueError("block_sample_count must be positive")
        self._node_reader = node_reader
        self.timeline = ListenerTimeline(timeline_start_time_ns, node_reader.sample_rate_hz)
        self._block_sample_count = block_sample_count
        self._end_index = None if end_time_ns is None else self.timeline.sample_index_for_time_ns(end_time_ns)
        self._placement_config = placement_config or ListenerTimelinePlacementConfig()
        self._fade_samples = 0 if crossfade_config is None else crossfade_config.fade_samples(self.timeline.sample_rate_hz)
        self.report = TimelineBlockReadReport()

    def blocks(self) -> Iterator[TimelineAudioBlock]:
        chunk_frames = self._placement_config.reorder_index_chunk_frames
        max_pending_frames = self._placement_config.reorder_max_pending_frames
        earliest_start_from_chunk = self._earliest_start_from_each_chunk(chunk_frames)
        frames = self._placed_frames()
        lookahead: _PlacedFrame | None = next(frames, None)
        pending: list[tuple[int, int, _PlacedFrame]] = []  # heap by (start, write order)
        retained: list[_PlacedFrame] = []
        emitted_end_index = 0
        block_start = 0
        channel_count = self._node_reader.channel_count
        while True:
            block_end = block_start + self._block_sample_count
            if self._end_index is not None:
                if block_start >= self._end_index:
                    break
                block_end = min(block_end, self._end_index)
            window_start = block_start - self._fade_samples
            window_end = block_end + self._fade_samples
            # Read on while the next frame, or (up to the pending cap) any frame after it in
            # the file, starts in this window.
            while lookahead is not None and (
                lookahead.start_index < window_end
                or (
                    earliest_start_from_chunk[lookahead.write_sequence // chunk_frames] < window_end
                    and len(pending) < max_pending_frames
                )
            ):
                heapq.heappush(pending, (lookahead.start_index, lookahead.write_sequence, lookahead))
                lookahead = next(frames, None)
            while pending and pending[0][0] < window_end:
                frame = heapq.heappop(pending)[2]
                # Samples before the timeline start are out of range, not late.
                late_samples = min(frame.end_index, emitted_end_index) - max(frame.start_index, 0)
                if late_samples > 0:
                    self.report.late_sample_count += late_samples
                retained.append(frame)
            retained = [frame for frame in retained if frame.end_index > window_start]
            no_more_frames = not pending and lookahead is None
            if self._end_index is None and no_more_frames and not any(f.end_index > block_start for f in retained):
                break
            window_samples, window_coverage = self._render_window(retained, window_start, window_end, channel_count)
            if self._fade_samples:
                window_samples = apply_gap_crossfades(window_samples, window_coverage, self._fade_samples)
            crop = slice(self._fade_samples, self._fade_samples + (block_end - block_start))
            block_coverage = window_coverage[crop].copy()
            block = TimelineAudioBlock(
                block_start_sample_index=block_start,
                start_time_ns=self.timeline.time_ns_for_sample_index(block_start),
                samples=np.ascontiguousarray(window_samples[:, crop]),
                coverage=block_coverage,
                gaps=self._block_gaps(block_coverage, block_start),
            )
            self._account_block(block)
            emitted_end_index = block_end
            yield block
            block_start = block_end
        self._close_open_gap()

    def _earliest_start_from_each_chunk(self, chunk_frames: int) -> np.ndarray:
        """Per chunk of file frames: min placed start over that chunk and every later
        frame. Conservative within a chunk (it includes frames already read), so intake
        may read up to one chunk ahead, never too little."""
        placer = FrameTimelinePlacer(self.timeline, self._placement_config)
        chunk_minima: list[int] = []
        for position, record in enumerate(self._node_reader.iter_frame_records()):
            start_index = placer.place(record.start_time_ns, record.sample_count)
            if position % chunk_frames == 0:
                chunk_minima.append(start_index)
            else:
                chunk_minima[-1] = min(chunk_minima[-1], start_index)
        suffix_minima = np.minimum.accumulate(np.asarray(chunk_minima, dtype=np.int64)[::-1])[::-1]
        return suffix_minima

    def _placed_frames(self) -> Iterator[_PlacedFrame]:
        # Same placer rule, same file order as the index pass: identical placements.
        placer = FrameTimelinePlacer(self.timeline, self._placement_config)
        for write_sequence, (record, samples) in enumerate(self._node_reader.iter_frames()):
            start_index = placer.place(record.start_time_ns, record.sample_count)
            self.report.frames_placed += 1
            yield _PlacedFrame(start_index, write_sequence, samples)

    def _render_window(
        self, retained: list[_PlacedFrame], window_start: int, window_end: int, channel_count: int
    ) -> tuple[np.ndarray, np.ndarray]:
        window_length = window_end - window_start
        samples = np.zeros((channel_count, window_length), dtype=np.float32)
        coverage = np.zeros(window_length, dtype=np.bool_)
        # Overwrites are counted once, inside the block proper (not the margins).
        counted_start = self._fade_samples
        counted_end = window_length - self._fade_samples
        for frame in sorted(retained, key=lambda frame: frame.write_sequence):  # later writes overwrite
            overlap_start = max(window_start, frame.start_index)
            overlap_end = min(window_end, frame.end_index)
            if overlap_start >= overlap_end:
                continue
            target = slice(overlap_start - window_start, overlap_end - window_start)
            counted = coverage[max(target.start, counted_start) : min(target.stop, counted_end)]
            self.report.overwritten_sample_count += int(np.count_nonzero(counted))
            samples[:, target] = frame.samples[:, overlap_start - frame.start_index : overlap_end - frame.start_index]
            coverage[target] = True
        return samples, coverage

    def _block_gaps(self, block_coverage: np.ndarray, block_start: int) -> tuple[TimelineGap, ...]:
        return tuple(
            TimelineGap(
                start_sample_index=block_start + gap.start_index,
                sample_count=gap.sample_count,
                start_time_ns=self.timeline.time_ns_for_sample_index(block_start + gap.start_index),
            )
            for gap in find_coverage_gaps(block_coverage)
        )

    def _account_block(self, block: TimelineAudioBlock) -> None:
        report = self.report
        report.blocks_emitted += 1
        if self._fade_samples:
            report.crossfade_samples = self._fade_samples
        block_length = block.coverage.size
        block_end = block.block_start_sample_index + block_length
        for gap in block.gaps:
            report.gap_sample_count += gap.sample_count
            continues_previous = gap.start_sample_index == block.block_start_sample_index and report._open_gap_sample_count
            if continues_previous:
                report._open_gap_sample_count += gap.sample_count
            else:
                self._close_open_gap()
                report._open_gap_sample_count = gap.sample_count
            if gap.start_sample_index + gap.sample_count != block_end:
                self._close_open_gap()
        if not block.gaps:
            self._close_open_gap()

    def _close_open_gap(self) -> None:
        report = self.report
        if report._open_gap_sample_count:
            report.gap_count += 1
            report.longest_gap_sample_count = max(report.longest_gap_sample_count, report._open_gap_sample_count)
            report._open_gap_sample_count = 0
