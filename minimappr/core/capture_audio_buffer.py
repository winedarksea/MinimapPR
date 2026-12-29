"""Per-session audio capture buffers for IAMF recording.

These buffers mirror incoming frame-sized chunks so the live rolling
MultiSensorBuffer can keep pruning normally during a recording session.
Pre-allocated flat arrays avoid per-frame heap allocation and eliminate
GC pressure during long recordings.

The in-memory mirror is bounded (``CaptureWriteThroughConfig.in_memory_capture_bound_seconds``)
while a session may run longer: every frame is also forwarded to the
session's raw write-through store (non-blocking enqueue), and the buffer
counts what it could not hold. An incomplete buffer refuses ``extract_range``
so a render can never silently use a truncated capture; it must read the raw
store instead.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from minimappr.core.captured_node_report import CapturedNodeReport
from minimappr.core.captured_packet_timing import CapturedFrameTiming

if TYPE_CHECKING:
    from minimappr.recording_store.raw_store_writer import RawRecordingStoreWriter


class IncompleteInMemoryCaptureError(RuntimeError):
    """The in-memory mirror lost samples (bound exceeded or timeline reset); render from the raw store."""


@dataclass(frozen=True, slots=True)
class InMemoryCaptureCompleteness:
    """What the bounded in-memory mirror failed to hold, summed over sensors."""

    bound_seconds: float
    samples_beyond_bound: int
    timeline_resets: int
    # Samples of frames that arrived placed before the buffer's first sample
    # (a late/reordered first frame); the mirror cannot grow backwards.
    samples_before_start: int = 0

    @property
    def complete(self) -> bool:
        return self.samples_beyond_bound == 0 and self.timeline_resets == 0 and self.samples_before_start == 0

    def describe(self) -> str:
        return (
            f"in-memory capture (bound {self.bound_seconds:.1f} s) is incomplete: "
            f"{self.samples_beyond_bound} samples past the bound, {self.samples_before_start} samples "
            f"before its start, {self.timeline_resets} timeline resets"
        )


@dataclass(slots=True)
class _CapturedSensorStream:
    sample_rate_hz: int
    max_duration_seconds: float
    _max_samples: int = field(init=False, default=0)
    _timeline_origin_ns: int | None = field(init=False, default=None)
    _timeline_origin_sample_index: int = field(init=False, default=0)
    _buffer_start_sample_index: int | None = field(init=False, default=None)
    _write_local_end: int = field(init=False, default=0)
    _samples: np.ndarray = field(init=False, default_factory=lambda: np.zeros(0, dtype=np.float32))
    _coverage: np.ndarray = field(init=False, default_factory=lambda: np.zeros(0, dtype=np.bool_))
    # (global sample index of the chunk, its packets) for every chunk written, in
    # write order; bounded like the samples (a chunk past the buffer end is not
    # recorded, a timeline reset clears it). The packet tuple is shared by all of
    # a node's channels, so an append costs one reference however many packets it
    # holds. Writes may overlap (re-delivered uploads, frames placed by time outside
    # the snap tolerance); ``frame_timings_in_range`` resolves them like the samples.
    _chunk_packet_timings: list[tuple[int, Sequence[CapturedFrameTiming]]] = field(init=False, default_factory=list)
    _boot_session: str | None = field(init=False, default=None)
    # Added to the node's sample index: it counts from zero again after a reboot,
    # which would write the new audio over the old.
    _sample_index_shift: int = field(init=False, default=0)
    # Samples that landed past the pre-allocated end (session longer than the bound).
    samples_beyond_bound: int = field(init=False, default=0)
    # Samples placed before the buffer start (dropped: the buffer cannot grow backwards).
    samples_before_start: int = field(init=False, default=0)
    # Timestamp jumps larger than the bound wipe the buffer; each one loses audio.
    timeline_resets: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self._max_samples = max(1, int(round(self.max_duration_seconds * self.sample_rate_hz)))
        self._samples = np.zeros(self._max_samples, dtype=np.float32)
        self._coverage = np.zeros(self._max_samples, dtype=np.bool_)

    def append(
        self,
        start_time_ns: int,
        samples: np.ndarray,
        *,
        start_sample_index: int | None = None,
        end_sample_index: int | None = None,
        packet_timings: Sequence[CapturedFrameTiming],
    ) -> None:
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("CapturedSensorStream expects mono samples")
        if samples.size == 0:
            return

        explicit_sample_coverage = start_sample_index is not None
        if explicit_sample_coverage and end_sample_index is None:
            end_sample_index = start_sample_index + samples.size
        if explicit_sample_coverage and end_sample_index is not None:
            if end_sample_index < start_sample_index:
                raise ValueError("end_sample_index must be >= start_sample_index")
            if (end_sample_index - start_sample_index) != samples.size:
                raise ValueError("Explicit sample coverage must match appended sample count")

        boot_session = packet_timings[0].boot_session
        if boot_session is not None and boot_session != self._boot_session:
            if self._boot_session is not None and explicit_sample_coverage:
                self._sample_index_shift = self._time_to_sample_index(start_time_ns) - start_sample_index
            self._boot_session = boot_session
        if explicit_sample_coverage:
            start_sample_index += self._sample_index_shift

        if self._timeline_origin_ns is None:
            self._timeline_origin_ns = start_time_ns
            self._timeline_origin_sample_index = start_sample_index or 0
            incoming_start_sample_index = start_sample_index or 0
        elif explicit_sample_coverage:
            expected_start_time_ns = self._sample_index_to_time_ns(start_sample_index)
            reset_threshold_ns = int(round(self.max_duration_seconds * 1_000_000_000))
            timestamp_correction_ns = abs(start_time_ns - expected_start_time_ns)
            if timestamp_correction_ns > reset_threshold_ns:
                self.timeline_resets += 1
                self._timeline_origin_ns = start_time_ns
                self._timeline_origin_sample_index = start_sample_index or 0
                self._samples[:] = 0
                self._coverage[:] = False
                self._buffer_start_sample_index = None
                self._write_local_end = 0
                self._chunk_packet_timings.clear()
            incoming_start_sample_index = start_sample_index
        else:
            incoming_start_sample_index = self._time_to_sample_index(start_time_ns)
            if self._buffer_start_sample_index is not None and self._write_local_end > 0:
                global_write_end = self._buffer_start_sample_index + self._write_local_end
                drift = incoming_start_sample_index - global_write_end
                snap_tolerance = max(1, samples.size // 2)
                if -snap_tolerance < drift < snap_tolerance:
                    incoming_start_sample_index = global_write_end

        if self._buffer_start_sample_index is None:
            self._buffer_start_sample_index = incoming_start_sample_index

        buf_offset = incoming_start_sample_index - self._buffer_start_sample_index
        write_start = max(0, buf_offset)
        write_end = min(self._max_samples, buf_offset + samples.size)
        self.samples_beyond_bound += max(0, buf_offset + samples.size - max(self._max_samples, buf_offset))
        self.samples_before_start += min(samples.size, max(0, -buf_offset))
        if write_start < write_end:
            src_start = write_start - buf_offset
            src_end = write_end - buf_offset
            self._samples[write_start:write_end] = samples[src_start:src_end]
            self._coverage[write_start:write_end] = True
            self._chunk_packet_timings.append((incoming_start_sample_index, packet_timings))
        if write_end > self._write_local_end:
            self._write_local_end = write_end

    @property
    def start_time_ns(self) -> int | None:
        if self._timeline_origin_ns is None or self._buffer_start_sample_index is None:
            return None
        return self._sample_index_to_time_ns(self._buffer_start_sample_index)

    def end_time_ns(self) -> int | None:
        if (
            self._timeline_origin_ns is None
            or self._buffer_start_sample_index is None
            or self._write_local_end == 0
        ):
            return None
        return self._sample_index_to_time_ns(
            self._buffer_start_sample_index + self._write_local_end
        )

    def render_range(self, start_ns: int, end_ns: int) -> tuple[np.ndarray, np.ndarray]:
        if self._timeline_origin_ns is None or self._buffer_start_sample_index is None:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.bool_)

        start_idx = self._time_to_sample_index(start_ns)
        end_idx = self._time_to_sample_index(end_ns)
        n_out = max(0, end_idx - start_idx)
        if n_out == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.bool_)

        out = np.zeros(n_out, dtype=np.float32)
        coverage = np.zeros(n_out, dtype=np.bool_)

        buf_start = self._buffer_start_sample_index
        buf_end = buf_start + self._max_samples
        overlap_start = max(start_idx, buf_start)
        overlap_end = min(end_idx, buf_end)
        if overlap_start < overlap_end:
            out_offset = overlap_start - start_idx
            buf_offset = overlap_start - buf_start
            length = overlap_end - overlap_start
            out[out_offset:out_offset + length] = self._samples[buf_offset:buf_offset + length]
            coverage[out_offset:out_offset + length] = self._coverage[buf_offset:buf_offset + length]

        return out, coverage

    def frame_timings_in_range(self, start_ns: int, end_ns: int) -> list[CapturedFrameTiming]:
        """Frames overlapping ``render_range(start_ns, end_ns)``, offsets relative to its first sample."""
        if self._timeline_origin_ns is None:
            return []
        range_start_index = self._time_to_sample_index(start_ns)
        range_end_index = self._time_to_sample_index(end_ns)
        frames_in_write_order = [
            packet._replace(sample_offset=chunk_start_index + packet.sample_offset - range_start_index)
            for chunk_start_index, packets in self._chunk_packet_timings
            for packet in packets
            if chunk_start_index + packet.sample_offset < range_end_index
            and chunk_start_index + packet.sample_offset + packet.sample_count > range_start_index
        ]
        return frame_timings_with_later_writes_winning(frames_in_write_order, self.sample_rate_hz)

    def _time_to_sample_index(self, time_ns: int) -> int:
        if self._timeline_origin_ns is None:
            raise ValueError("CapturedSensorStream timeline origin is not initialized")
        delta_ns = time_ns - self._timeline_origin_ns
        return self._timeline_origin_sample_index + self._round_divide(
            delta_ns * self.sample_rate_hz,
            1_000_000_000,
        )

    def _sample_index_to_time_ns(self, sample_index: int) -> int:
        if self._timeline_origin_ns is None:
            raise ValueError("CapturedSensorStream timeline origin is not initialized")
        return self._timeline_origin_ns + self._round_divide(
            (sample_index - self._timeline_origin_sample_index) * 1_000_000_000,
            self.sample_rate_hz,
        )

    @staticmethod
    def _round_divide(numerator: int, denominator: int) -> int:
        if numerator >= 0:
            return (numerator + denominator // 2) // denominator
        return -((-numerator + denominator // 2) // denominator)


def frame_timings_with_later_writes_winning(
    frames_in_write_order: Sequence[CapturedFrameTiming],
    sample_rate_hz: int,
) -> list[CapturedFrameTiming]:
    """Non-overlapping frame timings, sorted by ``sample_offset``.

    The sample buffer keeps the last write of every sample, so each sample's
    timing comes from the frame that wrote it last: an earlier frame keeps only
    the pieces no later frame overwrote (a fully re-delivered frame vanishes).
    A piece cut from a frame's front keeps that frame's packet timestamp
    advanced by the cut samples at the nominal rate. Walking newest-first with
    a sorted list of already-claimed spans keeps this O(n log n) per extract.
    """
    claimed_span_starts: list[int] = []
    claimed_span_ends: list[int] = []
    surviving_pieces: list[CapturedFrameTiming] = []
    for frame in reversed(frames_in_write_order):
        frame_start = frame.sample_offset
        frame_end = frame.sample_offset + frame.sample_count
        first_overlapping_span = bisect_right(claimed_span_ends, frame_start)
        span_index = first_overlapping_span
        uncovered_start = frame_start
        while span_index < len(claimed_span_starts) and claimed_span_starts[span_index] < frame_end:
            if claimed_span_starts[span_index] > uncovered_start:
                surviving_pieces.append(
                    _frame_timing_piece(frame, uncovered_start, claimed_span_starts[span_index], sample_rate_hz)
                )
            uncovered_start = max(uncovered_start, claimed_span_ends[span_index])
            span_index += 1
        if uncovered_start < frame_end:
            surviving_pieces.append(_frame_timing_piece(frame, uncovered_start, frame_end, sample_rate_hz))
        merged_span_start = frame_start
        merged_span_end = frame_end
        if span_index > first_overlapping_span:
            merged_span_start = min(frame_start, claimed_span_starts[first_overlapping_span])
            merged_span_end = max(frame_end, claimed_span_ends[span_index - 1])
        claimed_span_starts[first_overlapping_span:span_index] = [merged_span_start]
        claimed_span_ends[first_overlapping_span:span_index] = [merged_span_end]
    return sorted(surviving_pieces, key=lambda piece: piece.sample_offset)


def _frame_timing_piece(
    frame: CapturedFrameTiming,
    piece_start: int,
    piece_end: int,
    sample_rate_hz: int,
) -> CapturedFrameTiming:
    if piece_start == frame.sample_offset and piece_end == frame.sample_offset + frame.sample_count:
        return frame
    leading_cut_samples = piece_start - frame.sample_offset
    return frame._replace(
        sample_offset=piece_start,
        sample_count=piece_end - piece_start,
        start_time_ns=frame.start_time_ns + round(leading_cut_samples * 1_000_000_000 / sample_rate_hz),
    )


class ChunkedCaptureSessionBuffer:
    """Per-session raw capture mirror with O(frame) append cost."""

    def __init__(self, sensor_ids: list[str], max_duration_seconds: float) -> None:
        self.sensor_ids = list(sensor_ids)
        self._sensor_id_set = set(sensor_ids)
        self._max_duration_seconds = max_duration_seconds
        self._streams: dict[str, _CapturedSensorStream] = {}
        self._raw_store_writer: RawRecordingStoreWriter | None = None
        self._node_reports: dict[str, CapturedNodeReport] = {}

    def record_node_report(self, report: CapturedNodeReport) -> None:
        self._node_reports[report.node.id] = report.following(self._node_reports.get(report.node.id))

    def node_report(self, node_id: str) -> CapturedNodeReport | None:
        """The node's own latest report during the session; None if no ingest path left one."""
        return self._node_reports.get(node_id)

    def wants_sensor(self, sensor_id: str) -> bool:
        return sensor_id in self._sensor_id_set

    def attach_raw_store_writer(self, writer: RawRecordingStoreWriter) -> None:
        """Forward every accepted frame to ``writer`` (its append only copies + enqueues)."""
        self._raw_store_writer = writer

    def in_memory_completeness(self) -> InMemoryCaptureCompleteness:
        return InMemoryCaptureCompleteness(
            bound_seconds=self._max_duration_seconds,
            samples_beyond_bound=sum(stream.samples_beyond_bound for stream in self._streams.values()),
            timeline_resets=sum(stream.timeline_resets for stream in self._streams.values()),
            samples_before_start=sum(stream.samples_before_start for stream in self._streams.values()),
        )

    def append(
        self,
        *,
        sensor_id: str,
        sample_rate_hz: int,
        start_time_ns: int,
        samples: np.ndarray,
        start_sample_index: int | None = None,
        end_sample_index: int | None = None,
        time_quality: str | None = None,
        sequence: int | None = None,
        packet_timings: Sequence[CapturedFrameTiming] | None = None,
    ) -> None:
        """``packet_timings`` lists the firmware packets inside ``samples``; without it
        the chunk counts as one packet with ``time_quality`` and ``sequence``."""
        if sensor_id not in self._sensor_id_set:
            return
        if self._raw_store_writer is not None:
            # Before the in-memory write so a frame past the bound still reaches disk.
            self._raw_store_writer.append_sensor_frame(
                sensor_id=sensor_id,
                sample_rate_hz=sample_rate_hz,
                start_time_ns=start_time_ns,
                samples=samples,
                start_sample_index=start_sample_index,
                time_quality=time_quality,
                sequence=sequence,
            )
        stream = self._streams.get(sensor_id)
        if stream is None:
            stream = _CapturedSensorStream(
                sample_rate_hz=sample_rate_hz,
                max_duration_seconds=self._max_duration_seconds,
            )
            self._streams[sensor_id] = stream
        elif stream.sample_rate_hz != sample_rate_hz:
            raise ValueError(
                f"Capture session sample rate mismatch for {sensor_id}: "
                f"{stream.sample_rate_hz} != {sample_rate_hz}"
            )
        stream.append(
            start_time_ns=start_time_ns,
            samples=samples,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
            packet_timings=packet_timings
            or (CapturedFrameTiming(0, int(np.size(samples)), int(start_time_ns), time_quality, sequence),),
        )

    def frame_timings_in_range(self, sensor_id: str, start_ns: int, end_ns: int) -> list[CapturedFrameTiming]:
        """Per-frame packet timing of one sensor over the range ``extract_range`` renders."""
        stream = self._streams.get(sensor_id)
        if stream is None:
            return []
        return stream.frame_timings_in_range(start_ns, end_ns)

    def extract_range(
        self,
        sensor_ids: list[str],
        start_ns: int,
        end_ns: int,
    ) -> tuple[np.ndarray, int, dict]:
        channels, sample_rate_hz, sync_diag, _coverage = self.extract_range_with_coverage(sensor_ids, start_ns, end_ns)
        return channels, sample_rate_hz, sync_diag

    def extract_range_with_coverage(
        self,
        sensor_ids: list[str],
        start_ns: int,
        end_ns: int,
    ) -> tuple[np.ndarray, int, dict, np.ndarray]:
        """``extract_range`` plus the per-sample coverage mask (True only where every channel
        received a packet). Lost packets are zeros at their timeline position, never spliced."""
        completeness = self.in_memory_completeness()
        if not completeness.complete:
            raise IncompleteInMemoryCaptureError(completeness.describe() + "; render from the raw store")
        sample_rate_hz = 0
        actual_start_ns = start_ns
        actual_end_ns = start_ns
        rendered_channels: list[np.ndarray] = []
        coverages: list[np.ndarray] = []

        for sensor_id in sensor_ids:
            stream = self._streams.get(sensor_id)
            if stream is None:
                rendered_channels.append(np.zeros(0, dtype=np.float32))
                coverages.append(np.zeros(0, dtype=np.bool_))
                continue
            if sample_rate_hz == 0:
                sample_rate_hz = stream.sample_rate_hz
                if stream.start_time_ns is not None:
                    actual_start_ns = max(start_ns, stream.start_time_ns)
                stream_end_ns = stream.end_time_ns()
                if stream_end_ns is not None:
                    actual_end_ns = min(end_ns, stream_end_ns)
            channel, coverage = stream.render_range(start_ns, end_ns)
            rendered_channels.append(channel)
            coverages.append(coverage)

        if sample_rate_hz == 0:
            raise RuntimeError("no audio data found in capture session buffer for time range")
        if all(channel.size == 0 for channel in rendered_channels):
            raise RuntimeError("no audio data after range extraction")

        n_samples = max(channel.size for channel in rendered_channels)
        if n_samples == 0:
            raise RuntimeError("no audio data after range extraction")

        aligned_channels: list[np.ndarray] = []
        aligned_coverages: list[np.ndarray] = []
        for channel, coverage in zip(rendered_channels, coverages, strict=False):
            if channel.size < n_samples:
                padded_channel = np.zeros(n_samples, dtype=np.float32)
                padded_coverage = np.zeros(n_samples, dtype=np.bool_)
                padded_channel[: channel.size] = channel
                padded_coverage[: coverage.size] = coverage
                aligned_channels.append(padded_channel)
                aligned_coverages.append(padded_coverage)
            else:
                aligned_channels.append(channel[:n_samples])
                aligned_coverages.append(coverage[:n_samples])

        channels = np.vstack(aligned_channels)
        channel_coverage_ratios: list[float] = []
        coverage_warnings: list[str] = []
        for index, coverage in enumerate(aligned_coverages):
            coverage_ratio = 0.0 if coverage.size == 0 else float(np.count_nonzero(coverage)) / float(n_samples)
            channel_coverage_ratios.append(coverage_ratio)
            if coverage_ratio < 0.5:
                sensor_label = sensor_ids[index] if index < len(sensor_ids) else f"ch{index}"
                coverage_warnings.append(
                    f"sensor {sensor_label} has {coverage_ratio:.0%} coverage in the requested range"
                )

        sync_diag = {
            "requested_start_ns": start_ns,
            "requested_end_ns": end_ns,
            "actual_audio_start_ns": actual_start_ns,
            "actual_audio_end_ns": actual_end_ns,
            "capture_rate_hz": sample_rate_hz,
            "n_streams": len(self._streams),
            "n_samples": n_samples,
            "source": "python_capture_session",
            "channel_coverage_ratios": channel_coverage_ratios,
            "coverage_warnings": coverage_warnings,
        }
        all_channels_covered = np.logical_and.reduce(np.vstack(aligned_coverages), axis=0)
        return channels, sample_rate_hz, sync_diag, all_channels_covered
