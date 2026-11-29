"""One node's RF64 audio file + frame timing log, written on the writer thread."""

from __future__ import annotations

from collections import deque

from minimappr.recording_store.frame_timing_log import (
    FrameTimingLogHeader,
    FrameTimingLogWriter,
    RawStoreDropoutRecord,
    RawStoreFrameRecord,
)
from minimappr.recording_store.node_frame_assembler import AssembledNodeFrame
from minimappr.recording_store.raw_store_config import RawStoreWriterConfig
from minimappr.recording_store.raw_store_layout import SessionDirectoryLayout
from minimappr.recording_store.raw_store_status import NodeRawStreamCounters, RawStoreDropReason
from minimappr.recording_store.rf64_writer import BinaryFileOpener, Rf64PcmFileWriter


class NodeRawStreamSink:
    """Files open at the node's first frame, when its sample rate is known."""

    def __init__(
        self,
        *,
        layout: SessionDirectoryLayout,
        counters: NodeRawStreamCounters,
        config: RawStoreWriterConfig,
        binary_file_opener: BinaryFileOpener,
    ) -> None:
        self._layout = layout
        self.counters = counters
        self._config = config
        self._binary_file_opener = binary_file_opener
        self._audio_writer: Rf64PcmFileWriter | None = None
        self._timing_log_writer: FrameTimingLogWriter | None = None
        # Dropouts seen before the first frame (files not open yet).
        self._early_dropouts: deque[RawStoreDropoutRecord] = deque()

    def write_frame(self, frame: AssembledNodeFrame) -> None:
        if self._audio_writer is None:
            self._open(frame.sample_rate_hz, frame.start_time_ns)
        assert self._audio_writer is not None and self._timing_log_writer is not None
        if frame.sample_rate_hz != self.counters.sample_rate_hz:
            self.counters.count_drop(RawStoreDropReason.SAMPLE_RATE_MISMATCH)
            self._timing_log_writer.write_dropout(
                RawStoreDropoutRecord(
                    sensor_id=self.counters.node_id,
                    start_time_ns=frame.start_time_ns,
                    sample_count=int(frame.channels_first.shape[1]),
                    reason=RawStoreDropReason.SAMPLE_RATE_MISMATCH.value,
                )
            )
            return
        file_sample_offset = self._audio_writer.write_channels_first(frame.channels_first)
        self._timing_log_writer.write_frame(
            RawStoreFrameRecord(
                file_sample_offset=file_sample_offset,
                sample_count=int(frame.channels_first.shape[1]),
                start_time_ns=frame.start_time_ns,
                time_quality=frame.time_quality,
                sequence=frame.sequence,
                source_start_sample_index=frame.source_start_sample_index,
                missing_channel_indices=frame.missing_channel_indices,
            )
        )
        self.counters.frames_written += 1
        self.counters.sample_frames_written = self._audio_writer.sample_frames_written
        self.counters.inexact_sample_count = self._audio_writer.inexact_sample_count
        self.counters.is_rf64 = self._audio_writer.is_rf64
        if frame.missing_channel_indices:
            self.counters.frames_with_missing_channels += 1

    def write_dropout(self, dropout: RawStoreDropoutRecord) -> None:
        if self._timing_log_writer is None:
            if len(self._early_dropouts) >= self._config.max_unlogged_dropout_records:
                self.counters.dropout_records_not_logged += 1
            else:
                self._early_dropouts.append(dropout)
            return
        self._timing_log_writer.write_dropout(dropout)

    def flush(self) -> None:
        if self._audio_writer is not None and self._timing_log_writer is not None:
            # Audio first: a flushed timing record must never point past flushed audio.
            self._audio_writer.refresh_header()
            self._timing_log_writer.flush()
            self.counters.is_rf64 = self._audio_writer.is_rf64

    def close(self) -> None:
        if self._audio_writer is None or self._timing_log_writer is None:
            return
        self._audio_writer.close()
        self._timing_log_writer.close()
        self.counters.is_rf64 = self._audio_writer.is_rf64

    def abandon(self) -> None:
        """Release file handles after an I/O error without writing more."""
        if self._audio_writer is not None:
            self._audio_writer.abandon()
        if self._timing_log_writer is not None:
            try:
                self._timing_log_writer.close()
            except OSError:
                pass

    def _open(self, sample_rate_hz: int, first_frame_start_time_ns: int) -> None:
        node_id = self.counters.node_id
        self.counters.sample_rate_hz = sample_rate_hz
        self.counters.first_frame_start_time_ns = first_frame_start_time_ns
        self._audio_writer = Rf64PcmFileWriter(
            self._layout.node_audio_path(node_id),
            channel_count=len(self.counters.channel_sensor_ids),
            sample_rate_hz=sample_rate_hz,
            sample_format=self._config.sample_format,
            rf64_promotion_threshold_bytes=self._config.rf64_promotion_threshold_bytes,
            binary_file_opener=self._binary_file_opener,
        )
        timing_log_file = open(self._layout.node_frame_timing_log_path(node_id), "w", encoding="utf-8")  # noqa: SIM115
        self._timing_log_writer = FrameTimingLogWriter(
            timing_log_file,
            FrameTimingLogHeader(
                node_id=node_id,
                sample_rate_hz=sample_rate_hz,
                channel_sensor_ids=tuple(self.counters.channel_sensor_ids),
                sample_format=self._config.sample_format.value,
            ),
        )
        for dropout in self._early_dropouts:
            self._timing_log_writer.write_dropout(dropout)
        self._early_dropouts.clear()
