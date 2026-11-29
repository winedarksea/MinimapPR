"""Write-through raw recording store: per-node RF64 audio + frame timing log.

``append_sensor_frame`` is called inline on the ingest path (from
``ChunkedCaptureSessionBuffer.append``), so it only copies the frame and does a
non-blocking enqueue; a dedicated thread does all disk I/O. A full queue drops
the frame and counts it (the dropout is also logged in the timing log) rather
than stalling ingest. Any I/O error (disk full, permissions) moves the whole
store to ``FAILED`` with the error recorded in the status and, when the disk
allows it, in ``manifest.json``; nothing fails silently.
"""

from __future__ import annotations

import copy
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from minimappr.recording_store.frame_timing_log import RawStoreDropoutRecord
from minimappr.recording_store.node_frame_assembler import NodeFrameAssembler, SensorFrame
from minimappr.recording_store.node_raw_stream_sink import NodeRawStreamSink
from minimappr.recording_store.raw_store_config import RawStoreWriterConfig
from minimappr.recording_store.raw_store_layout import (
    SessionDirectoryLayout,
    node_audio_relative_path,
    node_frame_timing_log_relative_path,
)
from minimappr.recording_store.raw_store_status import (
    NodeRawStreamCounters,
    RawStoreDropReason,
    RawStoreWriterState,
    RawStoreWriteStatus,
    write_manifest_atomically,
)
from minimappr.recording_store.rf64_writer import BinaryFileOpener

logger = logging.getLogger(__name__)

_CLOSE_SENTINEL = object()


class RawRecordingStoreWriter:
    def __init__(
        self,
        *,
        session_id: str,
        session_directory: Path,
        node_channel_map: Mapping[str, Sequence[str]],
        config: RawStoreWriterConfig | None = None,
        binary_file_opener: BinaryFileOpener = open,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.session_id = session_id
        self.layout = SessionDirectoryLayout(Path(session_directory))
        self._config = config or RawStoreWriterConfig()
        self._monotonic_clock = monotonic_clock
        self._node_id_by_sensor_id: dict[str, str] = {}
        self._assemblers: dict[str, NodeFrameAssembler] = {}
        self._sinks: dict[str, NodeRawStreamSink] = {}
        for node_id, sensor_ids in node_channel_map.items():
            if not sensor_ids:
                continue
            for sensor_id in sensor_ids:
                if sensor_id in self._node_id_by_sensor_id:
                    raise ValueError(f"sensor {sensor_id!r} is mapped to more than one node")
                self._node_id_by_sensor_id[sensor_id] = node_id
            self._assemblers[node_id] = NodeFrameAssembler(
                channel_sensor_ids=tuple(sensor_ids),
                max_pending_partial_frames=self._config.max_pending_partial_frames_per_node,
            )
            counters = NodeRawStreamCounters(
                node_id=node_id,
                audio_file=node_audio_relative_path(node_id),
                frame_timing_log_file=node_frame_timing_log_relative_path(node_id),
                channel_sensor_ids=list(sensor_ids),
                sample_format=self._config.sample_format.value,
            )
            self._sinks[node_id] = NodeRawStreamSink(
                layout=self.layout, counters=counters, config=self._config, binary_file_opener=binary_file_opener
            )
        if not self._sinks:
            raise ValueError("node_channel_map has no node with sensors")
        self._queue: queue.Queue = queue.Queue(maxsize=self._config.max_queued_sensor_frames)
        # Producer-side drops waiting to be logged by the writer thread.
        self._pending_dropouts: deque[tuple[str, RawStoreDropoutRecord]] = deque()
        self._producer_drop_counts: dict[str, dict[str, int]] = {node_id: {} for node_id in self._sinks}
        self._unlogged_dropout_counts: dict[str, int] = dict.fromkeys(self._sinks, 0)
        self._producer_drop_lock = threading.Lock()
        self._counters_lock = threading.Lock()
        self._accepting = False
        self._state = RawStoreWriterState.CREATED
        self._error: str | None = None
        self._thread = threading.Thread(target=self._run, name=f"raw-store-{session_id}", daemon=True)

    # ── producer side (ingest path) ───────────────────────────────────────────

    def start(self) -> None:
        if self._state is not RawStoreWriterState.CREATED:
            raise RuntimeError(f"raw store writer already {self._state.value}")
        self._state = RawStoreWriterState.WRITING
        self._accepting = True
        self._thread.start()

    def wants_sensor(self, sensor_id: str) -> bool:
        return sensor_id in self._node_id_by_sensor_id

    def append_sensor_frame(
        self,
        *,
        sensor_id: str,
        sample_rate_hz: int,
        start_time_ns: int,
        samples: np.ndarray,
        start_sample_index: int | None = None,
        time_quality: str | None = None,
        sequence: int | None = None,
    ) -> bool:
        """Enqueue one mono frame without blocking; False when it was not stored."""
        node_id = self._node_id_by_sensor_id.get(sensor_id)
        if node_id is None:
            return False
        frame_samples = np.array(samples, dtype=np.float32, copy=True)
        if frame_samples.ndim != 1:
            raise ValueError("append_sensor_frame expects mono samples")
        if frame_samples.size == 0:
            return False
        if not self._accepting:
            self._record_producer_drop(node_id, sensor_id, start_time_ns, frame_samples.size,
                                       RawStoreDropReason.WRITER_NOT_ACCEPTING, log_it=False)
            return False
        sensor_frame = SensorFrame(sensor_id, int(sample_rate_hz), int(start_time_ns), frame_samples,
                                   start_sample_index, time_quality, sequence)
        try:
            self._queue.put_nowait((node_id, sensor_frame))
        except queue.Full:
            self._record_producer_drop(node_id, sensor_id, start_time_ns, frame_samples.size,
                                       RawStoreDropReason.QUEUE_FULL, log_it=True)
            return False
        return True

    def close(self, timeout_seconds: float | None = None) -> RawStoreWriteStatus:
        """Stop accepting, write everything queued, finalize headers + manifest (blocking)."""
        self._accepting = False
        if self._state is RawStoreWriterState.CREATED:
            self._state = RawStoreWriterState.CLOSED
            return self.status()
        # The timeout bounds the whole close (real time, not the injectable refresh
        # clock): a writer stuck on I/O with a full queue must not hang the caller here.
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        while self._thread.is_alive():
            try:
                self._queue.put(_CLOSE_SENTINEL, timeout=self._config.queue_poll_interval_seconds)
                break
            except queue.Full:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"raw store writer {self.session_id} queue stayed full for {timeout_seconds} s"
                    ) from None
        self._thread.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            raise TimeoutError(f"raw store writer {self.session_id} did not finish within {timeout_seconds} s")
        return self.status()

    def status(self) -> RawStoreWriteStatus:
        with self._counters_lock:
            nodes = []
            for node_id, sink in self._sinks.items():
                counters = copy.deepcopy(sink.counters)
                with self._producer_drop_lock:
                    for reason, count in self._producer_drop_counts[node_id].items():
                        counters.sensor_frames_dropped[reason] = counters.sensor_frames_dropped.get(reason, 0) + count
                    counters.dropout_records_not_logged += self._unlogged_dropout_counts[node_id]
                nodes.append(counters)
        return RawStoreWriteStatus(
            session_id=self.session_id,
            state=self._state,
            error=self._error,
            queued_sensor_frames=self._queue.qsize(),
            nodes=tuple(nodes),
        )

    def _record_producer_drop(self, node_id, sensor_id, start_time_ns, sample_count, reason, *, log_it) -> None:
        with self._producer_drop_lock:
            node_counts = self._producer_drop_counts[node_id]
            node_counts[reason.value] = node_counts.get(reason.value, 0) + 1
            if not log_it:
                return
            if len(self._pending_dropouts) >= self._config.max_unlogged_dropout_records:
                self._unlogged_dropout_counts[node_id] += 1
                return
            self._pending_dropouts.append(
                (node_id, RawStoreDropoutRecord(sensor_id, int(start_time_ns), int(sample_count), reason.value))
            )

    # ── writer thread ─────────────────────────────────────────────────────────

    def _run(self) -> None:
        try:
            self.layout.create_directories()
            write_manifest_atomically(self.layout.manifest_path, self.status().to_manifest_payload())
            self._write_until_closed()
            self._finalize()
        except Exception as exc:  # noqa: BLE001 - any writer error is recorded as FAILED, never swallowed
            self._fail(exc)

    def _write_until_closed(self) -> None:
        last_refresh = self._monotonic_clock()
        while True:
            try:
                item = self._queue.get(timeout=self._config.queue_poll_interval_seconds)
            except queue.Empty:
                item = None
            if item is _CLOSE_SENTINEL:
                return
            with self._counters_lock:
                self._write_pending_dropouts()
                if item is not None:
                    node_id, sensor_frame = item
                    for frame in self._assemblers[node_id].add(sensor_frame):
                        self._sinks[node_id].write_frame(frame)
                    self._sinks[node_id].counters.duplicate_channel_writes = (
                        self._assemblers[node_id].duplicate_channel_writes
                    )
                if self._monotonic_clock() - last_refresh >= self._config.header_refresh_interval_seconds:
                    for sink in self._sinks.values():
                        sink.flush()
                    last_refresh = self._monotonic_clock()

    def _write_pending_dropouts(self) -> None:
        while self._pending_dropouts:
            node_id, dropout = self._pending_dropouts.popleft()
            self._sinks[node_id].write_dropout(dropout)

    def _finalize(self) -> None:
        with self._counters_lock:
            self._write_pending_dropouts()
            for node_id, assembler in self._assemblers.items():
                for frame in assembler.drain():
                    self._sinks[node_id].write_frame(frame)
            for sink in self._sinks.values():
                sink.close()
        self._state = RawStoreWriterState.CLOSED
        write_manifest_atomically(self.layout.manifest_path, self.status().to_manifest_payload())

    def _fail(self, exc: Exception) -> None:
        self._accepting = False
        self._state = RawStoreWriterState.FAILED
        self._error = f"{type(exc).__name__}: {exc}"
        logger.error("raw recording store %s failed: %s", self.session_id, self._error)
        for sink in self._sinks.values():
            sink.abandon()
        self._discard_queued_frames()
        try:
            write_manifest_atomically(self.layout.manifest_path, self.status().to_manifest_payload())
        except OSError as manifest_exc:
            self._error += f"; manifest not updated: {type(manifest_exc).__name__}: {manifest_exc}"

    def _discard_queued_frames(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if item is _CLOSE_SENTINEL:
                continue
            node_id, sensor_frame = item
            self._record_producer_drop(node_id, sensor_frame.sensor_id, sensor_frame.start_time_ns,
                                       sensor_frame.samples.size, RawStoreDropReason.WRITER_NOT_ACCEPTING,
                                       log_it=False)
