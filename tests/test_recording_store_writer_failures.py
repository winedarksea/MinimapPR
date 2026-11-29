"""Raw store writer: explicit failure state, non-blocking backpressure, partial frames."""

from __future__ import annotations

import errno
import json
import threading
import time

import numpy as np
import pytest

from minimappr.recording_store import (
    RawRecordingStoreReader,
    RawRecordingStoreWriter,
    RawStoreWriterConfig,
    RawStoreWriterState,
)
from tests.recording_store_test_support import (
    FRAME_DURATION_NS,
    append_node_frame,
    pcm16_exact_frame,
    sensor_ids_for_node,
)

T0_NS = 1_000_000_000_000
SENSORS = sensor_ids_for_node("n1", 4)


class _FileFailingAfterBytes:
    """Binary file whose writes fail with ENOSPC once ``byte_budget`` is spent."""

    def __init__(self, path, mode, byte_budget):
        self._file = open(path, mode)  # noqa: SIM115
        self._remaining = byte_budget

    def write(self, data):
        if len(data) > self._remaining:
            raise OSError(errno.ENOSPC, "No space left on device")
        self._remaining -= len(data)
        return self._file.write(data)

    def __getattr__(self, name):
        return getattr(self._file, name)


def _wait_until(predicate, timeout_seconds=10.0):
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached")


def _writer(tmp_path, config=None, opener=open):
    writer = RawRecordingStoreWriter(
        session_id="s", session_directory=tmp_path / "s", node_channel_map={"n1": SENSORS},
        config=config or RawStoreWriterConfig(), binary_file_opener=opener,
    )
    writer.start()
    return writer


def test_disk_full_moves_store_to_failed_state_with_recorded_error(tmp_path):
    rng = np.random.default_rng(1)
    writer = _writer(tmp_path, opener=lambda path, mode: _FileFailingAfterBytes(path, mode, byte_budget=20_000))
    for slot in range(4):
        frame = pcm16_exact_frame(rng, 4)
        for channel_index, sensor_id in enumerate(SENSORS):
            # Not asserted: the writer may already have failed on frame 3 and stopped accepting.
            writer.append_sensor_frame(
                sensor_id=sensor_id, sample_rate_hz=48_000, start_time_ns=T0_NS + slot * FRAME_DURATION_NS,
                samples=frame[channel_index],
            )
    _wait_until(lambda: writer.status().state is RawStoreWriterState.FAILED)
    rejected = writer.append_sensor_frame(sensor_id=SENSORS[0], sample_rate_hz=48_000, start_time_ns=T0_NS, samples=np.zeros(960, np.float32))
    assert rejected is False
    status = writer.close(timeout_seconds=10)
    assert status.state is RawStoreWriterState.FAILED
    assert "No space left" in status.error
    assert status.nodes[0].sensor_frames_dropped["writer_not_accepting"] >= 1
    manifest = json.loads((tmp_path / "s" / "manifest.json").read_text())
    assert manifest["writer_state"] == "failed" and "No space left" in manifest["error"]


def test_full_queue_drops_and_logs_frames_instead_of_blocking(tmp_path):
    rng = np.random.default_rng(2)
    writer_may_proceed = threading.Event()

    def stalling_opener(path, mode):
        writer_may_proceed.wait(timeout=30)
        return open(path, mode)  # noqa: SIM115

    writer = _writer(tmp_path, RawStoreWriterConfig(max_queued_sensor_frames=8), stalling_opener)
    started = time.monotonic()
    accepted_count = 0
    for slot in range(10):
        frame = pcm16_exact_frame(rng, 4)
        for channel_index, sensor_id in enumerate(SENSORS):
            accepted_count += writer.append_sensor_frame(
                sensor_id=sensor_id, sample_rate_hz=48_000, start_time_ns=T0_NS + slot * FRAME_DURATION_NS,
                samples=frame[channel_index],
            )
    assert time.monotonic() - started < 1.0  # never waited on the stalled disk
    assert accepted_count < 40
    writer_may_proceed.set()
    status = writer.close(timeout_seconds=30)
    assert status.state is RawStoreWriterState.CLOSED
    node = status.nodes[0]
    assert node.sensor_frames_dropped["queue_full"] == 40 - accepted_count
    reader_node = RawRecordingStoreReader(tmp_path / "s").open_node("n1")
    dropouts = list(reader_node.iter_dropouts())
    assert len(dropouts) == 40 - accepted_count
    assert {dropout.reason for dropout in dropouts} == {"queue_full"}


def test_missing_channel_is_written_as_zeros_and_named(tmp_path):
    rng = np.random.default_rng(3)
    writer = _writer(tmp_path, RawStoreWriterConfig(max_pending_partial_frames_per_node=2))
    frames = [pcm16_exact_frame(rng, 4) for _ in range(5)]
    for slot, frame in enumerate(frames):
        append_node_frame(writer, SENSORS, T0_NS + slot * FRAME_DURATION_NS, frame,
                          skip_channel_indices=(2,) if slot == 1 else ())
    status = writer.close(timeout_seconds=10)
    assert status.nodes[0].frames_with_missing_channels == 1
    read_back = list(RawRecordingStoreReader(tmp_path / "s").open_node("n1").iter_frames())
    assert [record.start_time_ns for record, _ in read_back] == [T0_NS + slot * FRAME_DURATION_NS for slot in range(5)]
    record, samples = read_back[1]
    assert record.missing_channel_indices == (2,)
    assert not samples[2].any()
    assert np.array_equal(samples[[0, 1, 3]], frames[1][[0, 1, 3]])


def test_non_pcm16_values_are_counted_not_silently_rounded(tmp_path):
    writer = _writer(tmp_path)
    frame = np.full((4, 960), 0.123456789, dtype=np.float32)
    append_node_frame(writer, SENSORS, T0_NS, frame)
    status = writer.close(timeout_seconds=10)
    assert status.nodes[0].inexact_sample_count == 4 * 960


def test_store_is_readable_while_still_recording(tmp_path):
    rng = np.random.default_rng(4)
    writer = _writer(tmp_path, RawStoreWriterConfig(header_refresh_interval_seconds=1e-9))
    frames = [pcm16_exact_frame(rng, 4) for _ in range(3)]
    for slot, frame in enumerate(frames):
        append_node_frame(writer, SENSORS, T0_NS + slot * FRAME_DURATION_NS, frame)
    append_node_frame(writer, SENSORS, T0_NS + 3 * FRAME_DURATION_NS, frames[0])  # wakes a last refresh
    _wait_until(lambda: writer.status().nodes[0].frames_written >= 3)
    time.sleep(0.05)
    read_back = list(RawRecordingStoreReader(tmp_path / "s").open_node("n1").iter_frames())
    assert len(read_back) >= 3
    assert all(np.array_equal(samples, frame) for (_, samples), frame in zip(read_back, frames, strict=False))
    writer.close(timeout_seconds=10)


def test_lifecycle_misuse_is_explicit(tmp_path):
    writer = _writer(tmp_path)
    with pytest.raises(RuntimeError):
        writer.start()
    assert writer.append_sensor_frame(sensor_id="other", sample_rate_hz=48_000, start_time_ns=0, samples=np.zeros(4)) is False
    writer.close(timeout_seconds=10)
    with pytest.raises(ValueError):
        RawRecordingStoreWriter(session_id="x", session_directory=tmp_path / "x", node_channel_map={"a": ["s"], "b": ["s"]})


def test_close_timeout_bounds_a_stuck_writer_with_a_full_queue(tmp_path):
    writer_may_proceed = threading.Event()

    def stalling_opener(path, mode):
        writer_may_proceed.wait(timeout=30)
        return open(path, mode)  # noqa: SIM115

    writer = _writer(tmp_path, RawStoreWriterConfig(max_queued_sensor_frames=4), stalling_opener)
    frame = pcm16_exact_frame(np.random.default_rng(3), 4)
    for slot in range(4):
        for channel_index, sensor_id in enumerate(SENSORS):
            writer.append_sensor_frame(
                sensor_id=sensor_id, sample_rate_hz=48_000, start_time_ns=T0_NS + slot * FRAME_DURATION_NS,
                samples=frame[channel_index],
            )
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        writer.close(timeout_seconds=0.5)
    assert time.monotonic() - started < 5.0
    writer_may_proceed.set()
    assert writer.close(timeout_seconds=30).state is RawStoreWriterState.CLOSED
