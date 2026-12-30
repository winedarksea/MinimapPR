"""R10: raw write-through capture, configurable cap with auto-stop, failed encode keeps raw audio."""

from __future__ import annotations

import asyncio
import functools
import threading
import time

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer, IncompleteInMemoryCaptureError
from minimappr.core.capture_session import CaptureSessionManager, CaptureStartRequest, CaptureState
from minimappr.core.capture_session_rows import capture_session_record_from_row
from minimappr.core.capture_write_through import CaptureWriteThroughConfig
from minimappr.recording_render.audio_extraction import extract_capture_audio
from minimappr.recording_store import RawRecordingStoreReader, RawRecordingStoreWriter, RawStoreWriterConfig
from minimappr.storage.db import Storage

SAMPLE_RATE_HZ = 8_000
FRAME_SAMPLES = 800  # 100 ms frames keep a >5-minute session fast to simulate
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE_HZ
FRAME_DURATION_NS = FRAME_SAMPLES * 1_000_000_000 // SAMPLE_RATE_HZ
T0_NS = 1_764_000_000_000_000_000
NODE_ID = "node-a"
SENSOR_IDS = [f"{NODE_ID}:ch{index}" for index in range(4)]


@pytest.fixture(autouse=True)
def packets_on_a_made_up_timeline(monkeypatch) -> None:
    """Packet times here are not today's and run faster than the clock: a session would call them impossible."""
    start_capture = MultiSensorBuffer.start_capture

    async def start_without_server_time(self, *args, session_started_ns=None, **kwargs):
        return await start_capture(self, *args, **kwargs)

    monkeypatch.setattr(MultiSensorBuffer, "start_capture", start_without_server_time)


class _FakeMonotonicClock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds


def _pcm16_exact_frame(rng: np.random.Generator) -> np.ndarray:
    codes = rng.integers(-32768, 32768, size=(len(SENSOR_IDS), FRAME_SAMPLES), dtype=np.int32)
    return (codes.astype(np.float32) / np.float32(32768.0)).astype(np.float32)


def _object_recording_config(tmp_path, *, max_duration_seconds: float, write_through: bool = True):
    return Settings(
        object_recording_max_duration_seconds=max_duration_seconds,
        object_recording_raw_write_through_enabled=write_through,
        object_recording_raw_root_dir=tmp_path / "recordings_raw",
    ).object_recording_config()


def _request(tmp_path, *, max_duration_seconds: float) -> CaptureStartRequest:
    return CaptureStartRequest(
        stream_key=NODE_ID,
        work_dir=tmp_path / "captures",
        multi_sensor_buffer=MultiSensorBuffer(max_duration_seconds=5.0),
        channel_sensor_ids=list(SENSOR_IDS),
        max_duration_s=max_duration_seconds,
        record_video=False,
    )


def _append_frame(capture_buffer, frame_index: int, frame: np.ndarray) -> None:
    """One node frame the way MultiSensorBuffer mirrors it: one mono call per sensor (ingest path)."""
    for channel_index, sensor_id in enumerate(SENSOR_IDS):
        capture_buffer.append(
            sensor_id=sensor_id,
            sample_rate_hz=SAMPLE_RATE_HZ,
            start_time_ns=T0_NS + frame_index * FRAME_DURATION_NS,
            samples=frame[channel_index],
            start_sample_index=frame_index * FRAME_SAMPLES,
            time_quality="gps_locked",
            sequence=frame_index,
        )


async def _wait_for(predicate, timeout_seconds: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_session_past_in_memory_bound_is_complete_on_disk_and_auto_stops(tmp_path):
    """330 s session, 300 s in-memory bound (the old hard cap): every frame on disk, auto-stop at the cap."""
    cap_seconds = 330.0
    clock = _FakeMonotonicClock()
    manager = CaptureSessionManager(
        write_through_config=CaptureWriteThroughConfig(
            in_memory_capture_bound_seconds=300.0, auto_stop_poll_interval_seconds=0.001
        ),
        object_recording_config_provider=functools.partial(
            _object_recording_config, tmp_path, max_duration_seconds=cap_seconds
        ),
        monotonic_clock=clock,
    )
    rendered_sources: list[str | None] = []
    capture_buffer_seen = []

    async def render(record):
        rendered_sources.append(record.render_audio_source)
        capture_buffer_seen.append(record.capture_audio_buffer)

    manager.set_post_process_callback(render)
    record = await manager.start(_request(tmp_path, max_duration_seconds=3600.0))
    assert record.state is CaptureState.RECORDING
    assert record.max_duration_seconds == cap_seconds  # request clamped to the config cap
    capture_buffer = record.capture_audio_buffer
    writer = record.raw_store_writer
    assert writer is not None

    rng = np.random.default_rng(3)
    written_frames: list[np.ndarray] = []
    while record.state is CaptureState.RECORDING:
        frame = _pcm16_exact_frame(rng)
        _append_frame(capture_buffer, len(written_frames), frame)
        written_frames.append(frame)
        clock.seconds = len(written_frames) * FRAME_SECONDS
        if writer.status().queued_sensor_frames > 2_000:
            await asyncio.sleep(0.005)  # live pace is 10 frames/s; keep the simulation inside the queue bound
        else:
            await asyncio.sleep(0)
        assert clock.seconds < cap_seconds + 60.0, "auto-stop never fired"

    await _wait_for(lambda: record.state in {CaptureState.COMPLETED, CaptureState.FAILED})
    assert record.state is CaptureState.COMPLETED, record.error
    assert record.stop_reason == "max_duration"
    assert clock.seconds >= cap_seconds
    assert rendered_sources == ["raw_store"]
    assert record.render_status["raw"] == "completed"
    assert "raw" not in record.render_errors

    # The bounded in-memory mirror refuses to render a truncated capture.
    completeness = capture_buffer_seen[0].in_memory_completeness()
    assert completeness.samples_beyond_bound > 0
    with pytest.raises(IncompleteInMemoryCaptureError):
        capture_buffer_seen[0].extract_range(SENSOR_IDS, T0_NS, T0_NS + int(cap_seconds * 1e9))
    # The render pipeline reads the raw store instead, even with the mirror re-attached (R13).
    record.capture_audio_buffer = capture_buffer_seen[0]
    channels, rate, diag = await extract_capture_audio(record, None, T0_NS, T0_NS + int(cap_seconds * 1e9))
    record.capture_audio_buffer = None
    assert rate == SAMPLE_RATE_HZ and diag["source"] == "raw_store"
    assert channels.shape[1] == int(round(cap_seconds * SAMPLE_RATE_HZ))
    full = np.concatenate(written_frames, axis=1)[:, : channels.shape[1]]
    fade = 240  # R6 fades 5 ms into the timeline start (an uncovered edge)
    assert np.array_equal(np.asarray(channels)[:, fade:], full[:, fade:])

    node = RawRecordingStoreReader(record.raw_store_path).open_node(NODE_ID)
    read_back = list(node.iter_frames())
    assert len(read_back) == len(written_frames)
    assert len(written_frames) * FRAME_SECONDS >= cap_seconds
    for frame_index, ((frame_record, samples), written) in enumerate(zip(read_back, written_frames, strict=True)):
        assert frame_record.sequence == frame_index
        assert frame_record.start_time_ns == T0_NS + frame_index * FRAME_DURATION_NS
        assert np.array_equal(samples, written)


@pytest.mark.asyncio
async def test_live_buffer_mirror_reaches_the_raw_store(tmp_path):
    """End to end through MultiSensorBuffer.append: mirrored frames land in the raw store."""
    manager = CaptureSessionManager(
        object_recording_config_provider=functools.partial(
            _object_recording_config, tmp_path, max_duration_seconds=60.0
        ),
    )
    request = _request(tmp_path, max_duration_seconds=60.0)
    live_buffer = request.multi_sensor_buffer
    record = await manager.start(request)
    rng = np.random.default_rng(5)
    frames = [_pcm16_exact_frame(rng) for _ in range(5)]
    for frame_index, frame in enumerate(frames):
        for channel_index, sensor_id in enumerate(SENSOR_IDS):
            await live_buffer.append(
                sensor_id=sensor_id,
                sample_rate_hz=SAMPLE_RATE_HZ,
                start_time_ns=T0_NS + frame_index * FRAME_DURATION_NS,
                samples=frame[channel_index],
            )
    await manager.stop(record.session_id)
    await _wait_for(lambda: record.state is CaptureState.COMPLETED)
    assert record.render_audio_source == "capture_buffer"
    read_back = list(RawRecordingStoreReader(record.raw_store_path).open_node(NODE_ID).iter_frames())
    assert len(read_back) == len(frames)
    for (_frame_record, samples), written in zip(read_back, frames, strict=True):
        assert np.array_equal(samples, written)


@pytest.mark.asyncio
async def test_failed_encode_keeps_raw_audio_and_session_row(tmp_path):
    storage = Storage(tmp_path / "db.sqlite")
    await storage.initialize()
    try:
        manager = CaptureSessionManager(
            object_recording_config_provider=functools.partial(
                _object_recording_config, tmp_path, max_duration_seconds=60.0
            ),
        )

        async def failing_encode(_record):
            raise RuntimeError("ffmpeg IAMF encode failed: exit 1")

        manager.set_post_process_callback(failing_encode)
        manager.set_session_update_callback(storage.upsert_capture_session)
        record = await manager.start(_request(tmp_path, max_duration_seconds=60.0))
        await storage.upsert_capture_session(record)
        rng = np.random.default_rng(9)
        frames = [_pcm16_exact_frame(rng) for _ in range(20)]
        for frame_index, frame in enumerate(frames):
            _append_frame(record.capture_audio_buffer, frame_index, frame)
        await manager.stop(record.session_id)
        await _wait_for(lambda: record.state is CaptureState.FAILED)

        row = await storage.get_capture_session(record.session_id)
    finally:
        await storage.close()

    assert row is not None and row["state"] == "failed"
    persisted = capture_session_record_from_row(row)
    assert "ffmpeg IAMF encode failed" in (persisted.error or "")
    assert persisted.render_errors["pipeline"] == persisted.error
    assert persisted.render_status["raw"] == "completed"
    assert persisted.stop_reason == "operator"
    assert persisted.render_audio_source == "capture_buffer"  # chosen before the encode, persisted with the row
    assert persisted.raw_store_path == record.raw_store_path and persisted.raw_store_path.is_dir()
    read_back = list(RawRecordingStoreReader(persisted.raw_store_path).open_node(NODE_ID).iter_frames())
    assert len(read_back) == len(frames)
    assert all(np.array_equal(samples, written) for (_r, samples), written in zip(read_back, frames, strict=True))


class _StallingFile:
    """Binary file whose writes block until ``release`` is set (a hung disk)."""

    def __init__(self, path, mode, release: threading.Event):
        self._file = open(path, mode)  # noqa: SIM115
        self._release = release

    def write(self, data):
        self._release.wait()
        return self._file.write(data)

    def __getattr__(self, name):
        return getattr(self._file, name)


@pytest.mark.asyncio
async def test_append_stays_non_blocking_with_a_stalled_writer(tmp_path):
    release = threading.Event()
    stalling_writer_factory = functools.partial(
        RawRecordingStoreWriter,
        config=RawStoreWriterConfig(max_queued_sensor_frames=64),
        binary_file_opener=lambda path, mode: _StallingFile(path, mode, release),
    )
    manager = CaptureSessionManager(
        object_recording_config_provider=functools.partial(
            _object_recording_config, tmp_path, max_duration_seconds=60.0
        ),
        raw_store_writer_factory=stalling_writer_factory,
    )
    record = await manager.start(_request(tmp_path, max_duration_seconds=60.0))
    rng = np.random.default_rng(11)
    frame = _pcm16_exact_frame(rng)
    frame_append_seconds: list[float] = []
    try:
        for frame_index in range(400):
            started = time.perf_counter()
            _append_frame(record.capture_audio_buffer, frame_index, frame)
            frame_append_seconds.append(time.perf_counter() - started)
    finally:
        release.set()
    # After release: the writer's status() waits on its counters lock while a write is stalled.
    status = record.raw_store_writer.status()

    # 4 mono appends per frame; a blocking enqueue would stall for the whole run.
    assert max(frame_append_seconds) < 0.05, max(frame_append_seconds)
    assert float(np.median(frame_append_seconds)) < 0.002
    assert sum(status.nodes[0].sensor_frames_dropped.values()) > 0

    await manager.stop(record.session_id)
    await _wait_for(lambda: record.state is CaptureState.COMPLETED)
    # In-memory mirror held the whole session; the raw store's losses are reported, not hidden.
    assert record.render_audio_source == "capture_buffer"
    assert record.render_status["raw"] == "completed"
    assert "dropped sensor frames" in record.render_errors["raw"]


@pytest.mark.asyncio
async def test_long_session_without_write_through_refuses_to_start(tmp_path):
    manager = CaptureSessionManager(
        write_through_config=CaptureWriteThroughConfig(in_memory_capture_bound_seconds=300.0),
        object_recording_config_provider=functools.partial(
            _object_recording_config, tmp_path, max_duration_seconds=1800.0, write_through=False
        ),
    )
    record = await manager.start(_request(tmp_path, max_duration_seconds=1800.0))
    assert record.state is CaptureState.FAILED
    assert "in-memory capture bound" in record.error
    assert record.raw_store_path is None


@pytest.mark.asyncio
async def test_raw_store_start_failure_is_recorded_and_long_sessions_refuse(tmp_path):
    def broken_writer_factory(**_kwargs):
        raise OSError("read-only file system")

    def manager_for(cap_seconds: float) -> CaptureSessionManager:
        return CaptureSessionManager(
            write_through_config=CaptureWriteThroughConfig(in_memory_capture_bound_seconds=300.0),
            object_recording_config_provider=functools.partial(
                _object_recording_config, tmp_path, max_duration_seconds=cap_seconds
            ),
            raw_store_writer_factory=broken_writer_factory,
        )

    short_manager = manager_for(60.0)
    short_record = await short_manager.start(_request(tmp_path, max_duration_seconds=60.0))
    assert short_record.state is CaptureState.RECORDING
    assert short_record.render_status["raw"] == "failed"
    assert "read-only file system" in short_record.render_errors["raw"]
    await short_manager.stop(short_record.session_id)
    await _wait_for(lambda: short_record.state is CaptureState.COMPLETED)
    assert short_record.render_audio_source == "capture_buffer"

    long_record = await manager_for(1800.0).start(_request(tmp_path, max_duration_seconds=1800.0))
    assert long_record.state is CaptureState.FAILED
    assert "read-only file system" in long_record.error


@pytest.mark.asyncio
async def test_finished_sessions_leave_the_in_memory_map_after_retention(tmp_path):
    now_ns = [T0_NS]
    manager = CaptureSessionManager(
        write_through_config=CaptureWriteThroughConfig(finished_session_memory_retention_seconds=10.0),
        wall_clock_ns=lambda: now_ns[0],
    )
    record = await manager.start(_request(tmp_path, max_duration_seconds=30.0))
    await manager.stop(record.session_id)
    await _wait_for(lambda: record.state is CaptureState.COMPLETED)
    assert manager.list_sessions() == [record]
    now_ns[0] += 11 * 1_000_000_000
    assert manager.list_sessions() == []
    assert manager.get(record.session_id) is None


@pytest.mark.asyncio
async def test_session_stopped_at_its_cap_keeps_frames_that_land_just_past_it(tmp_path):
    """Live 2026-12-07: a 120 s calibration session (no raw store) auto-stopped at
    its cap with ~0.4 s of frames still in flight; the mirror sized exactly to
    the cap overflowed, the session failed and the whole capture was lost."""
    cap_seconds = 10.0
    in_flight_seconds = 0.5
    manager = CaptureSessionManager(
        write_through_config=CaptureWriteThroughConfig(in_memory_capture_bound_seconds=300.0),
        object_recording_config_provider=functools.partial(
            _object_recording_config, tmp_path, max_duration_seconds=cap_seconds, write_through=False
        ),
    )
    record = await manager.start(_request(tmp_path, max_duration_seconds=cap_seconds))
    assert record.state is CaptureState.RECORDING
    capture_buffer = record.capture_audio_buffer
    rng = np.random.default_rng(5)
    for frame_index in range(int(round((cap_seconds + in_flight_seconds) / FRAME_SECONDS))):
        _append_frame(capture_buffer, frame_index, _pcm16_exact_frame(rng))
    assert capture_buffer.in_memory_completeness().complete
    await manager.stop(record.session_id)


def test_frame_earlier_than_the_mirror_start_marks_it_incomplete() -> None:
    sample_rate_hz = 48_000
    frame_samples = 960
    start_ns = 1_764_000_000_000_000_000
    buffer = ChunkedCaptureSessionBuffer(["node-a:mic0"], max_duration_seconds=10.0)
    frame = np.full(frame_samples, 0.1, dtype=np.float32)
    # The second frame arrives first; the reordered first frame lands before the mirror start.
    buffer.append(
        sensor_id="node-a:mic0", sample_rate_hz=sample_rate_hz, start_time_ns=start_ns + 20_000_000,
        samples=frame, start_sample_index=frame_samples,
    )
    assert buffer.in_memory_completeness().complete
    buffer.append(
        sensor_id="node-a:mic0", sample_rate_hz=sample_rate_hz, start_time_ns=start_ns,
        samples=frame, start_sample_index=0,
    )
    completeness = buffer.in_memory_completeness()
    assert completeness.samples_before_start == frame_samples
    assert not completeness.complete
    with pytest.raises(IncompleteInMemoryCaptureError):
        buffer.extract_range(["node-a:mic0"], start_ns, start_ns + 40_000_000)


def test_one_nodes_loss_does_not_refuse_another_nodes_audio() -> None:
    sample_rate_hz = 48_000
    frame_samples = 960
    start_ns = 1_764_000_000_000_000_000
    buffer = ChunkedCaptureSessionBuffer(["node-a:mic0", "node-b:mic0"], max_duration_seconds=10.0)
    frame = np.full(frame_samples, 0.1, dtype=np.float32)
    for sensor_id, frame_indices in (("node-a:mic0", (0, 1)), ("node-b:mic0", (1, 0))):
        for index in frame_indices:  # node-b's first frame arrives late and is lost
            buffer.append(
                sensor_id=sensor_id, sample_rate_hz=sample_rate_hz, start_time_ns=start_ns + index * 20_000_000,
                samples=frame, start_sample_index=index * frame_samples,
            )
    channels, _, _ = buffer.extract_range(["node-a:mic0"], start_ns, start_ns + 40_000_000)
    assert np.count_nonzero(channels) == 2 * frame_samples
    with pytest.raises(IncompleteInMemoryCaptureError):
        buffer.extract_range(["node-b:mic0"], start_ns, start_ns + 40_000_000)
