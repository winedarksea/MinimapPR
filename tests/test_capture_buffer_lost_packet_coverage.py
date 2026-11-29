"""A lost packet in a short (in-memory) session is a counted hole, exactly like the raw store.

Sessions under the in-memory bound render from the capture mirror. A dropped packet there must
come back as zeros at its timeline position with coverage False (never spliced, never reported
as covered), and the render audio must match the raw-store read of the same session.
"""

from __future__ import annotations

import asyncio
import functools
import time

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.capture_session import CaptureSessionManager, CaptureStartRequest, CaptureState
from minimappr.core.capture_write_through import CaptureRenderAudioSource
from minimappr.recording_render.audio_extraction import load_session_listener_audio
from minimappr.recording_render.raw_store_audio_source import read_node_audio_from_raw_store
from minimappr.recording_store.raw_store_config import GapCrossfadeConfig

SAMPLE_RATE_HZ = 48_000
FRAME_SAMPLES = 960
FRAME_COUNT = 50
LOST_FRAME_INDEX = 20
T0_NS = 1_764_000_000_000_000_000
NODE_ID = "node-a"
SENSOR_IDS = [f"{NODE_ID}:mic{index}" for index in range(4)]
PCM16_FULL_SCALE = 32768.0
GAP_FADE_SAMPLES = GapCrossfadeConfig().fade_samples(SAMPLE_RATE_HZ)


def _frame_start_ns(frame_index: int) -> int:
    return T0_NS + frame_index * FRAME_SAMPLES * 1_000_000_000 // SAMPLE_RATE_HZ


class _SceneWallClock:
    def __init__(self) -> None:
        self.now_ns = T0_NS

    def __call__(self) -> int:
        return self.now_ns


async def _wait_for(predicate, timeout_seconds: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


def _object_recording_config(tmp_path):
    return Settings(
        object_recording_max_duration_seconds=60.0,
        object_recording_raw_write_through_enabled=True,
        object_recording_raw_root_dir=tmp_path / "recordings_raw",
    ).object_recording_config()


@pytest.mark.asyncio
async def test_lost_packet_in_memory_is_a_counted_hole_matching_the_raw_store(tmp_path):
    wall_clock = _SceneWallClock()
    manager = CaptureSessionManager(
        object_recording_config_provider=functools.partial(_object_recording_config, tmp_path),
        wall_clock_ns=wall_clock,
    )
    reads: dict[str, object] = {}

    async def read_both_sources(record) -> None:
        assert record.render_audio_source == CaptureRenderAudioSource.CAPTURE_BUFFER.value
        start_ns, end_ns = record.start_time_ns, record.end_time_ns
        reads["memory"], _ = await load_session_listener_audio(
            record, None, start_ns, end_ns, scratch_dir=tmp_path / "scratch_memory"
        )
        reads["raw"], _ = await asyncio.to_thread(
            read_node_audio_from_raw_store, record.raw_store_path, NODE_ID,
            start_time_ns=start_ns, end_time_ns=end_ns, scratch_dir=tmp_path / "scratch_raw",
        )

    manager.set_post_process_callback(read_both_sources)
    live_buffer = MultiSensorBuffer(max_duration_seconds=5.0)
    record = await manager.start(CaptureStartRequest(
        stream_key=NODE_ID, work_dir=tmp_path / "captures", multi_sensor_buffer=live_buffer,
        channel_sensor_ids=list(SENSOR_IDS), max_duration_s=60.0, record_video=False,
    ))
    rng = np.random.default_rng(11)
    # PCM16-exact values: the raw store holds 16-bit PCM, so both sources can be compared exactly.
    codes = rng.integers(-16384, 16384, size=(FRAME_COUNT, len(SENSOR_IDS), FRAME_SAMPLES))
    frames = (codes / PCM16_FULL_SCALE).astype(np.float32)
    for frame_index in range(FRAME_COUNT):
        if frame_index == LOST_FRAME_INDEX:
            continue
        for channel_index, sensor_id in enumerate(SENSOR_IDS):
            await live_buffer.append(
                sensor_id, SAMPLE_RATE_HZ, _frame_start_ns(frame_index), frames[frame_index, channel_index],
                start_sample_index=frame_index * FRAME_SAMPLES, time_quality="gps_locked", sequence=frame_index,
            )
    wall_clock.now_ns = _frame_start_ns(FRAME_COUNT)
    await manager.stop(record.session_id)
    await _wait_for(lambda: record.state in (CaptureState.COMPLETED, CaptureState.FAILED))
    assert record.state is CaptureState.COMPLETED, record.error

    memory, raw = reads["memory"], reads["raw"]
    assert memory.sample_count == raw.sample_count == FRAME_COUNT * FRAME_SAMPLES
    assert memory.uncovered_sample_count == raw.uncovered_sample_count == FRAME_SAMPLES
    hole = slice(LOST_FRAME_INDEX * FRAME_SAMPLES, (LOST_FRAME_INDEX + 1) * FRAME_SAMPLES)
    assert not memory.coverage[hole].any()
    assert np.array_equal(memory.coverage, raw.coverage)
    assert not np.any(memory.samples[:, hole])
    # Not spliced: audio after the hole sits at its own timeline position (frame 30 checked away
    # from the gap-edge fades), and the in-memory render equals the raw-store render sample for sample.
    later = slice(30 * FRAME_SAMPLES, 31 * FRAME_SAMPLES)
    assert np.array_equal(memory.samples[:, later], frames[30])
    # The raw-store reader also fades the recording's first and last samples in/out (nothing
    # precedes or follows it); the comparison skips those two fades.
    between_end_fades = slice(GAP_FADE_SAMPLES, memory.sample_count - GAP_FADE_SAMPLES)
    np.testing.assert_array_equal(memory.samples[:, between_end_fades], np.asarray(raw.samples)[:, between_end_fades])
    # Gap edges are faded (raised cosine), not hard cuts: the last sample before the hole is near 0 gain.
    last_before_hole = frames[LOST_FRAME_INDEX - 1][:, -1]
    assert np.all(np.abs(memory.samples[:, hole.start - 1]) <= 0.01 * np.abs(last_before_hole))
