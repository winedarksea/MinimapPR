"""A simulated 30-minute 4-channel 48 kHz recording streams through bounded memory.

The recording is ~691 MB of PCM16; the writer (queue + assembler + file
buffers) and the block reader (one block + retained frames) must stay a few
MB regardless of duration, so a 1-minute and a 30-minute run peak alike.
"""

from __future__ import annotations

import shutil
import time
import tracemalloc

import numpy as np

from minimappr.recording_store import (
    GapCrossfadeConfig,
    RawRecordingStoreReader,
    RawRecordingStoreWriter,
    RawStoreWriterState,
    TimelineBlockReader,
)
from tests.recording_store_test_support import (
    FRAME_DURATION_NS,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    pcm16_exact_frame,
    sensor_ids_for_node,
)

CHANNEL_COUNT = 4
SENSORS = sensor_ids_for_node("n1", CHANNEL_COUNT)
FRAME_POOL_SIZE = 8
# A real producer is paced by the network; the test paces on queue depth so it
# measures steady-state memory rather than a burst filling the drop-guard queue.
PRODUCER_PACING_QUEUE_DEPTH = 1024
PRODUCER_PACING_CHECK_EVERY_FRAMES = 64
READ_BLOCK_SAMPLES = SAMPLE_RATE_HZ
MAX_TRACED_PEAK_BYTES = 16 * 1024 * 1024
MAX_PEAK_GROWTH_RATIO_30_VS_1_MINUTE = 1.25
# Every 1000th frame is lost, so the reader also exercises gaps and fades.
LOST_FRAME_EVERY = 1000


def _simulate_recording(tmp_path, minutes: float) -> dict:
    frame_pool = [pcm16_exact_frame(np.random.default_rng(seed), CHANNEL_COUNT) for seed in range(FRAME_POOL_SIZE)]
    frame_count = int(minutes * 60 * SAMPLE_RATE_HZ / FRAME_SAMPLES)
    session_directory = tmp_path / f"rec_{minutes:g}min"
    tracemalloc.start()
    try:
        writer = RawRecordingStoreWriter(
            session_id="long", session_directory=session_directory, node_channel_map={"n1": SENSORS}
        )
        writer.start()
        for frame_index in range(frame_count):
            if frame_index % LOST_FRAME_EVERY == LOST_FRAME_EVERY - 1:
                continue
            frame = frame_pool[frame_index % FRAME_POOL_SIZE]
            for channel_index, sensor_id in enumerate(SENSORS):
                writer.append_sensor_frame(
                    sensor_id=sensor_id, sample_rate_hz=SAMPLE_RATE_HZ,
                    start_time_ns=frame_index * FRAME_DURATION_NS, samples=frame[channel_index],
                )
            if frame_index % PRODUCER_PACING_CHECK_EVERY_FRAMES == 0:
                while writer.status().queued_sensor_frames > PRODUCER_PACING_QUEUE_DEPTH:
                    time.sleep(0.001)
        status = writer.close(timeout_seconds=600)
        write_peak_bytes = tracemalloc.get_traced_memory()[1]

        tracemalloc.reset_peak()
        node = RawRecordingStoreReader(session_directory).open_node("n1")
        block_reader = TimelineBlockReader(
            node, timeline_start_time_ns=0, block_sample_count=READ_BLOCK_SAMPLES,
            end_time_ns=frame_count * FRAME_DURATION_NS, crossfade_config=GapCrossfadeConfig(),
        )
        samples_read = 0
        spot_checks_passed = 0
        for block in block_reader.blocks():
            samples_read += block.samples.shape[1]
            frame_index = block.block_start_sample_index // FRAME_SAMPLES
            if block.coverage[:FRAME_SAMPLES].all() and block.block_start_sample_index % FRAME_SAMPLES == 0:
                expected = frame_pool[frame_index % FRAME_POOL_SIZE][:, FRAME_SAMPLES // 2 : FRAME_SAMPLES // 2 + 8]
                spot_checks_passed += np.array_equal(block.samples[:, FRAME_SAMPLES // 2 : FRAME_SAMPLES // 2 + 8], expected)
        read_peak_bytes = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    audio_bytes = (session_directory / "audio" / "n1.wav").stat().st_size
    shutil.rmtree(session_directory)  # ~691 MB for 30 minutes; do not leave it in the pytest temp root
    return {
        "status": status,
        "frame_count": frame_count,
        "samples_read": samples_read,
        "gap_count": block_reader.report.gap_count,
        "spot_checks_passed": spot_checks_passed,
        "write_peak_bytes": write_peak_bytes,
        "read_peak_bytes": read_peak_bytes,
        "audio_bytes": audio_bytes,
    }


def test_thirty_minute_recording_streams_in_memory_independent_of_duration(tmp_path):
    one_minute = _simulate_recording(tmp_path, 1.0)
    thirty_minutes = _simulate_recording(tmp_path, 30.0)
    for run in (one_minute, thirty_minutes):
        assert run["status"].state is RawStoreWriterState.CLOSED
        assert run["status"].nodes[0].sensor_frames_dropped == {}
        assert run["samples_read"] == run["frame_count"] * FRAME_SAMPLES
        assert run["gap_count"] == run["frame_count"] // LOST_FRAME_EVERY
        assert run["spot_checks_passed"] > 0
    lost_frames = thirty_minutes["frame_count"] // LOST_FRAME_EVERY
    assert thirty_minutes["audio_bytes"] > (thirty_minutes["frame_count"] - lost_frames) * FRAME_SAMPLES * CHANNEL_COUNT * 2
    print(
        f"\n1 min: write peak {one_minute['write_peak_bytes'] / 1e6:.2f} MB, read peak {one_minute['read_peak_bytes'] / 1e6:.2f} MB"
        f"\n30 min: write peak {thirty_minutes['write_peak_bytes'] / 1e6:.2f} MB, "
        f"read peak {thirty_minutes['read_peak_bytes'] / 1e6:.2f} MB, audio {thirty_minutes['audio_bytes'] / 1e6:.0f} MB"
    )
    for key in ("write_peak_bytes", "read_peak_bytes"):
        assert thirty_minutes[key] < MAX_TRACED_PEAK_BYTES
        assert thirty_minutes[key] < one_minute[key] * MAX_PEAK_GROWTH_RATIO_30_VS_1_MINUTE
