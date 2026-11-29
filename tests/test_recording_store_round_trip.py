"""Raw recording store: bit-exact write -> read round trip, RF64, layout/retention."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile

from minimappr.core.capture_session_rows import delete_capture_session_raw_store
from minimappr.recording_store import (
    RawRecordingStoreReader,
    RawRecordingStoreWriter,
    RawSampleFormat,
    RawStoreWriterConfig,
    RawStoreWriterState,
    TimelineBlockReader,
    raw_store_session_directory,
)
from minimappr.recording_store.rf64_format import read_pcm_file_layout
from tests.recording_store_test_support import (
    FRAME_DURATION_NS,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    append_node_frame,
    pcm16_exact_frame,
    sensor_ids_for_node,
)

T0_NS = 1_764_000_000_000_000_000
# Frame indices on the nominal 20 ms grid; 3, 4 and 9 are lost packets.
NODE_A_FRAME_SLOTS = [0, 1, 2, 5, 6, 7, 8, 10, 11]
NODE_B_FRAME_SLOTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]


def _write_two_node_store(tmp_path, sample_format=RawSampleFormat.PCM16, **config_overrides):
    rng = np.random.default_rng(7)
    session_directory = raw_store_session_directory(tmp_path / "recordings_raw", "sess-1")
    sensors_a = sensor_ids_for_node("node-a", 4)
    sensors_b = sensor_ids_for_node("node-b", 2)
    writer = RawRecordingStoreWriter(
        session_id="sess-1",
        session_directory=session_directory,
        node_channel_map={"node-a": sensors_a, "node-b": sensors_b},
        config=RawStoreWriterConfig(sample_format=sample_format, **config_overrides),
    )
    writer.start()
    written = {"node-a": [], "node-b": []}
    for slot in range(12):
        # Node B's clock runs 3 µs behind its nominal grid (jitter, snapped).
        for node_id, sensors, slots, jitter_ns in (
            ("node-a", sensors_a, NODE_A_FRAME_SLOTS, 0),
            ("node-b", sensors_b, NODE_B_FRAME_SLOTS, -3_000),
        ):
            if slot not in slots:
                continue
            frame = pcm16_exact_frame(rng, len(sensors))
            if sample_format is RawSampleFormat.FLOAT32:
                frame = rng.standard_normal(frame.shape).astype(np.float32)
            start_ns = T0_NS + slot * FRAME_DURATION_NS + jitter_ns
            append_node_frame(writer, sensors, start_ns, frame, sequence=slot, start_sample_index=slot * FRAME_SAMPLES)
            written[node_id].append((slot, start_ns, frame))
    status = writer.close(timeout_seconds=30)
    return session_directory, written, status


@pytest.mark.parametrize("sample_format", [RawSampleFormat.PCM16, RawSampleFormat.FLOAT32])
def test_frames_and_timing_round_trip_bit_exact(tmp_path, sample_format):
    session_directory, written, status = _write_two_node_store(tmp_path, sample_format)
    assert status.state is RawStoreWriterState.CLOSED and status.error is None
    reader = RawRecordingStoreReader(session_directory)
    assert reader.node_ids() == ["node-a", "node-b"]
    for node_id, expected_frames in written.items():
        node = reader.open_node(node_id)
        read_back = list(node.iter_frames())
        assert len(read_back) == len(expected_frames)
        for (slot, start_ns, frame), (record, samples) in zip(expected_frames, read_back, strict=True):
            assert record.start_time_ns == start_ns
            assert record.sequence == slot
            assert record.source_start_sample_index == slot * FRAME_SAMPLES
            assert record.time_quality == "gps_locked"
            assert record.missing_channel_indices == ()
            assert samples.dtype == np.float32
            assert np.array_equal(samples, frame)
    node_status = {node.node_id: node for node in status.nodes}
    assert node_status["node-a"].frames_written == len(NODE_A_FRAME_SLOTS)
    assert node_status["node-a"].inexact_sample_count == 0
    assert node_status["node-a"].sensor_frames_dropped == {}


def test_timeline_blocks_place_frames_by_packet_time_with_explicit_gaps(tmp_path):
    session_directory, written, _ = _write_two_node_store(tmp_path)
    node = RawRecordingStoreReader(session_directory).open_node("node-a")
    total_samples = 12 * FRAME_SAMPLES
    expected = np.zeros((4, total_samples), dtype=np.float32)
    expected_coverage = np.zeros(total_samples, dtype=bool)
    for slot, _start_ns, frame in written["node-a"]:
        expected[:, slot * FRAME_SAMPLES : (slot + 1) * FRAME_SAMPLES] = frame
        expected_coverage[slot * FRAME_SAMPLES : (slot + 1) * FRAME_SAMPLES] = True

    block_reader = TimelineBlockReader(node, timeline_start_time_ns=T0_NS, block_sample_count=1000)
    blocks = list(block_reader.blocks())
    samples = np.concatenate([block.samples for block in blocks], axis=1)
    coverage = np.concatenate([block.coverage for block in blocks])
    assert samples.shape[1] >= total_samples
    assert np.array_equal(samples[:, :total_samples], expected)
    assert np.array_equal(coverage[:total_samples], expected_coverage)
    assert not coverage[total_samples:].any()

    reported_gaps = [gap for block in blocks for gap in block.gaps]
    assert reported_gaps[0].start_sample_index == 3 * FRAME_SAMPLES
    assert reported_gaps[0].start_time_ns == T0_NS + 3 * FRAME_DURATION_NS
    report = block_reader.report
    # Lost frames 3-4 and 9, plus the tail padding of the final block.
    assert report.gap_count == 3
    assert report.longest_gap_sample_count == 2 * FRAME_SAMPLES
    assert report.late_sample_count == 0 and report.overwritten_sample_count == 0


def test_jittered_timestamps_snap_contiguously(tmp_path):
    session_directory, written, _ = _write_two_node_store(tmp_path)
    node = RawRecordingStoreReader(session_directory).open_node("node-b")
    end_ns = T0_NS + 12 * FRAME_DURATION_NS
    blocks = list(TimelineBlockReader(node, timeline_start_time_ns=T0_NS, block_sample_count=4096, end_time_ns=end_ns).blocks())
    coverage = np.concatenate([block.coverage for block in blocks])
    samples = np.concatenate([block.samples for block in blocks], axis=1)
    assert coverage.size == 12 * FRAME_SAMPLES and coverage.all()
    assert np.array_equal(samples, np.concatenate([frame for _, _, frame in written["node-b"]], axis=1))


def test_audio_file_is_a_standard_wave_readable_by_libsndfile(tmp_path):
    session_directory, written, _ = _write_two_node_store(tmp_path)
    audio, sample_rate_hz = soundfile.read(session_directory / "audio" / "node-a.wav", dtype="int16")
    assert sample_rate_hz == SAMPLE_RATE_HZ
    stored = np.concatenate([frame for _, _, frame in written["node-a"]], axis=1)
    assert np.array_equal(audio.T.astype(np.float32) / 32768.0, stored)


def test_large_file_is_promoted_to_rf64_and_stays_readable(tmp_path):
    session_directory, written, status = _write_two_node_store(tmp_path, rf64_promotion_threshold_bytes=4096)
    assert all(node.is_rf64 for node in status.nodes)
    audio_path = session_directory / "audio" / "node-a.wav"
    assert audio_path.read_bytes()[:4] == b"RF64"
    with open(audio_path, "rb") as audio_file:
        layout = read_pcm_file_layout(audio_file)
    assert layout.container == "RF64"
    assert layout.declared_data_bytes == len(NODE_A_FRAME_SLOTS) * FRAME_SAMPLES * 4 * 2
    audio, _ = soundfile.read(audio_path, dtype="int16")
    stored = np.concatenate([frame for _, _, frame in written["node-a"]], axis=1)
    assert np.array_equal(audio.T.astype(np.float32) / 32768.0, stored)
    node = RawRecordingStoreReader(session_directory).open_node("node-a")
    assert all(np.array_equal(samples, frame) for (_, samples), (_, _, frame) in zip(node.iter_frames(), written["node-a"], strict=True))


def test_store_lives_in_the_directory_recording_retention_deletes(tmp_path):
    session_directory, _, _ = _write_two_node_store(tmp_path)
    assert session_directory == tmp_path / "recordings_raw" / "sess-1"
    written_files = {path.relative_to(session_directory).as_posix() for path in session_directory.rglob("*") if path.is_file()}
    assert written_files == {
        "manifest.json",
        "audio/node-a.wav",
        "audio/node-b.wav",
        "frame_timing/node-a.jsonl",
        "frame_timing/node-b.jsonl",
    }
    assert delete_capture_session_raw_store({"raw_store_path": str(session_directory)}) is True
    assert not session_directory.exists()


def test_rf64_header_carries_sizes_beyond_4_gib():
    import io

    from minimappr.recording_store.rf64_format import PCM_DATA_OFFSET_BYTES, UINT32_SIZE_SENTINEL, build_pcm_header

    data_bytes = 5 * 2**30 + 8  # > 4 GiB, a whole number of 4-channel PCM16 frames
    header = build_pcm_header(
        channel_count=4, sample_rate_hz=SAMPLE_RATE_HZ, sample_format=RawSampleFormat.PCM16,
        data_bytes=data_bytes, use_rf64=True,
    )
    assert header[:4] == b"RF64" and int.from_bytes(header[4:8], "little") == UINT32_SIZE_SENTINEL
    assert int.from_bytes(header[20:28], "little") == PCM_DATA_OFFSET_BYTES - 8 + data_bytes  # ds64 riffSize
    assert int.from_bytes(header[36:44], "little") == data_bytes // 8  # ds64 sampleCount (frames)
    layout = read_pcm_file_layout(io.BytesIO(header))
    assert layout.container == "RF64"
    assert layout.declared_data_bytes == data_bytes
    assert layout.data_offset_bytes == PCM_DATA_OFFSET_BYTES
