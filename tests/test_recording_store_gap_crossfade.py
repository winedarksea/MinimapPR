"""Gap fades and listener-timeline placement (overlap, late frames, block margins)."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.recording_store import (
    GapCrossfadeConfig,
    RawRecordingStoreReader,
    RawRecordingStoreWriter,
    TimelineBlockReader,
    apply_gap_crossfades,
    find_coverage_gaps,
    gap_edge_fade_gains,
)
from minimappr.recording_store.gap_crossfade import raised_cosine_ramp
from tests.recording_store_test_support import (
    FRAME_DURATION_NS,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    append_node_frame,
    pcm16_exact_frame,
    sensor_ids_for_node,
)

T0_NS = 5_000_000_000
SENSORS = sensor_ids_for_node("n1", 2)


def _store_with_frames(tmp_path, frame_start_times_ns, seed=0):
    rng = np.random.default_rng(seed)
    writer = RawRecordingStoreWriter(session_id="s", session_directory=tmp_path / "s", node_channel_map={"n1": SENSORS})
    writer.start()
    frames = []
    for start_ns in frame_start_times_ns:
        frame = pcm16_exact_frame(rng, 2)
        append_node_frame(writer, SENSORS, start_ns, frame)
        frames.append(frame)
    writer.close(timeout_seconds=10)
    return RawRecordingStoreReader(tmp_path / "s").open_node("n1"), frames


def test_raised_cosine_ramp_is_complementary_and_open():
    ramp = raised_cosine_ramp(64)
    assert np.all(np.diff(ramp) > 0)
    assert 0.0 < ramp[0] and ramp[-1] < 1.0
    np.testing.assert_allclose(ramp + ramp[::-1], 1.0, atol=1e-6)


def test_gains_silence_gaps_and_ramp_only_at_real_edges():
    coverage = np.ones(100, dtype=bool)
    coverage[40:50] = False
    gains = gap_edge_fade_gains(coverage, 8)
    assert not gains[40:50].any()
    ramp = raised_cosine_ramp(8)
    np.testing.assert_allclose(gains[32:40], ramp[::-1])
    np.testing.assert_allclose(gains[50:58], ramp)
    assert np.all(gains[:32] == 1.0) and np.all(gains[58:] == 1.0)  # array ends are not gap edges
    assert find_coverage_gaps(coverage) == [(40, 10)]


def test_short_covered_run_gets_both_ramps():
    coverage = np.zeros(30, dtype=bool)
    coverage[10:16] = True  # shorter than two 8-sample fades
    gains = gap_edge_fade_gains(coverage, 8)
    ramp = raised_cosine_ramp(8)
    expected = ramp[:6] * ramp[::-1][2:]
    np.testing.assert_allclose(gains[10:16], expected, rtol=1e-6)


def test_streamed_crossfaded_blocks_equal_whole_recording_crossfade(tmp_path):
    slots = [0, 1, 2, 4, 5, 8, 9, 10]
    node, frames = _store_with_frames(tmp_path, [T0_NS + slot * FRAME_DURATION_NS for slot in slots])
    total = 11 * FRAME_SAMPLES
    flat = np.zeros((2, total), dtype=np.float32)
    coverage = np.zeros(total, dtype=bool)
    for slot, frame in zip(slots, frames, strict=True):
        flat[:, slot * FRAME_SAMPLES : (slot + 1) * FRAME_SAMPLES] = frame
        coverage[slot * FRAME_SAMPLES : (slot + 1) * FRAME_SAMPLES] = True
    config = GapCrossfadeConfig(fade_duration_ms=5.0)
    fade_samples = config.fade_samples(SAMPLE_RATE_HZ)
    assert fade_samples == 240
    # Whole-recording reference with the out-of-range ends treated as gaps (no audio exists there).
    padded = np.pad(flat, ((0, 0), (1, 1)))
    padded_coverage = np.pad(coverage, (1, 1))
    expected = apply_gap_crossfades(padded, padded_coverage, fade_samples)[:, 1:-1]

    block_reader = TimelineBlockReader(
        node, timeline_start_time_ns=T0_NS, block_sample_count=777,
        end_time_ns=T0_NS + 11 * FRAME_DURATION_NS, crossfade_config=config,
    )
    streamed = np.concatenate([block.samples for block in block_reader.blocks()], axis=1)
    np.testing.assert_allclose(streamed, expected, atol=1e-7)
    assert block_reader.report.gap_count == 2
    assert block_reader.report.gap_sample_count == 3 * FRAME_SAMPLES


def test_overlapping_frame_overwrites_earlier_audio_and_is_counted(tmp_path):
    # Frame 2 re-anchors 600 samples early (beyond the snap tolerance): it overlaps frame 1.
    overlap_samples = 600
    starts = [T0_NS, T0_NS + FRAME_DURATION_NS, T0_NS + 2 * FRAME_DURATION_NS - overlap_samples * 1_000_000_000 // SAMPLE_RATE_HZ]
    node, frames = _store_with_frames(tmp_path, starts)
    reader = TimelineBlockReader(node, timeline_start_time_ns=T0_NS, block_sample_count=10_000)
    block = next(iter(reader.blocks()))
    second_start = 2 * FRAME_SAMPLES - overlap_samples
    assert np.array_equal(block.samples[:, second_start : second_start + FRAME_SAMPLES], frames[2])
    assert np.array_equal(block.samples[:, FRAME_SAMPLES:second_start], frames[1][:, : FRAME_SAMPLES - overlap_samples])
    assert reader.report.overwritten_sample_count == overlap_samples


def test_redelivered_frame_overwrites_as_the_later_write(tmp_path):
    starts = [T0_NS + slot * FRAME_DURATION_NS for slot in (0, 1, 2, 3)] + [T0_NS]  # a re-delivery of frame 0
    node, frames = _store_with_frames(tmp_path, starts)
    reader = TimelineBlockReader(node, timeline_start_time_ns=T0_NS, block_sample_count=FRAME_SAMPLES)
    first_block = next(iter(reader.blocks()))
    assert np.array_equal(first_block.samples, frames[4])
    assert reader.report.overwritten_sample_count == FRAME_SAMPLES
    assert reader.report.late_sample_count == 0


def test_frame_beyond_the_reorder_cap_is_counted_late(tmp_path):
    from minimappr.recording_store.raw_store_config import ListenerTimelinePlacementConfig

    starts = [T0_NS + slot * FRAME_DURATION_NS for slot in (0, 1, 2, 3)] + [T0_NS]
    node, _ = _store_with_frames(tmp_path, starts)
    placement = ListenerTimelinePlacementConfig(reorder_max_pending_frames=1)
    reader = TimelineBlockReader(
        node, timeline_start_time_ns=T0_NS, block_sample_count=FRAME_SAMPLES, placement_config=placement
    )
    list(reader.blocks())
    assert reader.report.late_sample_count == FRAME_SAMPLES


def test_one_far_future_timestamp_does_not_discard_the_frames_behind_it(tmp_path):
    frame_count = 50
    starts = [T0_NS + slot * FRAME_DURATION_NS for slot in range(frame_count)]
    starts[10] = T0_NS + 40 * FRAME_DURATION_NS  # clock glitch / corrupt stamp, written early in the file
    node, _ = _store_with_frames(tmp_path, starts)
    reader = TimelineBlockReader(
        node, timeline_start_time_ns=T0_NS, block_sample_count=FRAME_SAMPLES * 4,
        end_time_ns=T0_NS + frame_count * FRAME_DURATION_NS,
    )
    coverage = np.concatenate([block.coverage for block in reader.blocks()])
    assert reader.report.late_sample_count == 0
    # Only slot 10 itself is missing (its audio landed on slot 40, overwritten by the later write).
    assert int(np.count_nonzero(~coverage)) == FRAME_SAMPLES


def test_negative_fade_rejected():
    with pytest.raises(ValueError):
        GapCrossfadeConfig(fade_duration_ms=-1.0)
