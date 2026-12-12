from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from minimappr.core.audio_buffer import AudioCoverageStats, MultiSensorBuffer, SensorStreamBuffer
from minimappr.core.localization_overhaul_config import DEFAULT_LOCALIZATION_LATE_FRAME_REANCHOR_STALE_SECONDS


def _stale_frames_to_reanchor(frame_samples: int, sample_rate_hz: int) -> int:
    """Frames of a backward clock step that reach the default stale duration."""
    return math.ceil(DEFAULT_LOCALIZATION_LATE_FRAME_REANCHOR_STALE_SECONDS * sample_rate_hz / frame_samples)


@pytest.mark.asyncio
async def test_multi_sensor_buffer_skips_sample_rate_mismatch() -> None:
    buffer = MultiSensorBuffer(max_duration_seconds=1.0)
    start_time_ns = 1_739_900_000_000_000_000

    await buffer.append(
        sensor_id="s16k",
        sample_rate_hz=16_000,
        start_time_ns=start_time_ns,
        samples=np.ones(160, dtype=np.float32),
    )
    await buffer.append(
        sensor_id="s8k",
        sample_rate_hz=8_000,
        start_time_ns=start_time_ns,
        samples=np.ones(80, dtype=np.float32),
    )

    window = await buffer.get_synchronized_window(
        sensor_ids=["s16k", "s8k"],
        center_time_ns=start_time_ns + 5_000_000,
        window_seconds=0.004,
        sample_rate_hz=16_000,
    )

    assert "s16k" in window
    assert "s8k" not in window
    assert window["s16k"].ndim == 1
    assert np.all(np.isfinite(window["s16k"]))


@pytest.mark.asyncio
async def test_multi_sensor_buffer_can_fetch_trailing_window() -> None:
    buffer = MultiSensorBuffer(max_duration_seconds=2.0)
    start_time_ns = 1_739_900_000_000_000_000
    samples = np.arange(16_000, dtype=np.float32)

    await buffer.append(
        sensor_id="s16k",
        sample_rate_hz=16_000,
        start_time_ns=start_time_ns,
        samples=samples,
    )

    trailing = await buffer.get_synchronized_window_ending_at(
        sensor_ids=["s16k"],
        end_time_ns=start_time_ns + 1_000_000_000,
        window_seconds=0.25,
        sample_rate_hz=16_000,
    )

    assert trailing["s16k"].shape == (4_000,)
    assert np.array_equal(trailing["s16k"], samples[-4_000:])


@pytest.mark.asyncio
async def test_multi_sensor_buffer_session_capture_does_not_block_live_pruning() -> None:
    buffer = MultiSensorBuffer(max_duration_seconds=1.0)
    capture = await buffer.start_capture(
        "session-1",
        ["s16k"],
        max_duration_seconds=10.0,
    )
    start_time_ns = 1_739_900_000_000_000_000
    frame = np.ones(400, dtype=np.float32)
    frame_duration_ns = int(round((frame.size / 16_000) * 1_000_000_000))

    for index in range(100):
        await buffer.append(
            sensor_id="s16k",
            sample_rate_hz=16_000,
            start_time_ns=start_time_ns + index * frame_duration_ns,
            samples=frame,
        )

    live_stream = buffer._buffers["s16k"]
    assert live_stream.samples.size == 16_000

    captured, sample_rate_hz, sync_diag = capture.extract_range(
        ["s16k"],
        start_time_ns,
        start_time_ns + 100 * frame_duration_ns,
    )

    assert sample_rate_hz == 16_000
    assert captured.shape == (1, 40_000)
    assert sync_diag["source"] == "python_capture_session"
    assert sync_diag["channel_coverage_ratios"] == [1.0]


def test_sensor_stream_buffer_replaces_padded_gap_when_late_frame_arrives() -> None:
    sample_rate_hz = 16_000
    samples_per_chunk = 4
    chunk_duration_ns = int(round((samples_per_chunk / sample_rate_hz) * 1_000_000_000))
    start_time_ns = 1_000_000_000_000_000_000

    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=5.0)
    buf.append(start_time_ns=start_time_ns, samples=np.ones(samples_per_chunk, dtype=np.float32))
    buf.append(
        start_time_ns=start_time_ns + (2 * chunk_duration_ns),
        samples=np.full(samples_per_chunk, 3.0, dtype=np.float32),
    )

    assert np.array_equal(
        buf.samples,
        np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0], dtype=np.float32),
    )

    buf.append(
        start_time_ns=start_time_ns + chunk_duration_ns,
        samples=np.full(samples_per_chunk, 2.0, dtype=np.float32),
    )

    assert np.array_equal(
        buf.samples,
        np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0], dtype=np.float32),
    )
    stats = buf.get_window_coverage_stats(
        center_time_ns=start_time_ns + int(round((6 / sample_rate_hz) * 1_000_000_000)),
        window_seconds=(12 / sample_rate_hz),
    )
    assert stats is not None
    assert stats.coverage_ratio == 1.0
    assert stats.missing_samples == 0


def test_sensor_stream_buffer_marks_explicit_sample_index_gaps_as_missing() -> None:
    sample_rate_hz = 16_000
    start_time_ns = 1_000_000_000_000_000_000
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=5.0)
    buf.append(
        start_time_ns=start_time_ns,
        samples=np.ones(4, dtype=np.float32),
        start_sample_index=0,
        end_sample_index=4,
    )
    buf.append(
        start_time_ns=start_time_ns + int(round((8 / sample_rate_hz) * 1_000_000_000)),
        samples=np.full(4, 2.0, dtype=np.float32),
        start_sample_index=8,
        end_sample_index=12,
    )

    assert np.array_equal(buf.samples, np.array([1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 2, 2], dtype=np.float32))
    stats = buf.get_window_coverage_stats(
        center_time_ns=start_time_ns + int(round((6 / sample_rate_hz) * 1_000_000_000)),
        window_seconds=(12 / sample_rate_hz),
    )
    assert stats is not None
    assert stats.covered_samples == 8
    assert stats.missing_samples == 4
    assert stats.max_gap_samples == 4
    assert stats.warning is True
    assert stats.degraded is True


def test_audio_coverage_stats_to_json_matches_manifest_shape() -> None:
    stats = AudioCoverageStats(
        sample_count=1280,
        covered_samples=1184,
        missing_samples=96,
        coverage_ratio=0.925,
        missing_ratio=0.075,
        max_gap_samples=64,
        max_gap_seconds=0.004,
        warning=True,
        degraded=True,
    )

    assert stats.to_json() == {
        "sample_count": 1280,
        "covered_samples": 1184,
        "missing_samples": 96,
        "coverage_ratio": 0.925,
        "missing_ratio": 0.075,
        "max_gap_samples": 64,
        "max_gap_seconds": 0.004,
        "warning": True,
        "degraded": True,
    }


def test_sensor_stream_buffer_prune_uses_exact_sample_time_at_48khz() -> None:
    sample_rate_hz = 48_000
    max_samples = 3
    start_time_ns = 1_000_000_000_000_000_000
    buf = SensorStreamBuffer(
        sample_rate_hz=sample_rate_hz,
        max_duration_seconds=max_samples / sample_rate_hz,
    )

    def sample_time(sample_index: int) -> int:
        return start_time_ns + int(round((sample_index / sample_rate_hz) * 1_000_000_000))

    for sample_index in range(5):
        buf.append(
            start_time_ns=sample_time(sample_index),
            samples=np.array([float(sample_index)], dtype=np.float32),
        )

    assert np.array_equal(buf.samples, np.array([2.0, 3.0, 4.0], dtype=np.float32))
    assert buf.start_time_ns == sample_time(2)


def test_sensor_stream_buffer_preserves_large_absolute_nanoseconds_as_integers() -> None:
    sample_rate_hz = 16_000
    frame_samples = 1024
    start_time_ns = 1_777_212_345_678_901_123
    expected_duration_ns = (frame_samples * 1_000_000_000 + sample_rate_hz // 2) // sample_rate_hz
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=5.0)

    buf.append(
        start_time_ns=start_time_ns,
        samples=np.ones(frame_samples, dtype=np.float32),
        start_sample_index=9_000_000_000_000,
        end_sample_index=9_000_000_000_000 + frame_samples,
    )

    assert buf.start_time_ns == start_time_ns
    assert buf.end_time_ns() == start_time_ns + expected_duration_ns


def test_get_window_ending_at_returns_partial_audio_when_buffer_shorter_than_window() -> None:
    """Regression: previously returned None when start_offset_samples < 0.

    With only 3 s in buffer and a 30 s classification window, BirdNET must still
    receive whatever audio is available rather than falling back to the 80 ms
    localization clip.
    """
    sample_rate_hz = 16_000
    # Buffer contains exactly 3 s of audio.
    three_seconds = np.ones(3 * sample_rate_hz, dtype=np.float32)
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=40.0)
    start_time_ns = 1_000_000_000_000_000_000
    buf.append(start_time_ns=start_time_ns, samples=three_seconds)

    end_time_ns = start_time_ns + 3 * 1_000_000_000
    # Request 30 s — buffer only has 3 s.
    result = buf.get_window_ending_at(end_time_ns=end_time_ns, window_seconds=30.0)

    assert result is not None, "Should return partial audio instead of None"
    assert result.shape[0] == 3 * sample_rate_hz
    assert np.all(result == 1.0)


def test_get_window_ending_at_returns_none_when_end_is_beyond_buffer() -> None:
    """End offset beyond the buffer still returns None — that would require future samples."""
    sample_rate_hz = 16_000
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=5.0)
    start_time_ns = 1_000_000_000_000_000_000
    buf.append(start_time_ns=start_time_ns, samples=np.ones(sample_rate_hz, dtype=np.float32))

    # Ask for a window ending 2 s into the future relative to the 1 s buffer.
    end_time_ns = start_time_ns + 2 * 1_000_000_000
    result = buf.get_window_ending_at(end_time_ns=end_time_ns, window_seconds=0.5)

    assert result is None


@pytest.mark.parametrize("seconds_before_buffer_start", [0.0, 0.5])
def test_get_window_ending_at_returns_none_when_end_is_at_or_before_buffer_start(seconds_before_buffer_start: float) -> None:
    """A negative end offset once sliced ``samples[0:-k]``: unrelated audio from the buffer's head."""
    sample_rate_hz = 16_000
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=5.0)
    start_time_ns = 1_000_000_000_000_000_000
    buf.append(start_time_ns=start_time_ns, samples=np.arange(sample_rate_hz, dtype=np.float32))
    end_time_ns = start_time_ns - int(seconds_before_buffer_start * 1_000_000_000)

    assert buf.get_window_ending_at(end_time_ns=end_time_ns, window_seconds=0.25) is None
    assert buf.get_window_ending_at_with_coverage(end_time_ns=end_time_ns, window_seconds=0.25) is None
    assert buf.get_window_ending_at_coverage_stats(end_time_ns=end_time_ns, window_seconds=0.25) is None


@pytest.mark.asyncio
async def test_window_with_coverage_marks_zero_filled_gaps() -> None:
    sample_rate_hz = 16_000
    buffer = MultiSensorBuffer(max_duration_seconds=5.0)
    start_time_ns = 1_000_000_000_000_000_000
    packet = np.ones(800, dtype=np.float32)
    # Packets 0 and 2 arrive; packet 1 (50 ms) is lost and zero-filled.
    for packet_index in (0, 2):
        await buffer.append(
            sensor_id="s",
            sample_rate_hz=sample_rate_hz,
            start_time_ns=start_time_ns + packet_index * 50_000_000,
            samples=packet,
        )

    windows = await buffer.get_synchronized_window_ending_at_with_coverage(
        sensor_ids=["s"], end_time_ns=start_time_ns + 150_000_000, window_seconds=0.15, sample_rate_hz=sample_rate_hz
    )
    samples, coverage = windows["s"]
    assert samples.shape == coverage.shape == (2400,)
    assert not coverage[800:1600].any() and np.all(samples[800:1600] == 0.0)
    assert coverage[:800].all() and coverage[1600:].all()


def test_sensor_stream_buffer_resets_on_large_forward_jump() -> None:
    """Large forward jump (e.g. NTP sync correcting a stale build-timestamp epoch) must
    not allocate a huge zeros array.  The buffer should reset cleanly at the new position
    so subsequent frames resume without a minutes-long silence gap."""
    sample_rate_hz = 16_000
    samples_per_chunk = 1024
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=30.0)

    t0 = 1_000_000_000_000_000_000
    buf.append(start_time_ns=t0, samples=np.ones(samples_per_chunk, dtype=np.float32))

    # Simulate NTP sync: timestamp jumps forward by 1 hour.
    one_hour_ns = 3_600 * 1_000_000_000
    t_post_ntp = t0 + one_hour_ns
    new_audio = np.full(samples_per_chunk, 2.0, dtype=np.float32)
    buf.append(start_time_ns=t_post_ntp, samples=new_audio)

    # Buffer should have reset to the new position — no huge zeros, no crash.
    assert buf.samples.size <= samples_per_chunk
    assert np.all(buf.samples == 2.0)
    assert buf.start_time_ns == t_post_ntp


def test_sensor_stream_buffer_resets_on_large_backward_jump() -> None:
    """A sustained large backward jump (severe clock regression) resets cleanly
    once the run of stale frames shows it is a clock step, not a straggler."""
    sample_rate_hz = 16_000
    samples_per_chunk = 1024
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=30.0)

    t0 = 1_000_000_000_000_000_000
    buf.append(start_time_ns=t0, samples=np.ones(samples_per_chunk, dtype=np.float32))

    # Clock jumps backward by 10 minutes and stays there.
    t_before = t0 - 10 * 60 * 1_000_000_000
    frame_ns = samples_per_chunk * 1_000_000_000 // sample_rate_hz
    new_audio = np.full(samples_per_chunk, 3.0, dtype=np.float32)
    last_frame_start_ns = t_before
    for frame in range(_stale_frames_to_reanchor(samples_per_chunk, sample_rate_hz)):
        last_frame_start_ns = t_before + frame * frame_ns
        buf.append(start_time_ns=last_frame_start_ns, samples=new_audio)

    assert buf.samples.size <= samples_per_chunk
    assert np.all(buf.samples == 3.0)
    assert buf.start_time_ns == last_frame_start_ns


def test_sensor_stream_buffer_snaps_subframe_jitter_to_contiguous_audio() -> None:
    """Regression: the firmware derives each frame's start_time_ns from a monotonic
    timer captured at DMA-IRQ time, so consecutive frames carry sub-millisecond
    timing jitter even when the audio is sample-contiguous.  Without snap-to-end
    every jittered frame whose timestamp rounds to >=1 sample past the previous
    frame's end leaves a 1+ sample zero hole in the buffer that surfaces as a
    click in the snippet/debug WAV.  Over a multi-second clip these accumulate
    into the scattered <1s gaps users hear in the UI.
    """
    sample_rate_hz = 16_000
    frame_samples = 1024
    frame_duration_ns = int(round(frame_samples * 1_000_000_000 / sample_rate_hz))

    rng = np.random.default_rng(7)
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=20.0)
    origin = 1_000_000_000_000_000_000
    # Use an all-nonzero pattern so any zero in the resulting buffer is a true
    # gap rather than a recorded silence.
    content = np.linspace(0.1, 1.0, frame_samples, dtype=np.float32)
    n_frames = 200

    for i in range(n_frames):
        # +/- 2 ms jitter is realistic for a single-core firmware that interleaves
        # DMA-IRQ servicing, HTTP publishing, NTP poll, and Wi-Fi housekeeping.
        jitter_ns = int(rng.integers(-2_000_000, 2_000_001))
        start = origin + i * frame_duration_ns + jitter_ns
        buf.append(start_time_ns=start, samples=content.copy())

    assert buf.samples.size == n_frames * frame_samples
    assert int(np.sum(buf.samples == 0.0)) == 0


def test_sensor_stream_buffer_preserves_real_gap_from_dropped_frames() -> None:
    """Snap-to-contiguous must NOT mask genuine missing frames — when the firmware's
    DMA overruns or a publish fails, the resulting multi-frame gap must still be
    zero-padded so downstream timing stays anchored to wall-clock event times.
    """
    sample_rate_hz = 16_000
    frame_samples = 1024
    frame_duration_ns = int(round(frame_samples * 1_000_000_000 / sample_rate_hz))

    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=10.0)
    origin = 1_000_000_000_000_000_000
    content = np.full(frame_samples, 0.5, dtype=np.float32)

    buf.append(start_time_ns=origin, samples=content.copy())
    # Five frames missing between these two (DMA overrun while publish was slow).
    buf.append(start_time_ns=origin + 6 * frame_duration_ns, samples=content.copy())

    # Buffer covers the full 7-frame span; the middle 5 frames must be zeros.
    assert buf.samples.size == 7 * frame_samples
    assert np.all(buf.samples[:frame_samples] == 0.5)
    assert np.all(buf.samples[6 * frame_samples :] == 0.5)
    assert int(np.sum(buf.samples == 0.0)) == 5 * frame_samples


def test_sensor_stream_buffer_uses_explicit_sample_coverage_without_jitter_snapping() -> None:
    sample_rate_hz = 16_000
    start_time_ns = 1_000_000_000_000_000_000
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=5.0)

    buf.append(
        start_time_ns=start_time_ns,
        samples=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        start_sample_index=100,
        end_sample_index=104,
    )
    # Timestamp is slightly late, but explicit sample coverage should still place this
    # chunk immediately after the previous one with no snapped gap or overlap.
    buf.append(
        start_time_ns=start_time_ns + 300_000,
        samples=np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32),
        start_sample_index=104,
        end_sample_index=108,
    )

    assert np.array_equal(
        buf.samples,
        np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float32),
    )
    assert buf.start_time_ns == start_time_ns


def test_sensor_stream_buffer_preserves_explicit_sample_origin_after_large_reset() -> None:
    sample_rate_hz = 16_000
    start_time_ns = 1_000_000_000_000_000_000
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=1.0)

    buf.append(
        start_time_ns=start_time_ns,
        samples=np.ones(16_000, dtype=np.float32),
        start_sample_index=0,
        end_sample_index=16_000,
    )
    # Force the reset path with explicit sample coverage far in the future.
    buf.append(
        start_time_ns=start_time_ns + 10_000_000_000,
        samples=np.full(4, 2.0, dtype=np.float32),
        start_sample_index=320_000,
        end_sample_index=320_004,
    )

    assert np.array_equal(buf.samples, np.full(4, 2.0, dtype=np.float32))
    assert buf.start_time_ns == start_time_ns + 10_000_000_000


def test_sensor_stream_buffer_reanchors_explicit_contiguous_samples_after_ntp_jump() -> None:
    sample_rate_hz = 16_000
    frame_samples = 1024
    stale_start_time_ns = 1_000_000_000_000_000_000
    corrected_start_time_ns = stale_start_time_ns + 600_000_000_000
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=30.0)

    buf.append(
        start_time_ns=stale_start_time_ns,
        samples=np.ones(frame_samples, dtype=np.float32),
        start_sample_index=0,
        end_sample_index=frame_samples,
    )
    buf.append(
        start_time_ns=corrected_start_time_ns,
        samples=np.full(frame_samples, 2.0, dtype=np.float32),
        start_sample_index=frame_samples,
        end_sample_index=frame_samples * 2,
    )

    assert np.array_equal(buf.samples, np.full(frame_samples, 2.0, dtype=np.float32))
    assert buf.start_time_ns == corrected_start_time_ns
    assert buf.end_time_ns() == corrected_start_time_ns + int(round(frame_samples * 1_000_000_000 / sample_rate_hz))


@pytest.mark.asyncio
async def test_classification_windows_use_per_sensor_fallback_when_some_sensors_have_partial_audio() -> None:
    """With a short buffer, sensors that have any audio should use their trailing window;
    sensors with no buffer at all fall back to the supplied fallback window."""
    sample_rate_hz = 16_000
    start_time_ns = 1_000_000_000_000_000_000
    buf = MultiSensorBuffer(max_duration_seconds=40.0)

    # Sensor A has 3 s of audio.
    await buf.append(
        sensor_id="a",
        sample_rate_hz=sample_rate_hz,
        start_time_ns=start_time_ns,
        samples=np.ones(3 * sample_rate_hz, dtype=np.float32),
    )
    # Sensor B has no audio at all.

    end_time_ns = start_time_ns + 3 * 1_000_000_000
    trailing = await buf.get_synchronized_window_ending_at(
        sensor_ids=["a", "b"],
        end_time_ns=end_time_ns,
        window_seconds=30.0,
        sample_rate_hz=sample_rate_hz,
    )

    # Sensor A should have returned its partial 3 s window.
    assert "a" in trailing
    assert trailing["a"].shape[0] == 3 * sample_rate_hz
    # Sensor B has nothing — no key.
    assert "b" not in trailing


def test_sensor_stream_buffer_increments_reanchor_count_on_ntp_correction() -> None:
    """The two reset branches in `append` must increment the diagnostic counter
    so a long-running buffer's anchor drift is visible via snapshot_state.

    Regression for the silent-pipeline-freeze incident: timeline drift was
    suspected but invisible — no counter, no log. With this counter operators
    can correlate a no_window drop spike to actual anchor resets.
    """
    sample_rate_hz = 16_000
    samples_per_chunk = 1024
    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=30.0)

    t0 = 1_000_000_000_000_000_000
    buf.append(start_time_ns=t0, samples=np.ones(samples_per_chunk, dtype=np.float32))
    assert buf.reanchor_count == 0

    # Large forward jump (1 hour) trips the out-of-bounds reset path.
    one_hour_ns = 3_600 * 1_000_000_000
    buf.append(
        start_time_ns=t0 + one_hour_ns,
        samples=np.full(samples_per_chunk, 2.0, dtype=np.float32),
    )
    assert buf.reanchor_count == 1

    # A sustained jump backwards from the post-reset anchor (a backward clock
    # step: every frame stale) is a second reset; a lone straggler is not.
    frame_ns = samples_per_chunk * 1_000_000_000 // sample_rate_hz
    for frame in range(_stale_frames_to_reanchor(samples_per_chunk, sample_rate_hz)):
        buf.append(
            start_time_ns=t0 + frame * frame_ns,
            samples=np.full(samples_per_chunk, 3.0, dtype=np.float32),
        )
    assert buf.reanchor_count == 2


def test_late_frame_older_than_buffer_is_dropped_not_reanchored() -> None:
    """Parity with Rust ``late_frame_older_than_buffer_is_dropped_not_reanchored``."""
    sample_rate_hz = 16_000
    frame_samples = 1_024
    t0 = 1_000_000_000_000_000_000
    frame_ns = frame_samples * 1_000_000_000 // sample_rate_hz
    late_start_index = -3 * sample_rate_hz

    buf = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=1.0)
    buf.append(start_time_ns=t0, samples=np.ones(frame_samples, dtype=np.float32), start_sample_index=0)
    # Index-placed straggler from 3 s earlier: dropped, buffer kept.
    buf.append(
        start_time_ns=t0 - 3_000_000_000,
        samples=np.full(frame_samples, 9.0, dtype=np.float32),
        start_sample_index=late_start_index,
    )
    assert buf.reanchor_count == 0
    assert buf.late_frames_dropped_count == 1
    assert buf._state.samples.size == frame_samples
    assert float(buf._state.samples.max()) == 1.0

    # Time-placed: stale audio short of the configured duration is dropped; the
    # frame that reaches it is a clock step and re-anchors. Same duration at two
    # frame sizes -> different frame counts (parity with the Rust test).
    for frame_samples_case, expected_frames_to_reanchor in ((1_024, 8), (320, 25)):
        assert _stale_time_placed_frames_until_reanchor(sample_rate_hz, frame_samples_case, t0) == (
            expected_frames_to_reanchor
        )
    short_threshold = SensorStreamBuffer(
        sample_rate_hz=sample_rate_hz, max_duration_seconds=1.0, late_frame_reanchor_stale_seconds=0.1
    )
    short_threshold.append(start_time_ns=t0, samples=np.ones(1_024, dtype=np.float32))
    stepped_back_t0 = t0 - 3_600 * 1_000_000_000
    short_threshold.append(start_time_ns=stepped_back_t0, samples=np.full(1_024, 2.0, dtype=np.float32))
    short_threshold.append(start_time_ns=stepped_back_t0 + frame_ns, samples=np.full(1_024, 2.0, dtype=np.float32))
    assert short_threshold.reanchor_count == 1


def _stale_time_placed_frames_until_reanchor(sample_rate_hz: int, frame_samples: int, t0: int) -> int:
    """Frames (1-based) of a backward-stepped time-placed run until the re-anchor."""
    frame_ns = frame_samples * 1_000_000_000 // sample_rate_hz
    buffer = SensorStreamBuffer(sample_rate_hz=sample_rate_hz, max_duration_seconds=1.0)
    buffer.append(start_time_ns=t0, samples=np.ones(frame_samples, dtype=np.float32))
    stepped_back_t0 = t0 - 3_600 * 1_000_000_000
    for frame in range(1_000):
        buffer.append(
            start_time_ns=stepped_back_t0 + frame * frame_ns,
            samples=np.full(frame_samples, 2.0, dtype=np.float32),
        )
        if buffer.reanchor_count == 1:
            assert buffer.late_frames_dropped_count == frame
            return frame + 1
    raise AssertionError("never re-anchored")


@pytest.mark.asyncio
async def test_multi_sensor_buffer_counts_rate_mismatch_wipes(caplog) -> None:
    """A change in sample_rate_hz silently rebuilds the per-sensor buffer.
    Diagnostic counter + WARNING make this visible."""
    import logging as _logging

    buf = MultiSensorBuffer(max_duration_seconds=1.0)
    start_time_ns = 1_739_900_000_000_000_000

    await buf.append(
        sensor_id="s",
        sample_rate_hz=16_000,
        start_time_ns=start_time_ns,
        samples=np.ones(160, dtype=np.float32),
    )
    state_before = await buf.snapshot_state()
    assert state_before[0]["rate_mismatch_wipes"] == 0

    with caplog.at_level(_logging.WARNING, logger="minimappr.core.audio_buffer"):
        await buf.append(
            sensor_id="s",
            sample_rate_hz=48_000,
            start_time_ns=start_time_ns + 100_000_000,
            samples=np.ones(480, dtype=np.float32),
        )

    state_after = await buf.snapshot_state()
    assert state_after[0]["rate_mismatch_wipes"] == 1
    assert state_after[0]["sample_rate_hz"] == 48_000
    assert any(
        "MultiSensorBuffer rate-mismatch wipe" in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_multi_sensor_buffer_snapshot_state_shape() -> None:
    buf = MultiSensorBuffer(max_duration_seconds=1.0)
    start_time_ns = 1_739_900_000_000_000_000

    await buf.append(
        sensor_id="s",
        sample_rate_hz=16_000,
        start_time_ns=start_time_ns,
        samples=np.ones(160, dtype=np.float32),
    )

    snapshot = await buf.snapshot_state()
    assert len(snapshot) == 1
    entry = snapshot[0]
    assert entry["sensor_id"] == "s"
    assert entry["present"] is True
    assert entry["sample_rate_hz"] == 16_000
    assert entry["sample_count"] == 160
    assert entry["start_time_ns"] == start_time_ns
    assert entry["end_time_ns"] is not None and entry["end_time_ns"] > start_time_ns
    assert entry["reanchor_count"] == 0
    assert entry["rate_mismatch_wipes"] == 0
    assert entry["pin_protected_from_ns"] is None

    # Filtering by sensor_ids should also handle absent sensors.
    snapshot_missing = await buf.snapshot_state(sensor_ids=["s", "ghost"])
    assert len(snapshot_missing) == 2
    by_id = {row["sensor_id"]: row for row in snapshot_missing}
    assert by_id["s"]["present"] is True
    assert by_id["ghost"]["present"] is False


def _assert_state_self_consistent(state, sample_rate_hz: int, frame_samples: int) -> None:
    """Any observable buffer state must pair its samples with the matching
    start index and start time — a stale start index against pruned samples
    (the pre-fix torn read) shifts the window by the pruned sample count."""
    assert state.coverage.size == state.samples.size
    if state.start_time_ns is None:
        assert state.samples.size == 0
        return
    expected_start_ns = state.timeline_origin_ns + SensorStreamBuffer._round_divide(
        (state.buffer_start_sample_index - state.timeline_origin_sample_index) * 1_000_000_000,
        sample_rate_hz,
    )
    assert state.start_time_ns == expected_start_ns
    # Frame i is filled with the constant value i+1, so the content at any
    # global sample index g must equal g // frame_samples + 1.
    first_value = float(state.buffer_start_sample_index // frame_samples + 1)
    last_index = state.buffer_start_sample_index + state.samples.size - 1
    last_value = float(last_index // frame_samples + 1)
    assert state.samples[0] == first_value
    assert state.samples[-1] == last_value


def test_sensor_stream_buffer_publishes_state_atomically_across_prune(monkeypatch) -> None:
    """A reader landing at any point inside append() — including mid-merge and
    mid-prune — must observe either the complete previous state or the complete
    new state, never new samples paired with a stale start index."""
    sample_rate_hz = 16_000
    frame_samples = 1024
    frame_duration_ns = int(round(frame_samples * 1_000_000_000 / sample_rate_hz))
    capacity_frames = 4
    buf = SensorStreamBuffer(
        sample_rate_hz=sample_rate_hz,
        max_duration_seconds=capacity_frames * frame_samples / sample_rate_hz,
    )
    origin = 1_000_000_000_000_000_000

    mid_append_states = []
    original_pruned = SensorStreamBuffer._pruned

    def observing_pruned(self, state, protected_from_ns=None):
        # Simulates a concurrent reader capturing the published state at the
        # deepest point inside append(), after the merge has been computed but
        # before the new state is published.
        mid_append_states.append(self._state)
        return original_pruned(self, state, protected_from_ns)

    monkeypatch.setattr(SensorStreamBuffer, "_pruned", observing_pruned)

    n_frames = 12
    for i in range(n_frames):
        pre_state = buf._state
        buf.append(
            start_time_ns=origin + i * frame_duration_ns,
            samples=np.full(frame_samples, float(i + 1), dtype=np.float32),
        )
        assert mid_append_states[-1] is pre_state
        _assert_state_self_consistent(buf._state, sample_rate_hz, frame_samples)

    for observed in mid_append_states:
        _assert_state_self_consistent(observed, sample_rate_hz, frame_samples)

    assert buf.samples.size == capacity_frames * frame_samples
    assert buf._buffer_start_sample_index == (n_frames - capacity_frames) * frame_samples


@pytest.mark.asyncio
async def test_multi_sensor_buffer_concurrent_reads_are_not_torn() -> None:
    """Interleave threaded appends (with constant pruning) and event-loop reads;
    every returned window's content must match the timing metadata returned by
    the same call — a torn read offsets the content by the pruned count."""
    sample_rate_hz = 16_000
    frame_samples = 1024
    frame_duration_ns = int(round(frame_samples * 1_000_000_000 / sample_rate_hz))
    buffer = MultiSensorBuffer(max_duration_seconds=2 * frame_samples / sample_rate_hz)
    origin = 1_000_000_000_000_000_000
    n_frames = 40
    done = False

    def time_to_index(time_ns: int) -> int:
        return SensorStreamBuffer._round_divide((time_ns - origin) * sample_rate_hz, 1_000_000_000)

    async def check_recent_window() -> bool:
        recent = await buffer.get_recent_window_for_sensors(
            sensor_ids=["s"],
            window_seconds=frame_samples / sample_rate_hz,
        )
        if recent is None:
            return False
        windows, rate, latest_end_ns = recent
        assert rate == sample_rate_hz
        window = windows["s"]
        end_idx = time_to_index(latest_end_ns)
        # Sample values equal their global sample index, so a consistent
        # window is exactly the consecutive run of indices ending at end_idx.
        expected = np.arange(end_idx - window.size, end_idx, dtype=np.float32)
        assert np.array_equal(window, expected)
        snapshot = await buffer.snapshot_state(["s"])
        row = snapshot[0]
        if row["present"] and row["sample_count"]:
            start_idx = time_to_index(row["start_time_ns"])
            assert time_to_index(row["end_time_ns"]) - start_idx == row["sample_count"]
        return True

    async def writer() -> None:
        nonlocal done
        try:
            for i in range(n_frames):
                frame = np.arange(i * frame_samples, (i + 1) * frame_samples, dtype=np.float32)
                await buffer.append(
                    sensor_id="s",
                    sample_rate_hz=sample_rate_hz,
                    start_time_ns=origin + i * frame_duration_ns,
                    samples=frame,
                )
        finally:
            done = True

    async def reader() -> None:
        while not done:
            await check_recent_window()
            await asyncio.sleep(0)

    await asyncio.gather(writer(), reader())
    assert await check_recent_window()
