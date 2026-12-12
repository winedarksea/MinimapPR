"""Python listening paths conceal lost packets on copies; the canonical buffer keeps zero fill."""

from __future__ import annotations

import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.api.node_recent_audio import render_recent_node_audio
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.speech_extraction import PinnedBufferClipAudioFetcher
from minimappr.recording_render.audio_extraction import _extract_from_capture_buffer

SAMPLE_RATE_HZ = 16_000
START_TIME_NS = 1_000_000_000_000_000_000
PACKET_SAMPLES = 800  # 50 ms
PACKET_NS = 50_000_000
GAPPED_SENSOR = "node-a:ch0"
WHOLE_SENSOR = "node-a:ch1"
GAP = slice(PACKET_SAMPLES, 2 * PACKET_SAMPLES)
DITHER_LSB = 2


async def _buffer_with_one_lost_packet() -> MultiSensorBuffer:
    """Three 50 ms packets of 0.5 on both sensors; the first sensor lost the middle one."""
    buffer = MultiSensorBuffer(max_duration_seconds=5.0)
    packet = np.full(PACKET_SAMPLES, 0.5, dtype=np.float32)
    for sensor_id, packet_indices in ((GAPPED_SENSOR, (0, 2)), (WHOLE_SENSOR, (0, 1, 2))):
        for packet_index in packet_indices:
            await buffer.append(
                sensor_id=sensor_id,
                sample_rate_hz=SAMPLE_RATE_HZ,
                start_time_ns=START_TIME_NS + packet_index * PACKET_NS,
                samples=packet,
            )
    return buffer


async def test_recent_window_with_coverage_matches_the_plain_read_and_marks_the_gap() -> None:
    buffer = await _buffer_with_one_lost_packet()
    windows, coverage, sample_rate_hz, end_ns = await buffer.get_recent_window_with_coverage_for_sensors(
        [GAPPED_SENSOR, WHOLE_SENSOR], 0.15
    )
    plain_windows, plain_rate, plain_end_ns = await buffer.get_recent_window_for_sensors(
        [GAPPED_SENSOR, WHOLE_SENSOR], 0.15
    )
    assert (sample_rate_hz, end_ns) == (plain_rate, plain_end_ns)
    for sensor_id in plain_windows:
        np.testing.assert_array_equal(windows[sensor_id], plain_windows[sensor_id])
        assert coverage[sensor_id].shape == windows[sensor_id].shape
    assert not coverage[GAPPED_SENSOR][GAP].any() and coverage[WHOLE_SENSOR].all()


async def test_extract_range_with_coverage_reports_per_channel_masks() -> None:
    buffer = await _buffer_with_one_lost_packet()
    end_ns = START_TIME_NS + 3 * PACKET_NS
    channels, rate, _diag, coverage = await buffer.extract_range_with_coverage(
        [GAPPED_SENSOR, WHOLE_SENSOR], START_TIME_NS, end_ns
    )
    plain_channels, _, _ = await buffer.extract_range([GAPPED_SENSOR, WHOLE_SENSOR], START_TIME_NS, end_ns)
    np.testing.assert_array_equal(channels, plain_channels)
    assert coverage.shape == channels.shape and rate == SAMPLE_RATE_HZ
    assert not coverage[0, GAP].any() and coverage[0, : PACKET_SAMPLES].all() and coverage[1].all()


def _wav_channels(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes)) as wav:
        frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        return frames.reshape(-1, wav.getnchannels()).T


def _recent_render(windows, coverage, level: str):
    return render_recent_node_audio(
        channel_windows=[windows[GAPPED_SENSOR], windows[WHOLE_SENSOR]],
        channel_coverage=[coverage[GAPPED_SENSOR], coverage[WHOLE_SENSOR]],
        sample_rate_hz=SAMPLE_RATE_HZ,
        channel=0,
        render="auto",
        level=level,
        audio_processing_config_path=None,
    )


async def test_recent_audio_listening_level_conceals_and_canonical_keeps_zero_fill() -> None:
    buffer = await _buffer_with_one_lost_packet()
    windows, coverage, _, _ = await buffer.get_recent_window_with_coverage_for_sensors(
        [GAPPED_SENSOR, WHOLE_SENSOR], 0.15
    )
    canonical = _recent_render(windows, coverage, "canonical")
    listening = _recent_render(windows, coverage, "listening")
    assert canonical.concealed_sample_count == 0
    assert listening.concealed_sample_count == PACKET_SAMPLES
    canonical_samples = _wav_channels(canonical.wav_bytes)[0]
    listening_samples = _wav_channels(listening.wav_bytes)[0]
    # PCM16 encoding dithers, so "silent" is within a couple of LSB.
    assert np.all(np.abs(canonical_samples[GAP]) <= DITHER_LSB)
    # Micro-fade: the first and last gap samples carry the neighbours instead of a hard cut.
    assert abs(int(listening_samples[GAP.start])) > 100 * DITHER_LSB
    assert abs(int(listening_samples[GAP.stop - 1])) > 100 * DITHER_LSB
    # The buffer itself still holds zero fill for localization and classifiers.
    raw_after, _, _ = await buffer.get_recent_window_for_sensors([GAPPED_SENSOR], 0.15)
    assert np.all(raw_after[GAPPED_SENSOR][GAP] == 0.0)


async def test_speech_clip_is_concealed_and_the_buffer_is_not() -> None:
    buffer = await _buffer_with_one_lost_packet()
    utterance = SimpleNamespace(
        utterance_id="u1",
        sensor_ids=(GAPPED_SENSOR, WHOLE_SENSOR),
        clip_start_ns=START_TIME_NS,
        clip_end_ns=START_TIME_NS + 3 * PACKET_NS,
    )
    clip = await PinnedBufferClipAudioFetcher(buffer).fetch(utterance)
    assert clip.concealed_sample_count == PACKET_SAMPLES
    assert clip.channels[0, GAP.start] == pytest.approx(0.5)
    assert clip.channels[0, GAP.stop - 1] == pytest.approx(0.5)
    np.testing.assert_array_equal(clip.channels[1], np.full(3 * PACKET_SAMPLES, 0.5, dtype=np.float32))
    raw, _, _ = await buffer.extract_range([GAPPED_SENSOR], START_TIME_NS, START_TIME_NS + 3 * PACKET_NS)
    assert np.all(raw[0, GAP] == 0.0)


async def test_python_ingest_render_fallback_fades_gap_edges_instead_of_hard_cutting() -> None:
    buffer = await _buffer_with_one_lost_packet()
    record = SimpleNamespace(
        capture_audio_buffer=None,
        use_python_ingest=True,
        channel_sensor_ids=[GAPPED_SENSOR, WHOLE_SENSOR],
    )
    samples, rate, diag = await _extract_from_capture_buffer(
        record, buffer, START_TIME_NS, START_TIME_NS + 3 * PACKET_NS
    )
    assert rate == SAMPLE_RATE_HZ and diag["source"] == "python_buffer"
    # The bed fades every channel wherever any capsule is missing (one mask, as the capture buffer).
    for channel in samples:
        assert np.all(channel[GAP] == 0.0)
        assert 0.0 < channel[GAP.start - 1] < 0.5 * 0.5  # last sample before the hole, nearly faded out
        assert 0.0 < channel[GAP.stop] < 0.5 * 0.5  # first sample after it, just fading in
        assert channel[0] == pytest.approx(0.5) and channel[-1] == pytest.approx(0.5)


async def test_render_fallback_keeps_the_bed_when_one_capsule_is_absent_for_the_whole_window() -> None:
    buffer = await _buffer_with_one_lost_packet()
    absent_sensor = "node-a:ch2"  # never sent a packet
    record = SimpleNamespace(
        capture_audio_buffer=None,
        use_python_ingest=True,
        channel_sensor_ids=[WHOLE_SENSOR, absent_sensor],
    )
    samples, _rate, diag = await _extract_from_capture_buffer(
        record, buffer, START_TIME_NS, START_TIME_NS + 3 * PACKET_NS
    )
    assert diag["absent_channel_sensor_ids"] == [absent_sensor]
    np.testing.assert_allclose(samples[0], 0.5)  # the present capsule plays untouched
    assert np.all(samples[1] == 0.0)


async def test_render_fallback_fades_the_bed_where_a_capsule_stops_early() -> None:
    """A capsule whose audio ends 1 s before the window end is present, so its
    missing tail joins the bed mask: every channel fades out where it stops."""
    second_ns = 1_000_000_000
    buffer = MultiSensorBuffer(max_duration_seconds=10.0)
    packet = np.full(PACKET_SAMPLES, 0.5, dtype=np.float32)
    packet_count = 60  # 3 s
    for packet_index in range(packet_count):
        for sensor_id in (WHOLE_SENSOR, GAPPED_SENSOR):
            if sensor_id == GAPPED_SENSOR and packet_index >= packet_count - 20:
                continue  # stops 1 s early
            await buffer.append(
                sensor_id=sensor_id,
                sample_rate_hz=SAMPLE_RATE_HZ,
                start_time_ns=START_TIME_NS + packet_index * PACKET_NS,
                samples=packet,
            )
    record = SimpleNamespace(
        capture_audio_buffer=None, use_python_ingest=True, channel_sensor_ids=[WHOLE_SENSOR, GAPPED_SENSOR]
    )
    samples, _rate, diag = await _extract_from_capture_buffer(
        record, buffer, START_TIME_NS, START_TIME_NS + 3 * second_ns
    )
    stop_index = 2 * SAMPLE_RATE_HZ
    assert diag["absent_channel_sensor_ids"] == []
    assert samples.shape[1] == 3 * SAMPLE_RATE_HZ
    for channel in samples:
        assert channel[stop_index - 200] == pytest.approx(0.5)
        assert 0.0 < channel[stop_index - 1] < 0.25  # faded, not hard-cut
        assert np.all(channel[stop_index:] == 0.0)
