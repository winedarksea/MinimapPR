"""Speech VAD segmenter: hysteresis, audio-time bounds, splits, restarts, and the
±100 ms acceptance on real talker clips in silence and noise."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.core.speech_vad_segmenter import (
    SileroSpeechVadSegmenter,
    SpeechVadSegmenterTuning,
    SpeechVadThresholds,
)
from tests.speech_vad_test_support import (
    SCENE_BASE_TIME_NS,
    ScriptedProbabilityModel,
    assert_first_and_last_bounds_within,
    build_speech_in_noise_scene,
    load_silero_model_or_skip,
)

RATE_HZ = 16_000
WINDOW = 160  # 10 ms scripted windows
MS = 1_000_000
BOUND_TOLERANCE_NS = 100 * MS


def _thresholds(min_ms=250.0, max_ms=20_000.0, threshold=0.5) -> SpeechVadThresholds:
    return SpeechVadThresholds(threshold=threshold, min_utterance_ns=int(min_ms * MS), max_utterance_ns=int(max_ms * MS))


def _segmenter(**threshold_kwargs) -> tuple[SileroSpeechVadSegmenter, ScriptedProbabilityModel]:
    model = ScriptedProbabilityModel(window_samples=WINDOW)
    tuning = SpeechVadSegmenterTuning(negative_threshold_offset=0.15, min_silence_ms=400.0, contiguity_tolerance_ms=5.0)
    return SileroSpeechVadSegmenter(model, _thresholds(**threshold_kwargs), tuning), model


def _pattern(*spans_ms: tuple[str, float]) -> np.ndarray:
    """('s', ms) speech (1.0) / ('q', ms) quiet (0.0) blocks."""
    return np.concatenate([np.full(int(ms * RATE_HZ / 1000), 1.0 if kind == "s" else 0.0, np.float32) for kind, ms in spans_ms])


def _feed_in_chunks(segmenter, audio, *, chunk_ms=500.0, start_ns=SCENE_BASE_TIME_NS, node_id="node-a"):
    chunk = int(chunk_ms * RATE_HZ / 1000)
    segments = []
    for offset in range(0, audio.size, chunk):
        segments += segmenter.feed(
            node_id=node_id, samples=audio[offset : offset + chunk], sample_rate_hz=RATE_HZ,
            window_start_ns=start_ns + round(offset * 1e9 / RATE_HZ),
        )
    return segments


def test_voiced_run_bounds_are_exact_audio_time():
    segmenter, _ = _segmenter()
    segments = _feed_in_chunks(segmenter, _pattern(("q", 1000), ("s", 1200), ("q", 1000)))
    assert len(segments) == 1
    assert segments[0].start_ns - SCENE_BASE_TIME_NS == 1000 * MS
    assert segments[0].end_ns - SCENE_BASE_TIME_NS == 2200 * MS
    assert segments[0].peak_speech_probability == pytest.approx(1.0)


def test_short_pause_is_bridged_and_long_pause_splits():
    segmenter, _ = _segmenter()
    audio = _pattern(("q", 500), ("s", 600), ("q", 300), ("s", 600), ("q", 600), ("s", 600), ("q", 1000))
    segments = _feed_in_chunks(segmenter, audio)
    bounds_ms = [((s.start_ns - SCENE_BASE_TIME_NS) // MS, (s.end_ns - SCENE_BASE_TIME_NS) // MS) for s in segments]
    assert bounds_ms == [(500, 2000), (2600, 3200)]


def test_runs_shorter_than_min_are_discarded():
    segmenter, _ = _segmenter(min_ms=250.0)
    segments = _feed_in_chunks(segmenter, _pattern(("q", 500), ("s", 200), ("q", 1000)))
    assert segments == []
    assert segmenter.counters.segments_discarded_too_short == 1


def test_long_run_is_split_at_max_length_and_continues():
    segmenter, _ = _segmenter(max_ms=1000.0)
    segments = _feed_in_chunks(segmenter, _pattern(("q", 500), ("s", 2500), ("q", 1000)))
    bounds_ms = [((s.start_ns - SCENE_BASE_TIME_NS) // MS, (s.end_ns - SCENE_BASE_TIME_NS) // MS) for s in segments]
    assert bounds_ms == [(500, 1500), (1500, 2500), (2500, 3000)]
    assert segmenter.counters.max_length_splits == 2


def test_open_segment_start_reported_until_close():
    segmenter, _ = _segmenter()
    segmenter.feed(node_id="n", samples=_pattern(("q", 500), ("s", 500)), sample_rate_hz=RATE_HZ, window_start_ns=SCENE_BASE_TIME_NS)
    assert segmenter.open_segment_start_ns("n") == SCENE_BASE_TIME_NS + 500 * MS
    segmenter.feed(node_id="n", samples=_pattern(("q", 1000)), sample_rate_hz=RATE_HZ, window_start_ns=SCENE_BASE_TIME_NS + 1000 * MS)
    assert segmenter.open_segment_start_ns("n") is None
    assert segmenter.open_segment_start_ns("unknown") is None


def test_discontinuity_closes_open_run_at_last_voiced_and_restarts_stream():
    segmenter, model = _segmenter()
    first = segmenter.feed(node_id="n", samples=_pattern(("q", 500), ("s", 500)), sample_rate_hz=RATE_HZ, window_start_ns=SCENE_BASE_TIME_NS)
    assert first == ()
    # Next feed starts 3 s later than the previous one ended (overrun / skip).
    jumped = segmenter.feed(node_id="n", samples=_pattern(("q", 500)), sample_rate_hz=RATE_HZ, window_start_ns=SCENE_BASE_TIME_NS + 4000 * MS)
    assert [(s.start_ns - SCENE_BASE_TIME_NS) // MS for s in jumped] == [500]
    assert [(s.end_ns - SCENE_BASE_TIME_NS) // MS for s in jumped] == [1000]
    assert segmenter.counters.stream_restarts_discontinuity == 1
    assert model.streams_created == 2


def test_sample_rate_change_restarts_stream():
    segmenter, model = _segmenter()
    segmenter.feed(node_id="n", samples=_pattern(("q", 500)), sample_rate_hz=RATE_HZ, window_start_ns=SCENE_BASE_TIME_NS)
    segmenter.feed(node_id="n", samples=np.zeros(4800, np.float32), sample_rate_hz=48_000, window_start_ns=SCENE_BASE_TIME_NS + 500 * MS)
    assert segmenter.counters.stream_restarts_sample_rate_change == 1
    assert model.streams_created == 2


def test_nodes_are_independent_and_reset_drops_state():
    segmenter, _ = _segmenter()
    segmenter.feed(node_id="a", samples=_pattern(("s", 500)), sample_rate_hz=RATE_HZ, window_start_ns=SCENE_BASE_TIME_NS)
    segmenter.feed(node_id="b", samples=_pattern(("q", 500)), sample_rate_hz=RATE_HZ, window_start_ns=SCENE_BASE_TIME_NS)
    assert segmenter.open_segment_start_ns("a") is not None
    assert segmenter.open_segment_start_ns("b") is None
    segmenter.reset("a")
    assert segmenter.open_segment_start_ns("a") is None


def test_threshold_patch_takes_effect():
    segmenter, _ = _segmenter()
    half = np.full(RATE_HZ, 0.6, np.float32)
    segmenter.apply_thresholds(_thresholds(threshold=0.7))
    assert segmenter.feed(node_id="n", samples=half, sample_rate_hz=RATE_HZ, window_start_ns=SCENE_BASE_TIME_NS) == ()
    assert segmenter.open_segment_start_ns("n") is None


@pytest.mark.parametrize("signal_to_noise_db", [None, 20.0, 10.0])
def test_real_talker_bounds_within_100_ms(signal_to_noise_db):
    """Acceptance: Silero on the room_audio talker clips (48 kHz capture), utterance
    bounds within ±100 ms of the clips' measured speech onset/offset."""
    model = load_silero_model_or_skip()
    scene = build_speech_in_noise_scene(signal_to_noise_db=signal_to_noise_db)
    segmenter = SileroSpeechVadSegmenter(model, _thresholds())
    chunk = scene.sample_rate_hz // 2
    segments = []
    for offset in range(0, scene.samples.size, chunk):
        segments += segmenter.feed(
            node_id="n", samples=scene.samples[offset : offset + chunk], sample_rate_hz=scene.sample_rate_hz,
            window_start_ns=SCENE_BASE_TIME_NS + round(offset * 1e9 / scene.sample_rate_hz),
        )
    assert_first_and_last_bounds_within(segments, scene.truth_spans_ns, BOUND_TOLERANCE_NS)
    # No utterance outside the embedded speech.
    for segment in segments:
        assert any(segment.end_ns > start and segment.start_ns < end for start, end in scene.truth_spans_ns)
