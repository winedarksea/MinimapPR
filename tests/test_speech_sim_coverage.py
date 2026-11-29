"""S6 acceptance: the shipped S1 VAD scanner covers >= 90% of ground-truth speech time on the
simulated room scenes (two talkers; talker + piano), run over a real ``MultiSensorBuffer``.

The simulated tetra (MEMS, 120 dB SPL full scale) captures conversational speech near -55 dBFS,
where Silero's probability collapses (~31% coverage under the piano without gain); S1 therefore
applies ``SileroVadInferenceConfig.input_gain_db`` (+30 dB) to the VAD's copy of the audio.
"""

from __future__ import annotations

import pytest

from minimappr.sim.speech_scenario_scenes import ROOM_SPEECH_SCENE_IDS
from tests.speech_sim_test_support import measured_scene_condition

# Plan acceptance (S6): coverage >= 90% of speech time.
MIN_SPEECH_COVERAGE = 0.90
# Utterance time outside every talker's emission window (music-only VAD alarms). Measured
# 0.10 s (two talkers) and 0.32 s (talker + piano) with the +30 dB input gain; loose ceiling against a VAD that
# starts firing on the piano throughout.
MAX_EMITTED_SECONDS_OUTSIDE_TALKER_WINDOWS = 1.0


@pytest.mark.parametrize("scene_id", ROOM_SPEECH_SCENE_IDS)
def test_shipped_vad_scanner_covers_speech_time(scene_id: str) -> None:
    condition = measured_scene_condition(scene_id)
    vad = condition["vad"]
    print(f"\n{scene_id} (VAD input gain +{condition['vad_input_gain_db']:.0f} dB): {vad}")
    assert vad["coverage"] >= MIN_SPEECH_COVERAGE, vad
    for talker_id, coverage in vad["coverage_by_talker"].items():
        assert coverage >= MIN_SPEECH_COVERAGE, (talker_id, vad)
    assert vad["emitted_seconds_outside_talker_windows"] <= MAX_EMITTED_SECONDS_OUTSIDE_TALKER_WINDOWS, vad


@pytest.mark.parametrize("scene_id", ROOM_SPEECH_SCENE_IDS)
def test_vad_stage_read_the_whole_scene_without_buffer_trouble(scene_id: str) -> None:
    """The coverage number is only meaningful if the scanner saw every sample once."""
    condition = measured_scene_condition(scene_id)
    counters = condition["vad_scanner"]["node_counters"]
    for name in ("buffer_overruns", "catch_up_skips", "gap_samples", "timeline_regressions", "buffer_read_errors", "inference_errors", "sink_errors"):
        assert counters[name] == 0, (name, counters)
    assert condition["vad_scanner"]["tick_errors"] == 0
    assert condition["vad_scanner"]["segmenter"]["stream_restarts_discontinuity"] == 0
    duration_s = condition["_scene_report"]["duration_s"]
    assert counters["audio_seconds_scanned"] >= duration_s, counters
