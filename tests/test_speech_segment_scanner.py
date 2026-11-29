"""Speech segment scanner: polls a real MultiSensorBuffer, emits utterances in audio
time with an onset pin, counts buffer/inference/sink trouble, measures CPU."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.speech_config import SpeechVadConfig
from minimappr.core.speech_contracts import SpeechUtterance
from minimappr.core.speech_segment_scanner import (
    SPEECH_VAD_PIN_PREFIX,
    SpeechSegmentScanner,
    SpeechSegmentScannerTuning,
    create_speech_segment_scanner,
)
from minimappr.core.speech_vad_segmenter import SileroSpeechVadSegmenter, SpeechVadThresholds
from tests.speech_vad_test_support import (
    SCENE_BASE_TIME_NS,
    ScriptedProbabilityModel,
    assert_first_and_last_bounds_within,
    build_speech_in_noise_scene,
    load_silero_model_or_skip,
)

RATE_HZ = 16_000
MS = 1_000_000
NODE_ID = "node-a"
SENSOR_IDS = ("node-a:ch1", "node-a:ch0")
VAD_CONFIG = SpeechVadConfig(
    scanner_enabled=True, model_path=Path("data/models/silero_vad.onnx"), poll_interval_seconds=0.5,
    threshold=0.5, min_utterance_ms=250.0, max_utterance_ms=20_000.0, pre_roll_ms=300.0, post_roll_ms=300.0,
)
NO_HOLDBACK = SpeechSegmentScannerTuning(read_holdback_ms=0.0, max_read_seconds=5.0)


class Harness:
    def __init__(self, *, buffer_seconds=32.0, model=None, tuning=NO_HOLDBACK, nodes=None):
        self.buffer = MultiSensorBuffer(max_duration_seconds=buffer_seconds)
        self.model = model or ScriptedProbabilityModel(window_samples=160)
        self.utterances: list[SpeechUtterance] = []
        self.nodes = {NODE_ID: SENSOR_IDS} if nodes is None else nodes
        self.sink_should_fail = False
        self.segmenter = SileroSpeechVadSegmenter(self.model, SpeechVadThresholds.from_vad_config(VAD_CONFIG))
        self.scanner = SpeechSegmentScanner(
            buffer=self.buffer, segmenter=self.segmenter, node_sensor_ids_provider=self._nodes,
            vad_config_provider=lambda: VAD_CONFIG, sink=self._sink, tuning=tuning,
        )
        self.appended_until_ns = SCENE_BASE_TIME_NS

    async def _nodes(self):
        return dict(self.nodes)

    async def _sink(self, utterance):
        if self.sink_should_fail:
            raise RuntimeError("sink down")
        self.utterances.append(utterance)

    async def append(self, samples, *, rate=RATE_HZ, skip_ns=0):
        self.appended_until_ns += skip_ns
        for sensor_id in SENSOR_IDS:
            await self.buffer.append(sensor_id, rate, self.appended_until_ns, np.asarray(samples, np.float32))
        self.appended_until_ns += round(len(samples) * 1e9 / rate)

    def node_status(self):
        return self.scanner.status()["nodes"][NODE_ID]


def _pattern(*spans_ms):
    return np.concatenate([np.full(int(ms * RATE_HZ / 1000), 1.0 if kind == "s" else 0.0, np.float32) for kind, ms in spans_ms])


async def _stream(harness, audio, *, rate=RATE_HZ, frame_ms=20.0, poll_every_ms=500.0):
    """Append in packet-sized frames, polling like the live loop would."""
    frame = int(frame_ms * rate / 1000)
    frames_per_poll = max(1, int(poll_every_ms / frame_ms))
    for index, offset in enumerate(range(0, audio.size, frame)):
        await harness.append(audio[offset : offset + frame], rate=rate)
        if (index + 1) % frames_per_poll == 0:
            await harness.scanner.scan_once()
    await harness.scanner.scan_once()


async def test_utterance_in_audio_time_with_rolls_sensor_ids_and_onset_pin():
    harness = Harness()
    await harness.append(_pattern(("q", 100)))
    await harness.scanner.scan_once()  # first poll only sets the cursor
    cursor_start_ns = harness.appended_until_ns
    pins_seen = []
    original_pin = harness.buffer.pin
    harness.buffer.pin = lambda pin_id, start_ns: (pins_seen.append((pin_id, start_ns)), original_pin(pin_id, start_ns))[1]
    await _stream(harness, _pattern(("q", 1000), ("s", 1500), ("q", 1500)))
    assert len(harness.utterances) == 1
    utterance = harness.utterances[0]
    assert utterance.node_id == NODE_ID and utterance.sensor_ids == tuple(sorted(SENSOR_IDS))
    assert abs(utterance.utterance_start_ns - (cursor_start_ns + 1000 * MS)) <= MS
    assert abs(utterance.utterance_end_ns - (cursor_start_ns + 2500 * MS)) <= MS
    assert utterance.clip_start_ns == utterance.utterance_start_ns - 300 * MS
    assert utterance.clip_end_ns == utterance.utterance_end_ns + 300 * MS
    # Pinned at onset - pre-roll while the run was still open, and the pin travels with the utterance.
    assert len(pins_seen) == 1 and pins_seen[0][0] == utterance.buffer_pin_id
    assert pins_seen[0][1] == utterance.clip_start_ns
    assert utterance.buffer_pin_id.startswith(f"{SPEECH_VAD_PIN_PREFIX}:{NODE_ID}:")
    assert utterance.buffer_pin_id in harness.buffer._pins
    status = harness.node_status()
    assert status["vad_sensor_id"] == "node-a:ch0" and status["utterances_emitted"] == 1


async def test_discarded_short_run_releases_its_pin():
    harness = Harness()
    await harness.append(_pattern(("q", 100)))
    await harness.scanner.scan_once()
    # The run is open across a poll boundary (pinned), then turns out too short.
    await _stream(harness, _pattern(("q", 400), ("s", 200), ("q", 1500)), poll_every_ms=500.0)
    assert harness.utterances == []
    assert harness.buffer._pins == {}
    assert harness.node_status()["pins_released_discarded_run"] == 1


async def test_missing_node_audio_is_counted():
    harness = Harness()
    await harness.scanner.scan_once()
    await harness.scanner.scan_once()
    assert harness.node_status()["missing_node_audio"] == 2


async def test_buffer_read_errors_are_counted_and_loop_survives():
    harness = Harness()
    await harness.append(_pattern(("q", 500)))

    async def broken_snapshot(_sensor_ids):
        raise RuntimeError("buffer exploded")

    harness.buffer.snapshot_state = broken_snapshot
    await harness.scanner.start()
    try:
        await harness.scanner.scan_once()
        assert harness.node_status()["buffer_read_errors"] >= 1
        assert harness.scanner.status()["running"] is True
    finally:
        await harness.scanner.stop()


async def test_overrun_past_ring_buffer_is_counted_and_stream_restarts():
    harness = Harness(buffer_seconds=3.0)
    await harness.append(_pattern(("q", 500)))
    await harness.scanner.scan_once()
    await harness.append(_pattern(("q", 500)))
    await harness.scanner.scan_once()  # segmenter has a stream for the node now
    await harness.append(_pattern(("q", 4000)))  # 4 s unread, only 3 s retained
    await harness.scanner.scan_once()
    await harness.append(_pattern(("q", 500)))
    await harness.scanner.scan_once()
    assert harness.node_status()["buffer_overruns"] == 1
    assert harness.scanner.status()["segmenter"]["stream_restarts_discontinuity"] == 1


async def test_catch_up_skip_when_far_behind():
    harness = Harness(tuning=replace(NO_HOLDBACK, max_read_seconds=1.0))
    await harness.append(_pattern(("q", 500)))
    await harness.scanner.scan_once()
    await harness.append(_pattern(("q", 3000)))
    await harness.scanner.scan_once()
    assert harness.node_status()["catch_up_skips"] == 1


async def test_gap_samples_are_counted():
    harness = Harness()
    await harness.append(_pattern(("q", 500)))
    await harness.scanner.scan_once()
    # 200 ms of lost packets between 20 ms frames (the buffer only snaps jitter under half a frame).
    await harness.append(_pattern(("q", 20)), skip_ns=200 * MS)
    await harness.append(_pattern(("q", 20)))
    await harness.scanner.scan_once()
    assert harness.node_status()["gap_samples"] == pytest.approx(0.2 * RATE_HZ, abs=2)


async def test_inference_error_counted_and_node_recovers():
    harness = Harness(model=ScriptedProbabilityModel(window_samples=160, fail_next_call=True))
    await harness.append(_pattern(("q", 100)))
    await harness.scanner.scan_once()
    await harness.append(_pattern(("q", 500)))
    await harness.scanner.scan_once()
    assert harness.node_status()["inference_errors"] == 1
    await _stream(harness, _pattern(("q", 500), ("s", 1000), ("q", 1500)))
    assert len(harness.utterances) == 1


async def test_sink_error_counted_and_pin_released():
    harness = Harness()
    harness.sink_should_fail = True
    await harness.append(_pattern(("q", 100)))
    await harness.scanner.scan_once()
    await _stream(harness, _pattern(("q", 500), ("s", 1000), ("q", 1500)))
    assert harness.node_status()["sink_errors"] == 1
    assert harness.buffer._pins == {}


async def test_removed_node_is_forgotten_and_pins_released():
    harness = Harness()
    await harness.append(_pattern(("q", 100)))
    await harness.scanner.scan_once()
    await _stream(harness, _pattern(("q", 500), ("s", 600)))
    assert harness.buffer._pins  # run still open
    harness.nodes = {}
    await harness.scanner.scan_once()
    assert harness.buffer._pins == {} and NODE_ID not in harness.scanner.status()["nodes"]


async def test_create_scanner_loads_real_model_and_reports_tier():
    load_silero_model_or_skip()
    harness = Harness()
    scanner = await create_speech_segment_scanner(
        buffer=harness.buffer, node_sensor_ids_provider=harness._nodes, vad_config_provider=lambda: VAD_CONFIG, sink=harness._sink
    )
    model_status = scanner.status()["model"]
    assert model_status["path"].endswith("silero_vad.onnx") and model_status["lookup_tier"]


async def test_real_model_end_to_end_bounds_and_cpu_per_node():
    """Acceptance through the live buffer: 48 kHz talker scene in 20 dB noise
    streamed as 20 ms packets, polled every 0.5 s with the default holdback."""
    model = load_silero_model_or_skip()
    scene = build_speech_in_noise_scene(signal_to_noise_db=20.0)
    harness = Harness(model=model, tuning=SpeechSegmentScannerTuning())
    # One second of lead-in so the first cursor (buffer end - holdback) is inside the buffer.
    await harness.append(np.zeros(scene.sample_rate_hz, np.float32), rate=scene.sample_rate_hz)
    await harness.scanner.scan_once()
    scene_start_ns = harness.appended_until_ns
    truth = tuple((start - SCENE_BASE_TIME_NS + scene_start_ns, end - SCENE_BASE_TIME_NS + scene_start_ns) for start, end in scene.truth_spans_ns)
    tail = np.zeros(scene.sample_rate_hz, np.float32)
    await _stream(harness, np.concatenate([scene.samples, tail]), rate=scene.sample_rate_hz)
    segments = [_as_segment(u) for u in harness.utterances]
    assert_first_and_last_bounds_within(segments, truth, 100 * MS)
    status = harness.node_status()
    assert status["buffer_read_errors"] == 0 and status["buffer_overruns"] == 0
    cpu_ms_per_second = status["inference_cpu_ms_per_audio_second"]
    print(f"\nspeech VAD CPU per node: {cpu_ms_per_second:.2f} ms per audio second "
          f"({status['audio_seconds_scanned']:.1f} s scanned)")
    assert 0.0 < cpu_ms_per_second < 200.0


def _as_segment(utterance):
    from minimappr.core.speech_contracts import VadSegment

    return VadSegment(utterance.utterance_start_ns, utterance.utterance_end_ns, utterance.peak_speech_probability)


async def test_registry_adapter_maps_node_ids_to_sensor_ids():
    from types import SimpleNamespace

    from minimappr.core.speech_segment_scanner import node_sensor_ids_from_registry

    class FakeRegistry:
        async def list_nodes(self):
            return [
                SimpleNamespace(spec=SimpleNamespace(id="node-a"), sensor_ids=["node-a:ch0", "node-a:ch1"]),
                SimpleNamespace(spec=SimpleNamespace(id="node-idle"), sensor_ids=[]),
            ]

    assert await node_sensor_ids_from_registry(FakeRegistry())() == {"node-a": ("node-a:ch0", "node-a:ch1")}


async def test_stalled_node_flushes_open_pin_and_waiting_utterances():
    """A node that stops sending mid-utterance must not hold buffer pins until the 5 min TTL."""
    harness = Harness(tuning=replace(NO_HOLDBACK, stalled_node_pin_release_seconds=0.0))
    await harness.append(_pattern(("q", 100)))
    await harness.scanner.scan_once()
    await _stream(harness, _pattern(("q", 500), ("s", 600)))
    assert harness.buffer._pins  # run open, audio stops here
    await harness.scanner.scan_once()  # no new audio: stalled
    assert harness.buffer._pins == {}
    assert harness.node_status()["stalled_node_flushes"] == 1
    # Audio resumes: the node scans normally again.
    await _stream(harness, _pattern(("q", 500), ("s", 1000), ("q", 1500)))
    assert len(harness.utterances) == 1


async def test_stalled_node_emits_utterance_still_waiting_for_post_roll():
    harness = Harness(tuning=replace(NO_HOLDBACK, stalled_node_pin_release_seconds=0.0))
    # A max-length cut closes a run whose post-roll is not read yet when the audio stops.
    harness.scanner._vad_config_provider = lambda: replace(VAD_CONFIG, max_utterance_ms=1000.0)
    await harness.append(_pattern(("q", 100)))
    await harness.scanner.scan_once()
    await harness.append(_pattern(("q", 300), ("s", 1100)))
    await harness.scanner.scan_once()
    assert harness.utterances == [] and harness.scanner._nodes[NODE_ID].waiting_for_post_roll
    await harness.scanner.scan_once()  # stalled
    assert len(harness.utterances) == 1
    # The emitted utterance keeps its pin (the sink owns it); the open run's pin is released.
    assert set(harness.buffer._pins) == {harness.utterances[0].buffer_pin_id}
    assert harness.node_status()["stalled_node_flushes"] == 1
