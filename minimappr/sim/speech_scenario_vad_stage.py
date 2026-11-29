"""S6 VAD stage: stream a rendered room scene into a real ``MultiSensorBuffer`` and run the
production S1 ``SpeechSegmentScanner`` (real Silero VAD) over it.

This is the live path, not the segmenter alone: 20 ms packets of every capsule are appended
in audio time, the scanner polls every ``scan_every_seconds`` of audio (``scan_once``, as its
own task would), reads its reference capsule, pins onset audio and emits ``SpeechUtterance``s.
The buffer is returned with the audio still in it so the extraction stage reads clips through
the production ``PinnedBufferClipAudioFetcher``.

Two scene-framing choices, both explicit:

* Audio time is rebased near wall-clock (``MultiSensorBuffer.pin`` floors pins at now - 5 min,
  and live GPS/NTP packet time is near wall time).
* ``lead_in_seconds`` of digital silence precede the scene: the scanner's cursor initialises
  at the buffer end on its first poll, so without a lead-in the scene's first
  ``read_holdback`` would be skipped. ``tail_seconds`` of silence after the scene let the
  last run close and its post-roll be read.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.speech_config import SpeechVadConfig
from minimappr.core.speech_contracts import SpeechUtterance
from minimappr.core.speech_segment_scanner import SpeechSegmentScanner
from minimappr.core.speech_vad_segmenter import SileroSpeechVadSegmenter, SpeechVadThresholds
from minimappr.sim.speech_scenario_scenes import NANOSECONDS_PER_SECOND, RenderedSpeechScene


@dataclass(frozen=True, slots=True)
class SpeechScenarioVadStageConfig:
    """Streaming framing of one scene (see module docstring)."""

    packet_seconds: float = 0.02
    scan_every_seconds: float = 0.5
    lead_in_seconds: float = 1.0
    tail_seconds: float = 1.5
    # Audio time of the scene start = wall clock now minus this (pins need near-wall time).
    audio_time_behind_wall_clock_seconds: float = 60.0
    # Ring length beyond lead-in + scene + tail, so nothing is evicted before extraction.
    buffer_headroom_seconds: float = 10.0


@dataclass(slots=True, eq=False)
class SceneVadStageResult:
    buffer: MultiSensorBuffer
    utterances: list[SpeechUtterance]
    # Audio time (ns) of scene second 0.
    scene_start_ns: int
    scanner_status: dict[str, Any] = field(default_factory=dict)

    def session_seconds(self, time_ns: int) -> float:
        return (time_ns - self.scene_start_ns) / NANOSECONDS_PER_SECOND


class InputGainSpeechProbabilityModel:
    """``SpeechProbabilityModel`` wrapper that scales the capture samples before the VAD.

    Measurement condition, not production code: the simulated tetra (MEMS, 120 dB SPL full
    scale) puts conversational speech near -55 dBFS, where Silero's probabilities collapse.
    Running the scanner through this wrapper measures what an S1 input-gain stage would
    buy while extraction and STT still read the untouched buffer. ``gain_db = 0`` is the
    production chain as shipped. Scaled samples are clipped to full scale, as a fixed-point
    gain stage would.
    """

    def __init__(self, model: Any, gain_db: float) -> None:
        self._model = model
        self.gain_db = float(gain_db)
        self._linear_gain = np.float32(10.0 ** (self.gain_db / 20.0))

    def new_stream(self, capture_sample_rate_hz: int):
        return self._model.new_stream(capture_sample_rate_hz)

    def speech_probabilities(self, stream, capture_samples):
        scaled = np.clip(np.asarray(capture_samples, dtype=np.float32) * self._linear_gain, -1.0, 1.0)
        return self._model.speech_probabilities(stream, scaled)


class _CollectingUtteranceSink:
    def __init__(self) -> None:
        self.utterances: list[SpeechUtterance] = []

    async def __call__(self, utterance: SpeechUtterance) -> None:
        self.utterances.append(utterance)


async def _append_and_scan(
    buffer: MultiSensorBuffer,
    scanner: SpeechSegmentScanner,
    channels: np.ndarray,
    sensor_ids: tuple[str, ...],
    sample_rate_hz: int,
    start_ns: int,
    config: SpeechScenarioVadStageConfig,
) -> int:
    """Append ``channels`` packet by packet from ``start_ns``; returns the end time (ns)."""
    packet_samples = int(round(config.packet_seconds * sample_rate_hz))
    packets_per_scan = max(1, int(round(config.scan_every_seconds / config.packet_seconds)))
    time_ns = start_ns
    for packet_index, offset in enumerate(range(0, channels.shape[1], packet_samples)):
        packet = channels[:, offset : offset + packet_samples]
        for row, sensor_id in enumerate(sensor_ids):
            await buffer.append(sensor_id, sample_rate_hz, time_ns, np.ascontiguousarray(packet[row]))
        time_ns += int(round(packet.shape[1] * NANOSECONDS_PER_SECOND / sample_rate_hz))
        if (packet_index + 1) % packets_per_scan == 0:
            await scanner.scan_once()
    await scanner.scan_once()
    return time_ns


async def run_vad_scanner_over_scene(
    scene: RenderedSpeechScene,
    *,
    vad_model: Any,
    vad_config: SpeechVadConfig,
    config: SpeechScenarioVadStageConfig = SpeechScenarioVadStageConfig(),
) -> SceneVadStageResult:
    """Run S1 over the scene's 4-channel mixture; ``vad_model`` is a loaded ``SileroVadModel``."""
    sensor_ids = scene.channel_sensor_ids
    rate_hz = scene.sample_rate_hz
    buffer = MultiSensorBuffer(
        max_duration_seconds=config.lead_in_seconds + scene.duration_s + config.tail_seconds + config.buffer_headroom_seconds
    )
    sink = _CollectingUtteranceSink()

    async def node_sensor_ids() -> dict[str, tuple[str, ...]]:
        return {scene.node_id: sensor_ids}

    scanner = SpeechSegmentScanner(
        buffer=buffer,
        segmenter=SileroSpeechVadSegmenter(vad_model, SpeechVadThresholds.from_vad_config(vad_config)),
        node_sensor_ids_provider=node_sensor_ids,
        vad_config_provider=lambda: vad_config,
        sink=sink,
    )
    scene_start_ns = time.time_ns() - int(config.audio_time_behind_wall_clock_seconds * NANOSECONDS_PER_SECOND)
    lead_in_ns = int(round(config.lead_in_seconds * NANOSECONDS_PER_SECOND))
    channel_count = len(sensor_ids)
    silence = lambda seconds: np.zeros((channel_count, int(round(seconds * rate_hz))), dtype=np.float32)  # noqa: E731
    try:
        lead_end_ns = await _append_and_scan(buffer, scanner, silence(config.lead_in_seconds), sensor_ids, rate_hz, scene_start_ns - lead_in_ns, config)
        if lead_end_ns != scene_start_ns:
            raise RuntimeError(f"lead-in ended at {lead_end_ns}, expected the scene start {scene_start_ns}")
        scene_end_ns = await _append_and_scan(buffer, scanner, scene.mixture, sensor_ids, rate_hz, scene_start_ns, config)
        await _append_and_scan(buffer, scanner, silence(config.tail_seconds), sensor_ids, rate_hz, scene_end_ns, config)
        status = scanner.status()
    finally:
        await scanner.stop()
    return SceneVadStageResult(buffer=buffer, utterances=list(sink.utterances), scene_start_ns=scene_start_ns, scanner_status=status)
