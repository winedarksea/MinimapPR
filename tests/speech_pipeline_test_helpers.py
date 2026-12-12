"""Shared builders + stubs for the S3 speech tests (utterances, attributions,
buffer and STT engine stand-ins for the S1/S2 modules)."""

from __future__ import annotations

import numpy as np

from minimappr.core.speech_contracts import AttributionTier, SpeechToTextResult, SpeechUtterance, TrackAttribution

SAMPLE_RATE_HZ = 16_000
NS_PER_SECOND = 1_000_000_000


def make_utterance(
    utterance_id: str = "utt-1",
    *,
    node_id: str = "node-a",
    sensor_ids: tuple[str, ...] = ("node-a:ch0", "node-a:ch1"),
    start_ns: int = 10 * NS_PER_SECOND,
    duration_ns: int = NS_PER_SECOND,
    roll_ns: int = 300_000_000,
    buffer_pin_id: str | None = "speech-pin-utt-1",
) -> SpeechUtterance:
    return SpeechUtterance(
        utterance_id=utterance_id,
        node_id=node_id,
        sensor_ids=sensor_ids,
        utterance_start_ns=start_ns,
        utterance_end_ns=start_ns + duration_ns,
        clip_start_ns=start_ns - roll_ns,
        clip_end_ns=start_ns + duration_ns + roll_ns,
        peak_speech_probability=0.93,
        buffer_pin_id=buffer_pin_id,
    )


def make_node_only_attribution(zone_ids: tuple[str, ...] = ()) -> TrackAttribution:
    return TrackAttribution(
        tier=AttributionTier.NODE_ONLY, track_id=None, zone_ids=zone_ids, position_m=(1.0, 2.0, 0.0)
    )


class StubPinnedBuffer:
    """``MultiSensorBuffer`` stand-in: per-sensor constant-amplitude tone, pin bookkeeping."""

    def __init__(self, amplitude_by_sensor: dict[str, float] | None = None) -> None:
        self.amplitude_by_sensor = amplitude_by_sensor or {}
        self.unpinned: list[str] = []
        self.extract_calls: list[tuple[tuple[str, ...], int, int]] = []

    def unpin(self, session_id: str) -> None:
        self.unpinned.append(session_id)

    async def extract_range_with_coverage(self, sensor_ids, start_ns, end_ns):
        self.extract_calls.append((tuple(sensor_ids), start_ns, end_ns))
        sample_count = int((end_ns - start_ns) * SAMPLE_RATE_HZ // NS_PER_SECOND)
        tone = np.sin(2.0 * np.pi * 440.0 * np.arange(sample_count) / SAMPLE_RATE_HZ).astype(np.float32)
        channels = np.stack([tone * self.amplitude_by_sensor.get(sensor_id, 0.1) for sensor_id in sensor_ids])
        return channels.astype(np.float32), SAMPLE_RATE_HZ, {}, np.ones(channels.shape, dtype=np.bool_)


class StubSpeechToTextEngine:
    engine_name = "stub_stt"

    def __init__(self, text: str = "help me please") -> None:
        self.text = text
        self.calls: list[tuple[int, int, str]] = []

    def transcribe(self, samples, sample_rate_hz, *, language):
        self.calls.append((int(samples.size), int(sample_rate_hz), language))
        return SpeechToTextResult(text=self.text, confidence=0.8, language=language, engine=self.engine_name)


class EmptyLiveTrackManager:
    """``FusionNode.tracker`` stand-in for factory hosts: no live tracks, so the
    track-overlap attributor resolves every utterance to ``node_only``."""

    async def snapshot(self) -> list:
        return []
