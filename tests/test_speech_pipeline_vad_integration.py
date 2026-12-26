"""Enabled speech pipeline end to end with the real Silero VAD (skipped when the
model is absent): a talker clip streamed into a real ``MultiSensorBuffer`` ->
S1 scanner (built by the factory in ``start()``) -> S3 pipeline -> fake STT ->
one stored transcript row, with the onset pin released."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.speech_pipeline_factory import build_speech_pipeline
from minimappr.core.speech_utterance_pipeline import SCANNER_STATE_RUNNING
from minimappr.storage.db import Storage
from tests.speech_pipeline_test_helpers import EmptyLiveTrackManager, StubSpeechToTextEngine
from tests.speech_vad_test_support import CAPTURE_LEVEL_SCENE_GAIN_DB, load_silero_model_or_skip, load_talker_clip

NODE_ID = "node-a"
SENSOR_IDS = ("node-a:ch0", "node-a:ch1")
PACKET_SECONDS = 0.02
POLL_EVERY_SECONDS = 0.5
TRANSCRIPT_WAIT_SECONDS = 10.0
# Audio time near wall time: MultiSensorBuffer.pin floors pins at now - 5 min.
AUDIO_TIME_BEHIND_WALL_CLOCK_NS = 60 * 1_000_000_000
# The clip's first phrase ("I died for beauty, but was scarce adjusted in the
# tomb"): Silero voices 0.42-4.20 s, then a ~0.5 s pause (> min_silence) splits
# the clip into two utterances, so cut inside that pause for exactly one.
FIRST_PHRASE_END_SECONDS = 4.4


class _SensorlessRegistry:
    """Two-channel node with no surveyed sensor positions -> node_only, unzoned."""

    async def list_nodes(self):
        return [SimpleNamespace(spec=SimpleNamespace(id=NODE_ID), sensor_ids=list(SENSOR_IDS))]

    async def sensors_for_node(self, node_id):
        return []


@pytest.fixture
async def storage(tmp_path: Path):
    store = Storage(tmp_path / "speech_integration.db")
    await store.initialize()
    yield store
    await store.close()


async def _stream_packets(buffer: MultiSensorBuffer, scanner, samples: np.ndarray, rate_hz: int, start_ns: int) -> int:
    packet_samples = int(PACKET_SECONDS * rate_hz)
    packets_per_poll = int(POLL_EVERY_SECONDS / PACKET_SECONDS)
    time_ns = start_ns
    for index, offset in enumerate(range(0, samples.size, packet_samples)):
        packet = samples[offset : offset + packet_samples]
        for sensor_id in SENSOR_IDS:
            await buffer.append(sensor_id, rate_hz, time_ns, packet)
        time_ns += round(packet.size * 1e9 / rate_hz)
        if (index + 1) % packets_per_poll == 0:
            await scanner.scan_once()
    await scanner.scan_once()
    return time_ns


async def test_enabled_pipeline_turns_talker_clip_into_one_transcript_row(tmp_path, storage, monkeypatch) -> None:
    load_silero_model_or_skip()
    engine = StubSpeechToTextEngine(text="i died for beauty")
    monkeypatch.setattr(
        "minimappr.classifiers.speech_to_text_engines.build_speech_to_text_engine_from_config",
        lambda speech_config, *, local_files_only=False: engine,
    )
    published: list = []

    async def _on_speech_barred(_utterance) -> None: ...

    async def _on_transcript(record) -> None:
        published.append(record)

    buffer = MultiSensorBuffer(max_duration_seconds=32.0)
    # Huge poll interval: the scanner's own loop ticks once at start; the test drives polls.
    settings = Settings(stt_enabled=True, speech_vad_poll_interval_seconds=3600.0, speech_audio_dir=tmp_path / "audio")
    host = SimpleNamespace(
        settings=settings,
        buffer=buffer,
        storage=storage,
        registry=_SensorlessRegistry(),
        tracker=EmptyLiveTrackManager(),
        coordinate_frame=None,
        zone_matcher=SimpleNamespace(),
        _on_transcript=_on_transcript,
        _position_observations=lambda: None,
        alert_evidence=SimpleNamespace(on_speech_barred=_on_speech_barred),
    )
    pipeline = build_speech_pipeline(host)
    await pipeline.start()
    try:
        assert pipeline.status()["scanner_state"] == SCANNER_STATE_RUNNING
        scanner = pipeline._scanner  # noqa: SLF001
        full_clip, rate_hz = load_talker_clip("talker_a_coleman_i_died_for_beauty.wav")
        # Studio clip brought down to tetra capture level (the VAD applies its input gain).
        talker = full_clip[: int(FIRST_PHRASE_END_SECONDS * rate_hz)] * np.float32(10.0 ** (CAPTURE_LEVEL_SCENE_GAIN_DB / 20.0))
        lead_in = np.zeros(rate_hz, np.float32)
        tail = np.zeros(int(1.5 * rate_hz), np.float32)
        start_ns = time.time_ns() - AUDIO_TIME_BEHIND_WALL_CLOCK_NS
        # Lead-in first so the scanner's cursor starts inside the buffer.
        lead_end_ns = await _stream_packets(buffer, scanner, lead_in, rate_hz, start_ns)
        await _stream_packets(buffer, scanner, np.concatenate([talker, tail]).astype(np.float32), rate_hz, lead_end_ns)

        deadline = time.monotonic() + TRANSCRIPT_WAIT_SECONDS
        while not published and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        rows = await storage.list_transcripts(since_ns=0, limit=10)
        status = pipeline.status()
    finally:
        await pipeline.aclose()

    assert len(rows) == 1, status
    assert len(published) == 1 and published[0].text == "i died for beauty"
    record = published[0]
    assert record.attribution_tier == "node_only" and record.node_id == NODE_ID
    talker_start_ns, talker_end_ns = lead_end_ns, lead_end_ns + round(talker.size * 1e9 / rate_hz)
    assert talker_start_ns <= record.utterance_start_ns < record.utterance_end_ns <= talker_end_ns
    assert record.audio_path is None  # retention off by default: text only
    assert engine.calls and engine.calls[0][1] == rate_hz
    assert buffer._pins == {}  # noqa: SLF001 — the onset pin was released after extraction
    assert status["counters"]["transcripts_stored"] == 1
