"""C3 speech contract: settings, transcript columns + cursor query, pipeline factory."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.speech_config import SPEECH_EXTRACTION_METHODS
from minimappr.core.speech_contracts import (
    AttributionTier,
    CapturePolicyAction,
    CapturePolicyDecision,
    SpeechExtractionMethod,
    SpeechToTextResult,
    SpeechUtterance,
    TrackAttribution,
    TranscriptQuery,
    WordTiming,
    transcript_record_from_utterance,
)
from minimappr.core.speech_pipeline_factory import (
    SPEECH_PIPELINE_KIND_DISABLED,
    build_speech_pipeline,
)
from minimappr.recording_objects_retention import run_recording_objects_retention
from minimappr.storage.db import Storage


def _record(transcript_id: str, *, start_ns: int, zone_ids: tuple[str, ...], track_id: str | None, audio_path=None):
    tier = AttributionTier.TRACK_POSITION if track_id else AttributionTier.NODE_ONLY
    utterance = SpeechUtterance(
        utterance_id=f"utt-{transcript_id}",
        node_id="node-a",
        sensor_ids=("node-a:ch0", "node-a:ch1"),
        utterance_start_ns=start_ns,
        utterance_end_ns=start_ns + 1_000,
        clip_start_ns=start_ns - 300,
        clip_end_ns=start_ns + 1_300,
        peak_speech_probability=0.9,
    )
    return transcript_record_from_utterance(
        transcript_id=transcript_id,
        utterance=utterance,
        attribution=TrackAttribution(tier=tier, track_id=track_id, zone_ids=zone_ids, position_m=None),
        extraction_method=SpeechExtractionMethod.CLEAREST_CHANNEL,
        stt_result=SpeechToTextResult(
            text=f"hello {transcript_id}",
            confidence=0.8,
            language="en",
            engine="moonshine",
            word_timings=(WordTiming("hello", start_ns, start_ns + 400, 0.9),) if track_id else None,
        ),
        conversation_id="conv-1" if track_id else None,
        audio_path=audio_path,
        created_ns=start_ns,
    )


def test_defaults_and_vocabulary() -> None:
    settings = Settings()
    assert settings.stt_enabled is False
    config = settings.speech_config()
    assert config.enabled is False and config.audio_retention_enabled is False
    assert (config.capture_policy.bearing_range_m, config.capture_policy.bearing_half_angle_deg) == (10.0, 20.0)
    assert SPEECH_EXTRACTION_METHODS == {method.value for method in SpeechExtractionMethod}
    assert CapturePolicyDecision(CapturePolicyAction.CAPTURE, (), "no zone").capture


def test_zone_lists_keep_case() -> None:
    config = Settings(speech_capture_deny_zone_ids="Office-1, cafe").speech_config()
    assert config.capture_policy.deny_zone_ids == frozenset({"Office-1", "cafe"})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("speech_capture_policy", "everything"),
        ("speech_extraction_method", "neural"),
        ("stt_engine", "whisper"),
        ("speech_vad_threshold", 0.0),
        ("speech_vad_max_utterance_ms", 10.0),
        ("speech_capture_bearing_range_m", 0.0),
        ("speech_capture_bearing_range_m", 100.1),
        ("speech_capture_bearing_range_m", float("nan")),
        ("speech_capture_bearing_half_angle_deg", 0.0),
        ("speech_capture_bearing_half_angle_deg", 90.1),
        ("speech_capture_bearing_half_angle_deg", float("nan")),
        ("speech_capture_direction_settle_seconds", -0.1),
        ("speech_capture_direction_settle_seconds", 10.1),
        ("speech_capture_direction_settle_seconds", float("nan")),
    ],
)
def test_invalid_values_rejected(key, value) -> None:
    with pytest.raises(ValueError, match=key):
        Settings(**{key: value})


def test_transcript_record_columns_query_and_cursor(tmp_path) -> None:
    async def _run():
        storage = Storage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            await storage.insert_transcript_record(_record("t1", start_ns=1_000, zone_ids=("lobby",), track_id="trk-1"))
            await storage.insert_transcript_record(_record("t2", start_ns=2_000, zone_ids=("lobby", "till"), track_id=None))
            await storage.insert_transcript_record(_record("t3", start_ns=3_000, zone_ids=("till",), track_id="trk-1"))
            first = await storage.query_transcripts(TranscriptQuery(limit=2))
            second = await storage.query_transcripts(TranscriptQuery(limit=2, cursor=first.next_cursor))
            lobby = await storage.query_transcripts(TranscriptQuery(zone_id="lobby"))
            track = await storage.query_transcripts(TranscriptQuery(track_id="trk-1", start_ns=2_500))
            node_only = await storage.query_transcripts(TranscriptQuery(attribution_tier=AttributionTier.NODE_ONLY))
            row = await storage.get_transcript("t1")
            return first, second, lobby, track, node_only, row
        finally:
            await storage.close()

    first, second, lobby, track, node_only, row = asyncio.run(_run())
    assert [r["id"] for r in first.rows] == ["t1", "t2"] and first.next_cursor is not None
    assert [r["id"] for r in second.rows] == ["t3"] and second.next_cursor is None
    assert [r["id"] for r in lobby.rows] == ["t1", "t2"]
    assert [r["id"] for r in track.rows] == ["t3"]
    assert [r["id"] for r in node_only.rows] == ["t2"]
    assert row["attribution_tier"] == "track_position" and row["track_id"] == "trk-1"
    assert json.loads(row["zone_ids_json"]) == ["lobby"]
    assert row["utterance_start_ns"] == 1_000 and row["start_ns"] == 700
    assert json.loads(row["word_timings_json"])[0]["word"] == "hello"
    assert row["stt_engine"] == "moonshine" and row["extraction_method"] == "clearest_channel"


def test_invalid_cursor_is_rejected(tmp_path) -> None:
    async def _run():
        storage = Storage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            await storage.query_transcripts(TranscriptQuery(cursor="not-a-cursor"))
        finally:
            await storage.close()

    with pytest.raises(ValueError, match="cursor"):
        asyncio.run(_run())


@pytest.mark.parametrize("retention_enabled", [False, True])
def test_speech_audio_retention(tmp_path, retention_enabled) -> None:
    old_audio = tmp_path / "old.wav"
    new_audio = tmp_path / "new.wav"
    old_audio.write_bytes(b"x")
    new_audio.write_bytes(b"x")
    now_ns = 10 * 86_400 * 1_000_000_000
    settings = Settings(speech_audio_retention_enabled=retention_enabled, speech_audio_retention_seconds=86_400.0)

    async def _run():
        storage = Storage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            await storage.insert_transcript_record(
                _record("old", start_ns=1, zone_ids=(), track_id=None, audio_path=str(old_audio))
            )
            await storage.insert_transcript_record(
                _record("new", start_ns=now_ns - 1, zone_ids=(), track_id=None, audio_path=str(new_audio))
            )
            dry_run_summary = await run_recording_objects_retention(
                settings=settings, storage=storage, now_ns=now_ns, dry_run=True
            )
            summary = await run_recording_objects_retention(
                settings=settings, storage=storage, now_ns=now_ns, dry_run=False
            )
            assert dry_run_summary["speech_audio_files_deleted"] == summary["speech_audio_files_deleted"]
            return summary, await storage.get_transcript("old"), await storage.get_transcript("new")
        finally:
            await storage.close()

    summary, old_row, new_row = asyncio.run(_run())
    assert old_row["text"] == "hello old" and old_row["audio_path"] is None and not old_audio.exists()
    if retention_enabled:
        assert summary["speech_audio_files_deleted"] == 1
        assert new_row["audio_path"] == str(new_audio) and new_audio.exists()
    else:
        assert summary["speech_audio_files_deleted"] == 2
        assert new_row["audio_path"] is None and not new_audio.exists()


def test_factory_builds_disabled_pipeline_by_default() -> None:
    disabled = build_speech_pipeline(SimpleNamespace(settings=Settings()))
    assert disabled.pipeline_kind == SPEECH_PIPELINE_KIND_DISABLED
    asyncio.run(disabled.maybe_trigger(node_id="n", sensor_id="n:ch0", event_time_ns=1, speech_confidence=0.9))
    # The enabled branch is covered by tests/test_speech_pipeline_factory.py.


def test_extracted_speech_audio_dtype_contract() -> None:
    from minimappr.core.speech_contracts import ExtractedSpeechAudio

    audio = ExtractedSpeechAudio(
        samples=np.zeros(16, dtype=np.float32), sample_rate_hz=16_000, start_ns=0, method=SpeechExtractionMethod.LCMV_BEAM
    )
    assert audio.samples.dtype == np.float32
