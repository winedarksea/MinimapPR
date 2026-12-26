"""S3 utterance pipeline acceptance: deny zone -> no STT/row/file; retention off ->
text-only row; retention on -> file + audio_path; queue overflow counted."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core.speech_contracts import AttributionTier
from minimappr.core.speech_extraction import (
    CachingSpeechExtractorResolver,
    PinnedBufferClipAudioFetcher,
    SpeechExtractorBuildContext,
)
from minimappr.core.speech_utterance_pipeline import SpeechUtterancePipeline, SpeechUtterancePipelineConfig
from minimappr.storage.db import Storage
from tests.speech_pipeline_test_helpers import (
    StubPinnedBuffer,
    StubSpeechToTextEngine,
    make_node_only_attribution,
    make_utterance,
)


class _FixedZoneAttributor:
    def __init__(self, zone_ids: tuple[str, ...] = ()) -> None:
        self.zone_ids = zone_ids

    async def attribute(self, utterance):
        return make_node_only_attribution(self.zone_ids)


@pytest.fixture
async def storage(tmp_path: Path):
    store = Storage(tmp_path / "speech.db")
    await store.initialize()
    yield store
    await store.close()


def _pipeline(
    *,
    tmp_path: Path,
    storage,
    zone_ids=(),
    settings_overrides=None,
    queue_capacity: int = 16,
    engine: StubSpeechToTextEngine | None = None,
):
    settings = Settings(speech_audio_dir=tmp_path / "speech_audio", **{"stt_enabled": True, **(settings_overrides or {})})
    buffer = StubPinnedBuffer({"node-a:ch0": 0.2, "node-a:ch1": 0.05})
    engine = engine or StubSpeechToTextEngine()
    consumed: list = []

    async def _consumer(record) -> None:
        consumed.append(record)

    pipeline = SpeechUtterancePipeline(
        speech_config_provider=settings.speech_config,
        attributor=_FixedZoneAttributor(zone_ids),
        extractor_resolver=CachingSpeechExtractorResolver(
            SpeechExtractorBuildContext(audio_fetcher=PinnedBufferClipAudioFetcher(buffer))
        ),
        stt_engine_factory=lambda: engine,
        storage=storage,
        buffer=buffer,
        config=SpeechUtterancePipelineConfig(utterance_queue_capacity=queue_capacity),
    )
    pipeline.add_consumer(_consumer)
    return pipeline, buffer, engine, consumed, settings


def _audio_files(settings) -> list[Path]:
    return sorted(Path(settings.speech_audio_dir).glob("*")) if Path(settings.speech_audio_dir).exists() else []


async def test_deny_zone_makes_no_stt_call_row_or_file(tmp_path, storage) -> None:
    pipeline, buffer, engine, consumed, settings = _pipeline(
        tmp_path=tmp_path,
        storage=storage,
        zone_ids=("restroom",),
        settings_overrides={"speech_capture_deny_zone_ids": "restroom", "speech_audio_retention_enabled": True},
    )
    utterance = make_utterance()

    assert await pipeline.process_utterance(utterance) is None

    assert engine.calls == [] and buffer.extract_calls == []
    assert await storage.list_transcripts(since_ns=0, limit=10) == []
    assert _audio_files(settings) == [] and consumed == []
    assert buffer.unpinned == [utterance.buffer_pin_id]
    assert pipeline.counters()["policy_skip_deny_zone"] == 1


async def test_listeners_hear_of_barred_speech_only(tmp_path, storage) -> None:
    barred: list = []

    async def broken_listener(_utterance) -> None:
        raise RuntimeError("listener bug")

    async def listener(utterance) -> None:
        barred.append(utterance.utterance_id)

    for zone_ids in (("aisle-3",), ("restroom",)):
        pipeline, *_ = _pipeline(
            tmp_path=tmp_path,
            storage=storage,
            zone_ids=zone_ids,
            settings_overrides={"speech_capture_deny_zone_ids": "restroom", "speech_audio_retention_enabled": True},
        )
        pipeline.add_barred_speech_listener(broken_listener)
        pipeline.add_barred_speech_listener(listener)
        await pipeline.process_utterance(make_utterance(f"utt-{zone_ids[0]}"))
    assert barred == ["utt-restroom"]


async def test_listeners_hear_of_speech_barred_during_transcription(tmp_path, storage) -> None:
    barred: list = []

    async def listener(utterance) -> None:
        barred.append(utterance.utterance_id)

    pipeline, *_ = _pipeline(
        tmp_path=tmp_path,
        storage=storage,
        settings_overrides={"speech_capture_deny_zone_ids": "restroom", "speech_audio_retention_enabled": True},
    )
    pipeline.add_barred_speech_listener(listener)
    transcribe = pipeline._transcribe

    async def talker_enters_the_zone(*args):
        pipeline._attributor.zone_ids = ("restroom",)
        return await transcribe(*args)

    pipeline._transcribe = talker_enters_the_zone
    assert await pipeline.process_utterance(make_utterance("utt-late")) is None
    assert barred == ["utt-late"]


async def test_text_only_bars_the_audio_of_all_speech_also_of_dropped_utterances(tmp_path, storage) -> None:
    barred: list = []

    async def listener(utterance) -> None:
        barred.append(utterance.utterance_id)

    pipeline, _buffer, _engine, _consumed, settings = _pipeline(tmp_path=tmp_path, storage=storage, queue_capacity=1)
    pipeline.add_barred_speech_listener(listener)
    assert await pipeline.process_utterance(make_utterance("utt-heard")) is not None  # its text is kept
    assert barred == ["utt-heard"]
    for name in ("utt-dropped", "utt-queued"):
        pipeline.submit_utterance(make_utterance(name))
    await asyncio.sleep(0.05)
    assert barred == ["utt-heard", "utt-dropped"]
    settings.speech_audio_retention_enabled = True
    await pipeline.process_utterance(make_utterance("utt-audio-kept"))
    settings.speech_audio_retention_enabled, settings.stt_enabled = False, False
    await pipeline.process_utterance(make_utterance("utt-speech-off"))
    assert barred == ["utt-heard", "utt-dropped"]
    pipeline.close()


async def test_retention_off_stores_text_only_row(tmp_path, storage) -> None:
    pipeline, buffer, engine, consumed, settings = _pipeline(tmp_path=tmp_path, storage=storage, zone_ids=("aisle-3",))
    utterance = make_utterance()

    transcript_id = await pipeline.process_utterance(utterance)

    row = await storage.get_transcript(transcript_id)
    assert row["text"] == "help me please" and row["audio_path"] is None
    assert row["attribution_tier"] == AttributionTier.NODE_ONLY.value and row["track_id"] is None
    assert json.loads(row["zone_ids_json"]) == ["aisle-3"]
    assert row["extraction_method"] == "clearest_channel" and row["stt_engine"] == "stub_stt"
    assert row["utterance_start_ns"] == utterance.utterance_start_ns and row["start_ns"] == utterance.clip_start_ns
    assert row["sensor_id"] == "node-a:ch0" and row["language"] == "en"
    assert _audio_files(settings) == []
    assert len(engine.calls) == 1 and engine.calls[0][2] == "en"
    assert [record.id for record in consumed] == [transcript_id]
    assert buffer.unpinned == [utterance.buffer_pin_id]


async def test_retention_on_writes_file_and_sets_audio_path(tmp_path, storage) -> None:
    pipeline, _buffer, _engine, consumed, settings = _pipeline(
        tmp_path=tmp_path, storage=storage, settings_overrides={"speech_audio_retention_enabled": True}
    )
    transcript_id = await pipeline.process_utterance(make_utterance())

    row = await storage.get_transcript(transcript_id)
    files = _audio_files(settings)
    assert len(files) == 1 and row["audio_path"] == str(files[0])
    assert files[0].name == f"{transcript_id}.wav" and files[0].stat().st_size > 44
    assert consumed[0].audio_path == str(files[0])
    assert pipeline.counters()["audio_files_written"] == 1


async def test_queue_overflow_drops_oldest_counts_and_releases_pin(tmp_path, storage) -> None:
    pipeline, buffer, engine, _consumed, _settings = _pipeline(tmp_path=tmp_path, storage=storage, queue_capacity=2)
    utterances = [make_utterance(f"utt-{index}", buffer_pin_id=f"pin-{index}") for index in range(5)]

    for utterance in utterances:  # workers not started: everything queues
        pipeline.submit_utterance(utterance)

    counters = pipeline.counters()
    assert counters["utterances_received"] == 5 and counters["utterances_dropped_queue_full"] == 3
    assert buffer.unpinned == ["pin-0", "pin-1", "pin-2"]
    assert pipeline.status()["queue_depth"] == 2

    await pipeline.start()
    for _ in range(200):
        if pipeline.counters().get("transcripts_stored", 0) == 2:
            break
        await asyncio.sleep(0.01)
    pipeline.close()
    assert pipeline.counters()["transcripts_stored"] == 2
    assert len(engine.calls) == 2
    assert sorted(buffer.unpinned) == ["pin-0", "pin-1", "pin-2", "pin-3", "pin-4"]


async def test_empty_stt_text_and_failures_make_no_row(tmp_path, storage) -> None:
    pipeline, _buffer, _engine, consumed, _settings = _pipeline(
        tmp_path=tmp_path, storage=storage, engine=StubSpeechToTextEngine(text="   ")
    )
    assert await pipeline.process_utterance(make_utterance()) is None
    assert pipeline.counters()["stt_empty_text"] == 1 and consumed == []

    def _broken_factory():
        raise RuntimeError("model missing")

    pipeline._stt_engine_factory = _broken_factory  # noqa: SLF001 — exercise the lazy-build failure path
    pipeline._stt_engine = None  # noqa: SLF001
    assert await pipeline.process_utterance(make_utterance()) is None
    assert await pipeline.process_utterance(make_utterance()) is None
    assert pipeline.counters()["stt_failures"] == 2
    assert "model missing" in pipeline.status()["stt_engine_error"]
    assert await storage.list_transcripts(since_ns=0, limit=10) == []


async def test_unregistered_extraction_method_is_counted_not_substituted(tmp_path, storage, monkeypatch) -> None:
    from minimappr.core import speech_extraction
    from minimappr.core.speech_contracts import SpeechExtractionMethod

    # The registry is process-global (the factory registers the beam methods);
    # a copy without lcmv_beam keeps this test independent of test order.
    builders = dict(speech_extraction._SPEECH_EXTRACTOR_BUILDERS)
    builders.pop(SpeechExtractionMethod.LCMV_BEAM, None)
    monkeypatch.setattr(speech_extraction, "_SPEECH_EXTRACTOR_BUILDERS", builders)
    pipeline, buffer, engine, _consumed, _settings = _pipeline(
        tmp_path=tmp_path, storage=storage, settings_overrides={"speech_extraction_method": "lcmv_beam"}
    )
    utterance = make_utterance()
    assert await pipeline.process_utterance(utterance) is None
    assert pipeline.counters()["extraction_failures"] == 1 and engine.calls == []
    assert buffer.unpinned == [utterance.buffer_pin_id]


async def test_classifier_triggers_are_ignored_and_counted(tmp_path, storage) -> None:
    pipeline, *_ = _pipeline(tmp_path=tmp_path, storage=storage)
    await pipeline.maybe_trigger(node_id="node-a", sensor_id="node-a:ch0", event_time_ns=1, speech_confidence=0.9)
    assert pipeline.counters()["classifier_triggers_ignored"] == 1
    assert pipeline.status()["pipeline_kind"] == "vad_utterance"


async def test_stt_result_violating_the_contract_is_an_stt_failure(tmp_path, storage) -> None:
    from minimappr.core.speech_contracts import SpeechToTextResult

    class _ZeroConfidenceEngine(StubSpeechToTextEngine):
        def transcribe(self, samples, sample_rate_hz, *, language):
            return SpeechToTextResult(text="hello", confidence=0.0, language=language, engine=self.engine_name)

    pipeline, _buffer, _engine, consumed, _settings = _pipeline(
        tmp_path=tmp_path, storage=storage, engine=_ZeroConfidenceEngine()
    )
    assert await pipeline.process_utterance(make_utterance()) is None
    counters = pipeline.counters()
    assert counters["stt_failures"] == 1 and counters["stt_contract_violations"] == 1 and consumed == []
    assert await storage.list_transcripts(since_ns=0, limit=10) == []


async def test_stt_disabled_at_runtime_stops_transcription_immediately(tmp_path, storage) -> None:
    pipeline, buffer, engine, consumed, settings = _pipeline(
        tmp_path=tmp_path, storage=storage, settings_overrides={"speech_audio_retention_enabled": True}
    )
    settings.stt_enabled = False  # operator PATCHes speech off while the pipeline runs
    processed = make_utterance()
    submitted = make_utterance()

    assert await pipeline.process_utterance_rows(processed) == ()
    pipeline.submit_utterance(submitted)

    assert engine.calls == [] and buffer.extract_calls == [] and consumed == []
    assert await storage.list_transcripts(since_ns=0, limit=10) == []
    assert _audio_files(settings) == []
    assert set(buffer.unpinned) == {processed.buffer_pin_id, submitted.buffer_pin_id}
    assert pipeline.counters()["utterances_dropped_speech_disabled"] == 2
    assert pipeline.status()["enabled"] is False
