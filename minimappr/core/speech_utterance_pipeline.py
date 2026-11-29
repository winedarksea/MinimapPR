"""VAD-scanner utterance pipeline (C3 ``SpeechPipeline``, kind ``vad_utterance``).

    scanner (S1, own task) --submit_utterance--> bounded queue (drop-oldest, counted)
      -> worker: attribute -> capture policy -> [skip: release pin, no STT/row/file]
         -> extract from the pinned buffer window (pin released right after)
         -> STT in a worker thread -> optional audio file (retention on only)
         -> TranscriptRecord -> Storage.insert_transcript_record -> consumers

Nothing here runs on the ingest path: the scanner polls the buffer on its own
schedule and hands finished utterances over through a non-blocking enqueue.
Per-utterance failures are counted by stage and logged; they never stop the
worker. Settings are read per utterance through ``speech_config_provider`` so
PATCHed policy / retention / extraction-method values apply without restart.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from minimappr.classifiers.speech_to_text_engines import checked_speech_to_text_result
from minimappr.core.speech_capture_policy import ZoneListSpeechCapturePolicy, decide_speech_audio_retention
from minimappr.core.speech_config import SpeechConfig
from minimappr.core.speech_contracts import (
    CapturePolicyDecision,
    ExtractedSpeechAudio,
    SpeechExtractor,
    SpeechToTextEngine,
    SpeechToTextResult,
    SpeechTrackAttributor,
    SpeechUtterance,
    TrackAttribution,
    TranscriptConsumer,
    transcript_record_from_utterance,
)
from minimappr.utils.audio import write_wav_mono

logger = logging.getLogger(__name__)

SPEECH_PIPELINE_KIND_VAD_UTTERANCE = "vad_utterance"
TRANSCRIPT_ID_PREFIX = "txt-"
NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class SpeechUtterancePipelineConfig:
    """``utterance_queue_capacity``: utterances waiting for STT; the oldest is
    dropped (and counted) beyond this, since a stale backlog is worth less than
    current speech. ``worker_count``: concurrent utterances in flight (each holds
    one STT thread; 1 keeps a single-threaded engine safe)."""

    utterance_queue_capacity: int = 16
    worker_count: int = 1

    def __post_init__(self) -> None:
        if self.utterance_queue_capacity < 1:
            raise ValueError("utterance_queue_capacity must be >= 1")
        if self.worker_count < 1:
            raise ValueError("worker_count must be >= 1")


class SpeechExtractorResolver(Protocol):
    def resolve(self, method_name: str) -> SpeechExtractor: ...


class SpeechSegmentScannerLifecycle(Protocol):
    """What the pipeline needs from S1's scanner: start/stop its polling task."""

    async def start(self) -> None: ...

    def close(self) -> None: ...


UtteranceSink = Callable[[SpeechUtterance], None]


class SpeechUtterancePipeline:
    pipeline_kind = SPEECH_PIPELINE_KIND_VAD_UTTERANCE

    def __init__(
        self,
        *,
        speech_config_provider: Callable[[], SpeechConfig],
        attributor: SpeechTrackAttributor,
        extractor_resolver: SpeechExtractorResolver,
        stt_engine_factory: Callable[[], SpeechToTextEngine],
        storage: Any,
        buffer: Any,
        scanner_factory: Callable[[UtteranceSink], SpeechSegmentScannerLifecycle] | None = None,
        config: SpeechUtterancePipelineConfig = SpeechUtterancePipelineConfig(),
        wall_clock_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        self._speech_config_provider = speech_config_provider
        self._attributor = attributor
        self._extractor_resolver = extractor_resolver
        self._stt_engine_factory = stt_engine_factory
        self._stt_engine: SpeechToTextEngine | None = None
        self._stt_engine_error: str | None = None
        self._storage = storage
        self._buffer = buffer
        self._config = config
        self._wall_clock_ns = wall_clock_ns
        self._consumers: list[TranscriptConsumer] = []
        self._pending_utterances: deque[SpeechUtterance] = deque()
        self._utterance_available = asyncio.Event()
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._counters: Counter[str] = Counter()
        self._closed = False
        # Built last: the scanner gets the bound enqueue method as its callback.
        self._scanner = scanner_factory(self.submit_utterance) if scanner_factory is not None else None

    # -- lifecycle -----------------------------------------------------------------

    def add_consumer(self, consumer: TranscriptConsumer) -> None:
        self._consumers.append(consumer)

    async def start(self) -> None:
        if self._worker_tasks:
            return
        self._closed = False
        self._worker_tasks = [
            asyncio.create_task(self._worker_loop(), name=f"speech-utterance-worker-{index}")
            for index in range(self._config.worker_count)
        ]
        if self._scanner is not None:
            await self._scanner.start()

    def close(self) -> None:
        self._closed = True
        if self._scanner is not None:
            self._scanner.close()
        for task in self._worker_tasks:
            task.cancel()
        self._worker_tasks = []
        while self._pending_utterances:
            self._release_pin(self._pending_utterances.popleft())

    async def maybe_trigger(self, *, node_id: str, sensor_id: str, event_time_ns: int, speech_confidence: float) -> None:
        # The VAD scanner finds speech itself; classifier triggers are only counted
        # so a routing config that still emits them is visible in status().
        self._counters["classifier_triggers_ignored"] += 1

    # -- intake --------------------------------------------------------------------

    def submit_utterance(self, utterance: SpeechUtterance) -> None:
        """Scanner callback: non-blocking; drops the oldest queued utterance when full."""
        if self._closed:
            self._counters["utterances_rejected_closed"] += 1
            self._release_pin(utterance)
            return
        self._counters["utterances_received"] += 1
        if len(self._pending_utterances) >= self._config.utterance_queue_capacity:
            dropped = self._pending_utterances.popleft()
            self._counters["utterances_dropped_queue_full"] += 1
            self._release_pin(dropped)
            logger.warning(
                "speech utterance queue full (%d); dropped oldest %s", self._config.utterance_queue_capacity, dropped.utterance_id
            )
        self._pending_utterances.append(utterance)
        self._utterance_available.set()

    async def on_utterance(self, utterance: SpeechUtterance) -> None:
        """Async form of :meth:`submit_utterance` for scanners with async callbacks."""
        self.submit_utterance(utterance)

    async def _worker_loop(self) -> None:
        while True:
            while not self._pending_utterances:
                self._utterance_available.clear()
                await self._utterance_available.wait()
            utterance = self._pending_utterances.popleft()
            try:
                await self.process_utterance(utterance)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — a stage bug must not kill the worker
                self._counters["utterances_failed_unexpected"] += 1
                logger.exception("speech utterance %s failed", utterance.utterance_id)

    # -- per utterance -------------------------------------------------------------

    async def process_utterance(self, utterance: SpeechUtterance) -> str | None:
        """Run one utterance end to end; returns the transcript id or None."""
        speech_config = self._speech_config_provider()
        try:
            attribution = await self._attribute(utterance)
            if attribution is None:
                return None
            decision = ZoneListSpeechCapturePolicy(speech_config.capture_policy).decide(attribution)
            if not decision.capture:
                self._record_skip(utterance, decision)
                return None
            extracted = await self._extract(utterance, attribution, speech_config)
        finally:
            # Extraction is the last reader of the pinned window.
            self._release_pin(utterance)
        if extracted is None:
            return None
        stt_result = await self._transcribe(utterance, extracted, speech_config)
        if stt_result is None:
            return None
        return await self._persist_and_publish(utterance, attribution, extracted, stt_result, speech_config)

    async def _attribute(self, utterance: SpeechUtterance) -> TrackAttribution | None:
        try:
            return await self._attributor.attribute(utterance)
        except Exception:  # noqa: BLE001
            self._counters["attribution_failures"] += 1
            logger.exception("speech attribution failed for %s", utterance.utterance_id)
            return None

    def _record_skip(self, utterance: SpeechUtterance, decision: CapturePolicyDecision) -> None:
        self._counters[f"policy_{decision.action.value}"] += 1
        logger.debug("speech utterance %s skipped: %s", utterance.utterance_id, decision.reason)

    async def _extract(
        self, utterance: SpeechUtterance, attribution: TrackAttribution, speech_config: SpeechConfig
    ) -> ExtractedSpeechAudio | None:
        try:
            extractor = self._extractor_resolver.resolve(speech_config.extraction_method)
            extracted = await extractor.extract(utterance, attribution)
        except Exception as exc:  # noqa: BLE001
            self._counters["extraction_failures"] += 1
            logger.warning("speech extraction failed for %s: %s", utterance.utterance_id, exc)
            return None
        if extracted.samples.size == 0:
            self._counters["extraction_empty"] += 1
            return None
        return extracted

    async def _transcribe(
        self, utterance: SpeechUtterance, extracted: ExtractedSpeechAudio, speech_config: SpeechConfig
    ) -> SpeechToTextResult | None:
        try:
            result = await asyncio.to_thread(self._transcribe_blocking, extracted, speech_config.stt_language)
        except Exception as exc:  # noqa: BLE001
            self._counters["stt_failures"] += 1
            logger.warning("speech-to-text failed for %s: %s", utterance.utterance_id, exc)
            return None
        self._counters["stt_calls"] += 1
        if not result.text.strip():
            self._counters["stt_empty_text"] += 1
            return None
        return result

    def _transcribe_blocking(self, extracted: ExtractedSpeechAudio, language: str) -> SpeechToTextResult:
        # Engine built lazily in the worker thread: model loading stays off the loop
        # and off FusionNode startup. A failed build is remembered and re-raised.
        if self._stt_engine is None:
            if self._stt_engine_error is not None:
                raise RuntimeError(f"speech-to-text engine unavailable: {self._stt_engine_error}")
            try:
                self._stt_engine = self._stt_engine_factory()
            except Exception as exc:
                self._stt_engine_error = f"{type(exc).__name__}: {exc}"
                raise
        result = self._stt_engine.transcribe(extracted.samples, extracted.sample_rate_hz, language=language)
        # Enforce the C3 result contract here, so a misbehaving engine is an
        # stt_failure rather than a malformed transcript row.
        clip_end_ns = extracted.start_ns + int(round(extracted.samples.size * NANOSECONDS_PER_SECOND / extracted.sample_rate_hz))
        return checked_speech_to_text_result(result, clip_start_ns=extracted.start_ns, clip_end_ns=clip_end_ns)

    async def _persist_and_publish(
        self,
        utterance: SpeechUtterance,
        attribution: TrackAttribution,
        extracted: ExtractedSpeechAudio,
        stt_result: SpeechToTextResult,
        speech_config: SpeechConfig,
    ) -> str | None:
        transcript_id = f"{TRANSCRIPT_ID_PREFIX}{uuid.uuid4().hex[:16]}"
        audio_path: str | None = None
        if decide_speech_audio_retention(audio_retention_enabled=speech_config.audio_retention_enabled).keep_audio:
            target = Path(speech_config.audio_dir) / f"{transcript_id}.wav"
            try:
                await asyncio.to_thread(write_wav_mono, target, extracted.samples, extracted.sample_rate_hz)
            except OSError as exc:
                # Text is still worth keeping; the row says no audio rather than pointing at nothing.
                self._counters["audio_write_failures"] += 1
                logger.warning("speech audio write failed for %s: %s", transcript_id, exc)
            else:
                audio_path = str(target)
                self._counters["audio_files_written"] += 1
        record = transcript_record_from_utterance(
            transcript_id=transcript_id,
            utterance=utterance,
            attribution=attribution,
            extraction_method=extracted.method,
            stt_result=stt_result,
            conversation_id=None,  # S5 conversation grouping
            audio_path=audio_path,
            created_ns=self._wall_clock_ns(),
        )
        try:
            await self._storage.insert_transcript_record(record)
        except Exception:  # noqa: BLE001
            self._counters["storage_failures"] += 1
            logger.exception("transcript insert failed for %s", transcript_id)
            if audio_path is not None:
                Path(audio_path).unlink(missing_ok=True)  # no orphan audio without a row
            return None
        self._counters["transcripts_stored"] += 1
        for consumer in self._consumers:
            try:
                await consumer(record)
            except Exception:  # noqa: BLE001 — one bad consumer must not drop the transcript
                self._counters["consumer_failures"] += 1
                logger.exception("transcript consumer failed for %s", transcript_id)
        return transcript_id

    def _release_pin(self, utterance: SpeechUtterance) -> None:
        if utterance.buffer_pin_id is not None:
            self._buffer.unpin(utterance.buffer_pin_id)

    # -- reporting -----------------------------------------------------------------

    def counters(self) -> dict[str, int]:
        return dict(self._counters)

    def status(self) -> dict[str, object]:
        speech_config = self._speech_config_provider()
        return {
            "enabled": True,
            "pipeline_kind": self.pipeline_kind,
            "extraction_method": speech_config.extraction_method,
            "stt_engine": speech_config.stt_engine,
            "audio_retention_enabled": speech_config.audio_retention_enabled,
            "queue_depth": len(self._pending_utterances),
            "queue_capacity": self._config.utterance_queue_capacity,
            "stt_engine_error": self._stt_engine_error,
            "scanner_attached": self._scanner is not None,
            "counters": self.counters(),
        }
