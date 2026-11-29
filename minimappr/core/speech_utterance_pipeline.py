"""VAD-scanner utterance pipeline (C3 ``SpeechPipeline``, kind ``vad_utterance``).

    scanner (S1, own task) --submit_utterance--> bounded queue (drop-oldest, counted)
      -> worker: attribute (one attribution per overlapping track, S5)
         -> per attribution: capture policy -> [skip: no STT/row/file for it]
         -> privacy: a skipped talker (incl. sub-threshold and non-speech-category
            overlaps) must be in every kept row's ``nulled_track_ids`` (only LCMV
            nulls), else the row is dropped too (counted)
         -> per captured attribution: extract from the pinned buffer window,
            steered at its track with the utterance's other tracks as
            interferers (pin released after the last extraction)
         -> per extraction: STT in a worker thread -> conversation id (S5)
            -> optional audio file (retention on only)
            -> TranscriptRecord -> Storage.insert_transcript_record -> consumers

Fan-out: two tracks overlapping one utterance give two rows (distinct ``track_id``,
zones, extraction); one track or none gives one row. ``attribute_all`` attributors
drive the fan-out; a plain C3 ``attribute`` is treated as a one-attribution set.

Nothing here runs on the ingest path: the scanner polls the buffer on its own
schedule and hands finished utterances over through a non-blocking enqueue.

Scanner lifecycle: the scanner is built inside :meth:`start` (its Silero model
loads in a worker thread). A build failure - typically
``SileroVadModelUnavailableError`` - does NOT propagate into FusionNode
startup: the pipeline enters ``scanner_state="error"``, reports
``available=False`` plus the error in :meth:`status`, and transcribes nothing
(no VAD-less fallback). :meth:`close` (sync) schedules the scanner's ``stop()``;
:meth:`aclose` (FusionNode.stop) awaits it and the cancelled workers. Per-utterance
failures are counted by stage and logged; they never stop the worker. Settings are
read per utterance, so PATCHed policy / retention / extraction values apply live.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol

from minimappr.classifiers.speech_to_text_engines import (
    SpeechToTextResultContractError,
    checked_speech_to_text_result,
)
from minimappr.core.speech_beam_extractors import SceneAwareSpeechExtractor, SpeechExtractionScene
from minimappr.core.speech_capture_policy import ZoneListSpeechCapturePolicy, decide_speech_audio_retention
from minimappr.core.speech_config import SpeechConfig
from minimappr.core.speech_conversation_grouping import ConversationRowKey, SpeechConversationGrouper
from minimappr.core.speech_contracts import (
    TRANSCRIPT_ID_PREFIX,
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
from minimappr.core.speech_track_attribution import SpeechTrackAttributionSet
from minimappr.utils.audio import write_wav_mono

logger = logging.getLogger(__name__)

SPEECH_PIPELINE_KIND_VAD_UTTERANCE = "vad_utterance"
NANOSECONDS_PER_SECOND = 1_000_000_000

SCANNER_STATE_NOT_ATTACHED = "not_attached"  # no scanner factory (tests / manual submit)
SCANNER_STATE_NOT_STARTED = "not_started"
SCANNER_STATE_RUNNING = "running"
SCANNER_STATE_ERROR = "error"  # scanner build failed (e.g. VAD model missing)
SCANNER_STATE_STOPPED = "stopped"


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
    """What the pipeline needs from S1's ``SpeechSegmentScanner``."""

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    def status(self) -> dict[str, object]: ...


AsyncUtteranceSink = Callable[[SpeechUtterance], Awaitable[None]]
# Called once from ``start()`` with the pipeline's async sink; may raise (model missing).
SpeechSegmentScannerFactory = Callable[[AsyncUtteranceSink], Awaitable[SpeechSegmentScannerLifecycle]]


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
        scanner_factory: SpeechSegmentScannerFactory | None = None,
        config: SpeechUtterancePipelineConfig = SpeechUtterancePipelineConfig(),
        wall_clock_ns: Callable[[], int] = time.time_ns,
        conversation_grouper: SpeechConversationGrouper | None = None,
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
        self._conversation_grouper = conversation_grouper or SpeechConversationGrouper(
            speech_config_provider=speech_config_provider
        )
        self._consumers: list[TranscriptConsumer] = []
        self._pending_utterances: deque[SpeechUtterance] = deque()
        self._utterance_available = asyncio.Event()
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._counters: Counter[str] = Counter()
        self._closed = False
        self._scanner_factory = scanner_factory
        self._scanner: SpeechSegmentScannerLifecycle | None = None
        self._scanner_state = SCANNER_STATE_NOT_STARTED if scanner_factory is not None else SCANNER_STATE_NOT_ATTACHED
        self._scanner_error: str | None = None
        self._scanner_stop_task: asyncio.Task[None] | None = None
        self._cancelled_worker_tasks: list[asyncio.Task[None]] = []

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
        await self._start_scanner()

    async def _start_scanner(self) -> None:
        if self._scanner_factory is None:
            return
        if self._scanner is None:
            try:
                self._scanner = await self._scanner_factory(self.on_utterance)
            except Exception as exc:  # noqa: BLE001 — reported in status, never crashes FusionNode startup
                self._scanner_state = SCANNER_STATE_ERROR
                self._scanner_error = f"{type(exc).__name__}: {exc}"
                logger.error("speech VAD scanner unavailable; no utterances will be transcribed: %s", self._scanner_error)
                return
        await self._scanner.start()
        self._scanner_state = SCANNER_STATE_RUNNING
        self._scanner_error = None

    def close(self) -> None:
        self._closed = True
        if self._scanner is not None and self._scanner_state == SCANNER_STATE_RUNNING:
            self._scanner_state = SCANNER_STATE_STOPPED
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                # No loop left: the scanner's polling task died with it; nothing to await.
                logger.warning("speech pipeline closed without a running loop; scanner stop skipped")
            else:
                self._scanner_stop_task = loop.create_task(self._scanner.stop(), name="speech-vad-scanner-stop")
        for task in self._worker_tasks:
            task.cancel()
        self._cancelled_worker_tasks.extend(self._worker_tasks)
        self._worker_tasks = []
        while self._pending_utterances:
            self._release_pin(self._pending_utterances.popleft())

    async def aclose(self) -> None:
        """:meth:`close`, then await the scanner stop (releases its buffer pins; a failure
        is counted, not raised) and the cancelled workers. An in-flight STT thread
        finishes there; its result is discarded."""
        self.close()
        stop_task, self._scanner_stop_task = self._scanner_stop_task, None
        workers, self._cancelled_worker_tasks = self._cancelled_worker_tasks, []
        try:
            if stop_task is not None:
                await stop_task
        except Exception:  # noqa: BLE001 - counted; shutdown of the caller must continue
            self._counters["scanner_stop_failures"] += 1
            logger.exception("speech VAD scanner stop failed during close")
        finally:
            await asyncio.gather(*workers, return_exceptions=True)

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
        if self._dropped_because_speech_disabled(utterance):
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
                await self.process_utterance_rows(utterance)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — a stage bug must not kill the worker
                self._counters["utterances_failed_unexpected"] += 1
                logger.exception("speech utterance %s failed", utterance.utterance_id)

    # -- per utterance -------------------------------------------------------------

    async def process_utterance(self, utterance: SpeechUtterance) -> str | None:
        """First transcript id of :meth:`process_utterance_rows` (single-row callers)."""
        transcript_ids = await self.process_utterance_rows(utterance)
        return transcript_ids[0] if transcript_ids else None

    async def process_utterance_rows(self, utterance: SpeechUtterance) -> tuple[str, ...]:
        """Run one utterance end to end; one transcript id per stored row."""
        speech_config = self._speech_config_provider()
        if self._dropped_because_speech_disabled(utterance):
            return ()
        extractions: list[tuple[TrackAttribution, ExtractedSpeechAudio]] = []
        try:
            attribution_set = await self._attribute(utterance)
            if attribution_set is None:
                return ()
            policy = ZoneListSpeechCapturePolicy(speech_config.capture_policy)
            captured: list[TrackAttribution] = []
            for attribution in attribution_set.attributions:
                decision = policy.decide(attribution)
                if decision.capture:
                    captured.append(attribution)
                else:
                    self._record_skip(utterance, decision)
            # A skipped talker is still audible in every other row's clip: its track id must
            # be nulled by that row's extraction (LCMV) or the row is dropped too (a no-track
            # node_only row nulls nothing). Row-less tracks the policy would skip count too: a
            # sub-threshold talker, or a non-speech-category track (maybe a mislabelled talker).
            skipped_rows = [attribution for attribution in attribution_set.attributions if attribution not in captured]
            row_less_skipped = []
            for key, row_less in (
                ("sub_threshold_talkers", attribution_set.sub_threshold_attributions),
                ("non_speech_interferers", attribution_set.non_speech_interferer_attributions),
            ):
                skipped = [item for item in row_less if not policy.decide(item).capture]
                if skipped:
                    self._counters[f"policy_skipped_{key}"] += len(skipped)
                row_less_skipped.extend(skipped)
            policy_skipped_track_ids = frozenset(
                item.track_id for item in (*skipped_rows, *row_less_skipped) if item.track_id is not None
            )
            if len(attribution_set.attributions) > 1:
                self._counters["utterances_fanned_out"] += 1
            all_tracks = (*attribution_set.attributions, *attribution_set.sub_threshold_attributions)
            all_tracks += attribution_set.non_speech_interferer_attributions
            for attribution in captured:
                scene = SpeechExtractionScene(
                    target=attribution,
                    interferers=tuple(other for other in all_tracks if other is not attribution),
                    activity_intervals_by_track_id=attribution_set.activity_intervals_by_track_id,
                    must_null_track_ids=policy_skipped_track_ids,
                )
                extracted = await self._extract(utterance, scene, speech_config)
                if extracted is None:
                    continue
                if not policy_skipped_track_ids.issubset(extracted.nulled_track_ids):
                    self._counters["rows_skipped_policy_skipped_talker_not_nulled"] += 1
                    unnulled = sorted(policy_skipped_track_ids - set(extracted.nulled_track_ids))
                    logger.debug(
                        "speech utterance %s row for track %s dropped: policy-skipped talkers %s not nulled by %s",
                        utterance.utterance_id, attribution.track_id, unnulled, extracted.method.value,
                    )
                    continue
                extractions.append((attribution, extracted))
        finally:
            # Extraction is the last reader of the pinned window.
            self._release_pin(utterance)
        transcript_ids = []
        for attribution, extracted in extractions:
            stt_result = await self._transcribe(utterance, extracted, speech_config)
            if stt_result is None:
                continue
            transcript_id = await self._persist_and_publish(utterance, attribution, extracted, stt_result, speech_config)
            if transcript_id is not None:
                transcript_ids.append(transcript_id)
        return tuple(transcript_ids)

    async def _attribute(self, utterance: SpeechUtterance) -> SpeechTrackAttributionSet | None:
        try:
            attribute_all = getattr(self._attributor, "attribute_all", None)
            if attribute_all is not None:
                return await attribute_all(utterance)
            attribution = await self._attributor.attribute(utterance)
            return SpeechTrackAttributionSet(utterance_id=utterance.utterance_id, attributions=(attribution,))
        except Exception:  # noqa: BLE001
            self._counters["attribution_failures"] += 1
            logger.exception("speech attribution failed for %s", utterance.utterance_id)
            return None

    def _record_skip(self, utterance: SpeechUtterance, decision: CapturePolicyDecision) -> None:
        self._counters[f"policy_{decision.action.value}"] += 1
        logger.debug("speech utterance %s skipped: %s", utterance.utterance_id, decision.reason)

    async def _extract(
        self, utterance: SpeechUtterance, scene: SpeechExtractionScene, speech_config: SpeechConfig
    ) -> ExtractedSpeechAudio | None:
        try:
            extractor = self._extractor_resolver.resolve(speech_config.extraction_method)
            if isinstance(extractor, SceneAwareSpeechExtractor):
                extracted = await extractor.extract_in_scene(utterance, scene)
            else:
                extracted = await extractor.extract(utterance, scene.target)
        except Exception as exc:  # noqa: BLE001
            self._counters["extraction_failures"] += 1
            self._counters[f"extraction_failures_{type(exc).__name__}"] += 1
            logger.warning(
                "speech extraction failed for %s (track %s): %s", utterance.utterance_id, scene.target.track_id, exc
            )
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
        except SpeechToTextResultContractError as exc:
            # A contract violation is an STT failure; the sub-counter says which kind.
            self._counters["stt_failures"] += 1
            self._counters["stt_contract_violations"] += 1
            logger.warning("speech-to-text result rejected for %s: %s", utterance.utterance_id, exc)
            return None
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
            conversation_id=self._conversation_grouper.assign(
                ConversationRowKey(
                    node_id=utterance.node_id,
                    track_id=attribution.track_id,
                    zone_ids=attribution.zone_ids,
                    utterance_start_ns=utterance.utterance_start_ns,
                    utterance_end_ns=utterance.utterance_end_ns,
                )
            ),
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

    def _dropped_because_speech_disabled(self, utterance: SpeechUtterance) -> bool:
        # stt_enabled PATCHed off must stop transcription at once (privacy), not at restart.
        if self._speech_config_provider().enabled:
            return False
        self._counters["utterances_dropped_speech_disabled"] += 1
        self._release_pin(utterance)
        return True

    def _release_pin(self, utterance: SpeechUtterance) -> None:
        if utterance.buffer_pin_id is not None:
            self._buffer.unpin(utterance.buffer_pin_id)

    # -- reporting -----------------------------------------------------------------

    def counters(self) -> dict[str, int]:
        return dict(self._counters)

    def status(self) -> dict[str, object]:
        speech_config = self._speech_config_provider()
        return {
            "enabled": speech_config.enabled,
            "pipeline_kind": self.pipeline_kind,
            "extraction_method": speech_config.extraction_method,
            "stt_engine": speech_config.stt_engine,
            "audio_retention_enabled": speech_config.audio_retention_enabled,
            "queue_depth": len(self._pending_utterances),
            "queue_capacity": self._config.utterance_queue_capacity,
            "stt_engine_error": self._stt_engine_error,
            # False only when the scanner failed to build: enabled but can never transcribe.
            "available": self._scanner_state != SCANNER_STATE_ERROR,
            "scanner_state": self._scanner_state,
            "scanner_error": self._scanner_error,
            "scanner": self._scanner.status() if self._scanner is not None else None,
            "open_conversations": self._conversation_grouper.open_conversation_count(),
            "attributor_stats": self._attributor.stats() if hasattr(self._attributor, "stats") else None,
            "counters": self.counters(),
        }
