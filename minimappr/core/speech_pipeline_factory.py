"""Builds the speech pipeline ``FusionNode`` holds as ``speech_pipeline`` (C3 hook).

``stt_enabled`` off (default) -> :class:`DisabledSpeechPipeline`: nothing is
imported, no task, no model. On -> the VAD-scanner
:class:`~minimappr.core.speech_utterance_pipeline.SpeechUtterancePipeline`, with
S1's segment scanner and S2's STT engine. Those modules are imported only on
this branch; if they are missing, enabling speech raises
:class:`SpeechPipelineUnavailableError` instead of starting a pipeline that can
never transcribe.

Attribution is the explicit ``node_only`` tier until S5's track attributor lands.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from minimappr.core.speech_contracts import SpeechPipeline

if TYPE_CHECKING:
    from minimappr.core.fusion_node import FusionNode

SPEECH_PIPELINE_KIND_DISABLED = "disabled"


class SpeechPipelineUnavailableError(RuntimeError):
    """Speech is enabled but a required speech module or setting is unusable."""


class DisabledSpeechPipeline:
    pipeline_kind = SPEECH_PIPELINE_KIND_DISABLED

    def __init__(self, *, disabled_reason: str = "stt_enabled=false") -> None:
        self._disabled_reason = disabled_reason

    async def start(self) -> None:
        return None

    async def maybe_trigger(self, *, node_id: str, sensor_id: str, event_time_ns: int, speech_confidence: float) -> None:
        return None

    def close(self) -> None:
        return None

    def status(self) -> dict[str, object]:
        return {"enabled": False, "pipeline_kind": self.pipeline_kind, "disabled_reason": self._disabled_reason}


def _import_speech_segment_scanner_builder():
    try:
        from minimappr.core.speech_segment_scanner import build_speech_segment_scanner
    except ImportError as exc:
        raise SpeechPipelineUnavailableError(
            "stt_enabled=true needs the VAD segment scanner (minimappr/core/speech_segment_scanner.py "
            f"build_speech_segment_scanner): {exc}"
        ) from exc
    return build_speech_segment_scanner


def _import_speech_to_text_engine_builder():
    try:
        from minimappr.classifiers.speech_to_text_engines import build_speech_to_text_engine
    except ImportError as exc:
        raise SpeechPipelineUnavailableError(
            "stt_enabled=true needs the STT engine registry (minimappr/classifiers/speech_to_text_engines.py "
            f"build_speech_to_text_engine): {exc}"
        ) from exc
    return build_speech_to_text_engine


def build_speech_pipeline(host: "FusionNode") -> SpeechPipeline:
    """Called once from ``FusionNode.__init__``; transcripts flow to ``host._on_transcript``."""
    settings = host.settings
    speech_config = settings.speech_config()
    if not speech_config.enabled:
        return DisabledSpeechPipeline()
    if not speech_config.vad.scanner_enabled:
        # The classifier-triggered capture path is gone; the scanner is the only source.
        return DisabledSpeechPipeline(disabled_reason="speech_vad_scanner_enabled=false")

    from minimappr.core.speech_extraction import (
        CachingSpeechExtractorResolver,
        PinnedBufferClipAudioFetcher,
        SpeechExtractionMethodUnavailableError,
        SpeechExtractorBuildContext,
    )
    from minimappr.core.speech_node_only_attribution import NodeOnlySpeechTrackAttributor
    from minimappr.core.speech_utterance_pipeline import SpeechUtterancePipeline

    build_speech_segment_scanner = _import_speech_segment_scanner_builder()
    build_speech_to_text_engine = _import_speech_to_text_engine_builder()

    extractor_resolver = CachingSpeechExtractorResolver(
        SpeechExtractorBuildContext(audio_fetcher=PinnedBufferClipAudioFetcher(host.buffer))
    )
    try:
        extractor_resolver.resolve(speech_config.extraction_method)
    except SpeechExtractionMethodUnavailableError as exc:
        raise SpeechPipelineUnavailableError(str(exc)) from exc

    pipeline = SpeechUtterancePipeline(
        speech_config_provider=settings.speech_config,
        attributor=NodeOnlySpeechTrackAttributor(
            registry=host.registry,
            coordinate_frame_getter=lambda: host.coordinate_frame,
            zone_matcher=host.zone_matcher,
        ),
        extractor_resolver=extractor_resolver,
        stt_engine_factory=lambda: build_speech_to_text_engine(speech_config),
        storage=host.storage,
        buffer=host.buffer,
        scanner_factory=lambda on_utterance: build_speech_segment_scanner(
            settings=settings, buffer=host.buffer, registry=host.registry, on_utterance=on_utterance
        ),
    )
    pipeline.add_consumer(host._on_transcript)
    return pipeline
