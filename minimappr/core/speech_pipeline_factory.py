"""Builds the speech pipeline ``FusionNode`` holds as ``speech_pipeline`` (C3 hook).

``stt_enabled`` off (default) -> :class:`DisabledSpeechPipeline`: nothing is
imported, no task, no model. On, with a live audio buffer (combined process
role) -> the VAD-scanner
:class:`~minimappr.core.speech_utterance_pipeline.SpeechUtterancePipeline`
with S1's segment scanner (built in the pipeline's async ``start()``) and S2's
STT engine (built lazily in the STT worker thread). On, but no live buffer ->
:class:`UnavailableSpeechPipeline` (``enabled=True, available=False``).

A missing Silero VAD model does not fail here or in FusionNode startup: the
pipeline reports ``scanner_state="error"`` / ``available=False`` in its status.
An unknown extraction method is a configuration error and raises
:class:`SpeechPipelineUnavailableError` at build time.

Attribution: S5's track-overlap attributor (``track_position | node_bearing |
node_only`` tiers); the steered beam extractors are registered here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from minimappr.core.speech_contracts import SpeechPipeline

if TYPE_CHECKING:
    from minimappr.core.fusion_node import FusionNode

SPEECH_PIPELINE_KIND_DISABLED = "disabled"
SPEECH_PIPELINE_KIND_UNAVAILABLE = "unavailable"
UNAVAILABLE_REASON_NO_LIVE_BUFFER = "no live audio buffer (speech needs process_role=combined)"


class SpeechPipelineUnavailableError(RuntimeError):
    """Speech is enabled but a required speech setting is unusable."""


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

    async def aclose(self) -> None:
        return None

    def status(self) -> dict[str, object]:
        return {"enabled": False, "pipeline_kind": self.pipeline_kind, "disabled_reason": self._disabled_reason}


class UnavailableSpeechPipeline(DisabledSpeechPipeline):
    """Speech is enabled but cannot run in this process; does nothing, says why."""

    pipeline_kind = SPEECH_PIPELINE_KIND_UNAVAILABLE

    def __init__(self, *, unavailable_reason: str) -> None:
        super().__init__(disabled_reason=unavailable_reason)

    def status(self) -> dict[str, object]:
        return {
            "enabled": True,
            "pipeline_kind": self.pipeline_kind,
            "available": False,
            "unavailable_reason": self._disabled_reason,
        }


def build_speech_pipeline(host: "FusionNode") -> SpeechPipeline:
    """Called once from ``FusionNode.__init__``; transcripts flow to ``host._on_transcript``."""
    settings = host.settings
    speech_config = settings.speech_config()
    if not speech_config.enabled:
        return DisabledSpeechPipeline()
    if not speech_config.vad.scanner_enabled:
        # The classifier-triggered capture path is gone; the scanner is the only source.
        return DisabledSpeechPipeline(disabled_reason="speech_vad_scanner_enabled=false")
    if getattr(host, "buffer", None) is None:
        return UnavailableSpeechPipeline(unavailable_reason=UNAVAILABLE_REASON_NO_LIVE_BUFFER)

    from minimappr.classifiers.speech_to_text_engines import build_speech_to_text_engine_from_config
    from minimappr.core.speech_extraction import (
        CachingSpeechExtractorResolver,
        PinnedBufferClipAudioFetcher,
        SpeechExtractionMethodUnavailableError,
        SpeechExtractorBuildContext,
    )
    from minimappr.core.speech_beam_extractors import register_speech_beam_extractors_for_host
    from minimappr.core.speech_track_attribution import build_track_overlap_speech_attributor
    from minimappr.core.speech_segment_scanner import create_speech_segment_scanner, node_sensor_ids_from_registry
    from minimappr.core.speech_utterance_pipeline import SpeechUtterancePipeline

    register_speech_beam_extractors_for_host(host)
    extractor_resolver = CachingSpeechExtractorResolver(
        SpeechExtractorBuildContext(audio_fetcher=PinnedBufferClipAudioFetcher(host.buffer))
    )
    try:
        extractor_resolver.resolve(speech_config.extraction_method)
    except SpeechExtractionMethodUnavailableError as exc:
        raise SpeechPipelineUnavailableError(str(exc)) from exc

    async def create_scanner(sink):
        return await create_speech_segment_scanner(
            buffer=host.buffer,
            node_sensor_ids_provider=node_sensor_ids_from_registry(host.registry),
            vad_config_provider=lambda: settings.speech_config().vad,
            sink=sink,
        )

    pipeline = SpeechUtterancePipeline(
        speech_config_provider=settings.speech_config,
        attributor=build_track_overlap_speech_attributor(host),
        extractor_resolver=extractor_resolver,
        stt_engine_factory=lambda: build_speech_to_text_engine_from_config(speech_config),
        storage=host.storage,
        buffer=host.buffer,
        scanner_factory=create_scanner,
    )
    pipeline.add_consumer(host._on_transcript)
    pipeline.add_barred_speech_listener(host.alert_evidence.on_speech_barred)
    return pipeline
