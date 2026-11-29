"""Builds the speech pipeline ``FusionNode`` holds as ``speech_pipeline`` (C3 hook).

``stt_enabled`` off -> :class:`DisabledSpeechPipeline` (no task, no model).
On -> today the legacy YAMNet-triggered :class:`LegacyTriggeredSpeechPipeline`
around ``core/speech_capture.SpeechCaptureManager``. S3 replaces the enabled
branch with the VAD-scanner utterance pipeline (``core/speech_utterance_pipeline.py``)
and deletes ``speech_capture.py`` together with the legacy adapter; none of
that touches ``fusion_node.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from minimappr.core.speech_contracts import SpeechPipeline

if TYPE_CHECKING:
    from minimappr.core.fusion_node import FusionNode

SPEECH_PIPELINE_KIND_DISABLED = "disabled"
SPEECH_PIPELINE_KIND_LEGACY_TRIGGERED = "legacy_triggered"


class DisabledSpeechPipeline:
    pipeline_kind = SPEECH_PIPELINE_KIND_DISABLED

    async def start(self) -> None:
        return None

    async def maybe_trigger(self, *, node_id: str, sensor_id: str, event_time_ns: int, speech_confidence: float) -> None:
        return None

    def close(self) -> None:
        return None

    def status(self) -> dict[str, object]:
        return {"enabled": False, "pipeline_kind": self.pipeline_kind}


class LegacyTriggeredSpeechPipeline:
    """Classifier-triggered capture (one raw channel, no attribution). Removed by S3."""

    pipeline_kind = SPEECH_PIPELINE_KIND_LEGACY_TRIGGERED

    def __init__(self, capture_manager: Any) -> None:
        self._capture_manager = capture_manager

    async def start(self) -> None:
        return None

    async def maybe_trigger(self, *, node_id: str, sensor_id: str, event_time_ns: int, speech_confidence: float) -> None:
        await self._capture_manager.maybe_trigger(
            node_id=node_id, sensor_id=sensor_id, event_time_ns=event_time_ns, speech_confidence=speech_confidence
        )

    def close(self) -> None:
        self._capture_manager.close()

    def status(self) -> dict[str, object]:
        return {"enabled": True, "pipeline_kind": self.pipeline_kind}


def build_speech_pipeline(host: "FusionNode") -> SpeechPipeline:
    """Called once from ``FusionNode.__init__``; transcripts flow to ``host._on_transcript``."""
    if not host.settings.speech_config().enabled:
        return DisabledSpeechPipeline()
    from minimappr.core.speech_capture import SpeechCaptureManager

    capture_manager = SpeechCaptureManager(settings=host.settings, buffer=host.buffer, storage=host.storage)
    capture_manager.add_consumer(host._on_transcript)
    return LegacyTriggeredSpeechPipeline(capture_manager)
