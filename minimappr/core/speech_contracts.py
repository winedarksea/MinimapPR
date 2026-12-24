"""Speech contract (C3): the seams S1-S5 implement in their own modules.

Flow (S3 wires it in ``core/speech_utterance_pipeline.py``)::

    VadSegmenter (S1, scanner polls the live buffer in its own task)
      -> SpeechUtterance (audio-time bounds; buffer pinned at onset)
      -> SpeechTrackAttributor (S5) -> TrackAttribution (explicit tier)
      -> SpeechCapturePolicy (S3) -> CapturePolicyDecision (deny -> no STT, row or file)
      -> SpeechExtractor (S3/S5) -> ExtractedSpeechAudio (method recorded)
      -> SpeechToTextEngine (S2, in a worker thread) -> SpeechToTextResult
      -> TranscriptRecord (``models.TranscriptRecord``) -> Storage.insert_transcript_record
         -> consumers (FusionNode._on_transcript: live ``transcript`` event + transcript rules)

Times are packet-derived audio time in ns. ``utterance_*`` bounds are the
voiced span; ``clip_*`` bounds add the pre/post roll actually extracted.
No silent fallbacks: the attribution tier and extraction method used are
stored on every transcript row.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Awaitable, Callable, Protocol

import numpy as np
from numpy.typing import NDArray

from minimappr.core.speech_bearing_zone_evidence import SpeechBearingZoneEvidence
from minimappr.models import TranscriptRecord

# Transcript ids (and the retained audio file stem, ``<id>.wav``) start with this;
# the speech-audio orphan sweep deletes only files carrying it.
TRANSCRIPT_ID_PREFIX = "txt-"


class AttributionTier(StrEnum):
    # The utterance overlaps an active track with a position: zone from the track.
    TRACK_POSITION = "track_position"
    # No positioned track, but the node has a bearing for it: zone ids are the node's, and
    # ``bearing_zone_evidence`` says which zones the talker could be in.
    NODE_BEARING = "node_bearing"
    # Only the node is known: zone from the node position.
    NODE_ONLY = "node_only"


class SpeechExtractionMethod(StrEnum):
    CLEAREST_CHANNEL = "clearest_channel"
    DELAY_AND_SUM_BEAM = "delay_and_sum_beam"
    LCMV_BEAM = "lcmv_beam"


class CapturePolicyAction(StrEnum):
    CAPTURE = "capture"
    SKIP_DENY_ZONE = "skip_deny_zone"
    SKIP_NOT_IN_ALLOW_ZONE = "skip_not_in_allow_zone"
    SKIP_UNZONED = "skip_unzoned"
    # Only the talker's direction is known (``SpeechBearingZoneEvidence``):
    # it could be in a deny zone,
    SKIP_BEARING_TOUCHES_DENY_ZONE = "skip_bearing_touches_deny_zone"
    # it could be outside the allow zones,
    SKIP_BEARING_NOT_INSIDE_ALLOW_ZONES = "skip_bearing_not_inside_allow_zones"
    # or the node's position is unknown, so it could be anywhere.
    SKIP_BEARING_UNPLACED = "skip_bearing_unplaced"
    # Not even the talker's direction is known, so anywhere around the node counts:
    # a deny zone is within the bearing range,
    SKIP_UNKNOWN_DIRECTION_NEAR_DENY_ZONE = "skip_unknown_direction_near_deny_zone"
    # or the allow zones do not cover all of it.
    SKIP_UNKNOWN_DIRECTION_NOT_INSIDE_ALLOW_ZONES = "skip_unknown_direction_not_inside_allow_zones"


@dataclass(frozen=True, slots=True)
class VadSegment:
    """One voiced run found by the segmenter for one node."""

    start_ns: int
    end_ns: int
    peak_speech_probability: float


@dataclass(frozen=True, slots=True)
class SpeechUtterance:
    utterance_id: str
    node_id: str
    sensor_ids: tuple[str, ...]
    utterance_start_ns: int
    utterance_end_ns: int
    clip_start_ns: int
    clip_end_ns: int
    peak_speech_probability: float
    # ``MultiSensorBuffer.pin`` key held from onset until extraction completes.
    buffer_pin_id: str | None = None


@dataclass(frozen=True, slots=True)
class TrackAttribution:
    tier: AttributionTier
    track_id: str | None
    zone_ids: tuple[str, ...]
    # Site ENU position used for the zone test (track position or node position).
    position_m: tuple[float, float, float] | None
    # Node-local bearing for ``node_bearing`` (and beam steering), degrees.
    bearing_azimuth_deg: float | None = None
    bearing_elevation_deg: float | None = None
    # Share of the utterance the attributed track was active for.
    overlap_fraction: float | None = None
    # Where a possible talker whose range was not measured could be. Can only add capture-policy skips.
    bearing_zone_evidence: SpeechBearingZoneEvidence | None = None


@dataclass(frozen=True, slots=True)
class CapturePolicyDecision:
    action: CapturePolicyAction
    matched_zone_ids: tuple[str, ...]
    reason: str

    @property
    def capture(self) -> bool:
        return self.action is CapturePolicyAction.CAPTURE


@dataclass(frozen=True, slots=True, eq=False)
class ExtractedSpeechAudio:
    samples: NDArray[np.float32]
    sample_rate_hz: int
    start_ns: int
    method: SpeechExtractionMethod
    notes: tuple[str, ...] = ()
    # Track ids this extraction nulled in every output frame (LCMV); () for methods
    # that null nothing. The pipeline only stores a row when every policy-skipped talker
    # overlapping the utterance is in here (privacy, see speech_utterance_pipeline).
    nulled_track_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WordTiming:
    word: str
    start_ns: int
    end_ns: int
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class SpeechToTextResult:
    text: str
    # In (0, 1]; engines without a native score derive one and say how in their docs.
    confidence: float
    language: str
    engine: str
    # None when the engine cannot time words (never fabricated).
    word_timings: tuple[WordTiming, ...] | None = None


class VadSegmenter(Protocol):
    """Streaming VAD per node (S1). ``feed`` is CPU work: call it off the event loop."""

    def feed(
        self, *, node_id: str, samples: NDArray[np.float32], sample_rate_hz: int, window_start_ns: int
    ) -> tuple[VadSegment, ...]:
        """Consume contiguous audio; return segments that closed within it."""

    def open_segment_start_ns(self, node_id: str) -> int | None:
        """Onset of a voiced run still open (to pin the buffer at onset)."""

    def reset(self, node_id: str) -> None: ...


class SpeechTrackAttributor(Protocol):
    async def attribute(self, utterance: SpeechUtterance) -> TrackAttribution: ...


class SpeechCapturePolicy(Protocol):
    def decide(self, attribution: TrackAttribution) -> CapturePolicyDecision: ...


class SpeechExtractor(Protocol):
    method: SpeechExtractionMethod

    async def extract(self, utterance: SpeechUtterance, attribution: TrackAttribution) -> ExtractedSpeechAudio: ...


class SpeechToTextEngine(Protocol):
    engine_name: str

    def transcribe(self, samples: NDArray[np.float32], sample_rate_hz: int, *, language: str) -> SpeechToTextResult:
        """Blocking; callers run it in a worker thread."""


TranscriptConsumer = Callable[[TranscriptRecord], Awaitable[None]]


class SpeechPipeline(Protocol):
    """What ``FusionNode`` holds (``fusion_node.speech_pipeline``); built by
    ``core/speech_pipeline_factory.build_speech_pipeline``."""

    pipeline_kind: str

    async def start(self) -> None: ...

    async def maybe_trigger(self, *, node_id: str, sensor_id: str, event_time_ns: int, speech_confidence: float) -> None:
        """Classifier-trigger seam (routing ``speech_capture`` action); scanner pipelines may ignore it."""

    def close(self) -> None: ...

    async def aclose(self) -> None:
        """``close()`` plus awaiting every task it stopped (scanner, workers); preferred at shutdown."""

    def status(self) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class TranscriptQuery:
    """Filters for ``Storage.query_transcripts``; time bounds are utterance audio time."""

    start_ns: int | None = None
    end_ns: int | None = None
    zone_id: str | None = None
    track_id: str | None = None
    conversation_id: str | None = None
    node_id: str | None = None
    attribution_tier: AttributionTier | None = None
    # Opaque cursor from the previous page's ``next_cursor``.
    cursor: str | None = None
    limit: int = 200


@dataclass(frozen=True, slots=True)
class TranscriptPage:
    rows: tuple[dict, ...]
    # None when this page is the last.
    next_cursor: str | None


def transcript_record_from_utterance(
    *,
    transcript_id: str,
    utterance: SpeechUtterance,
    attribution: TrackAttribution,
    extraction_method: SpeechExtractionMethod,
    stt_result: SpeechToTextResult,
    conversation_id: str | None,
    audio_path: str | None,
    created_ns: int,
) -> TranscriptRecord:
    return TranscriptRecord(
        id=transcript_id,
        node_id=utterance.node_id,
        sensor_id=utterance.sensor_ids[0] if utterance.sensor_ids else None,
        start_ns=utterance.clip_start_ns,
        end_ns=utterance.clip_end_ns,
        text=stt_result.text,
        model=stt_result.engine,
        trigger_confidence=utterance.peak_speech_probability,
        audio_path=audio_path,
        detection_id=None,
        created_ns=created_ns,
        track_id=attribution.track_id,
        attribution_tier=attribution.tier.value,
        zone_ids=list(attribution.zone_ids),
        conversation_id=conversation_id,
        utterance_start_ns=utterance.utterance_start_ns,
        utterance_end_ns=utterance.utterance_end_ns,
        extraction_method=extraction_method.value,
        stt_engine=stt_result.engine,
        language=stt_result.language,
        confidence=stt_result.confidence,
        word_timings=(
            [
                {"word": timing.word, "start_ns": timing.start_ns, "end_ns": timing.end_ns, "confidence": timing.confidence}
                for timing in stt_result.word_timings
            ]
            if stt_result.word_timings is not None
            else None
        ),
    )
