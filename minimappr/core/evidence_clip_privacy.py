"""Whether a clip that may carry speech may be written as evidence.

Speech has its own rules (``speech_config.py``): its audio is kept only when the operator
turned that on, and never from a zone listed as deny, nor when the talker may be in one. An
evidence clip is raw audio in which no talker can be silenced, so one talker who must
not be recorded bars the whole clip.

Talkers are looked for exactly as the speech pipeline does (tracks, recent solves,
or nobody knows: the full circle around the node), over the clip's length to either
side of the event because a clip may start or end at it.

The speech pipeline judges later and with more information, so what it bars is
remembered here (``BarredSpeechSpans``) and also taken out of clips already saved. That
goes for every clip, whatever its label: the pipeline has its own detector of speech.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from minimappr.core.evidence_clip_config import NANOSECONDS_PER_SECOND
from minimappr.core.speech_capture_judgement import judge_speech_capture
from minimappr.core.speech_capture_policy import ZoneListSpeechCapturePolicy
from minimappr.core.speech_contracts import AttributionTier, SpeechUtterance, TrackAttribution
from minimappr.core.speech_current_zone_matcher import CurrentZoneMatcher
from minimappr.core.speech_track_attribution import build_track_overlap_speech_attributor

if TYPE_CHECKING:
    from minimappr.core.fusion_node import FusionNode
    from minimappr.core.heard_call_evidence import HeardCallEvidence

# Label categories that are a human voice. ``unknown`` is not: most clips would then count as speech.
SPEECH_LABEL_CATEGORIES = frozenset({"speech", "human", "person"})

# Voices that detections file as ``unknown``, and must go on to; only their audio is speech.
# Whole names, because words mislead: a "singing bowl" is no voice, nor is a singing bird.
SPEECH_LABEL_NAMES = frozenset(
    {
        "conversation", "narration", "monologue", "narration, monologue", "babbling", "whispering", "chatter", "yell",
        "singing", "child singing", "male singing", "female singing", "synthetic singing", "a capella", "choir",
        "chant", "mantra", "rapping", "yodeling",
    }
)
# Enough for the calls a grace window can hold; older spans no longer concern a clip not yet saved.
REMEMBERED_BARRED_SPANS = 1_000

BARRED_BY_SPEECH_PIPELINE = "skip_barred_by_speech_pipeline"
SPEECH_AUDIO_NOT_KEPT = "speech_audio_not_kept"


@dataclass(frozen=True, slots=True)
class _BarredSpan:
    node_id: str
    start_ns: int
    end_ns: int


class BarredSpeechSpans:
    def __init__(self) -> None:
        self._spans: deque[_BarredSpan] = deque(maxlen=REMEMBERED_BARRED_SPANS)

    def add(self, utterance: SpeechUtterance) -> None:
        self._spans.append(
            _BarredSpan(utterance.node_id, utterance.utterance_start_ns, utterance.utterance_end_ns)
        )

    def withheld_reason(self, evidence: "HeardCallEvidence") -> str | None:
        start_ns, end_ns = _clip_reach_ns(evidence)
        barred = any(
            evidence.source_node_id in (None, span.node_id) and span.start_ns <= end_ns and span.end_ns >= start_ns
            for span in self._spans
        )
        return BARRED_BY_SPEECH_PIPELINE if barred else None


def _clip_reach_ns(evidence: "HeardCallEvidence") -> tuple[int, int]:
    """Everything the clip may contain."""
    clip_ns = int(evidence.audio.duration_seconds * NANOSECONDS_PER_SECOND) if evidence.audio is not None else 1
    return evidence.event_time_ns - clip_ns, evidence.event_time_ns + clip_ns


class EvidenceSpeechPrivacyGate:
    def __init__(self, host: "FusionNode") -> None:
        self._host = host
        self._attributor: Any = None

    def may_carry_speech(self, *, label: str, label_category: str, scores: dict[str, float]) -> bool:
        """The call's own label, or any voice label scoring as high as what starts a speech capture."""
        if label_category in SPEECH_LABEL_CATEGORIES or self._is_voice(label):
            return True
        min_confidence = self._host.settings.stt_trigger_min_confidence
        return any(score >= min_confidence and self._is_voice(scored_label) for scored_label, score in scores.items())

    def _is_voice(self, label: str) -> bool:
        return (
            label.strip().lower() in SPEECH_LABEL_NAMES
            or self._host.taxonomy_provider.category_for_label(label) in SPEECH_LABEL_CATEGORIES
        )

    def speech_audio_is_kept(self) -> bool:
        speech_config = self._host.settings.speech_config()
        return speech_config.enabled and speech_config.audio_retention_enabled

    def judge_from_monotonic(self) -> float:
        """Solves that say where a talker was arrive late; speech capture waits for them too."""
        policy = self._host.settings.speech_config().capture_policy
        return time.monotonic() + (policy.direction_settle_seconds if policy.depends_on_position else 0.0)

    async def withheld_reason(self, evidence: "HeardCallEvidence") -> str | None:
        """Settings and zones as they are now, not as they were when the call was heard."""
        if not evidence.contains_speech:
            return None
        if not self.speech_audio_is_kept():
            return SPEECH_AUDIO_NOT_KEPT
        policy_config = self._host.settings.speech_config().capture_policy
        if not policy_config.depends_on_position:
            return None
        policy = ZoneListSpeechCapturePolicy(policy_config)
        if evidence.position_m is not None:
            # The alert's own call may be the talker, whether or not it is on a track.
            own_decision = policy.decide(await self._attribution_of_call(evidence))
            if not own_decision.capture:
                return own_decision.action.value
        attributions = await self._speech_attributor().attribute_all(
            await self._utterance_around(evidence), capture_policy=policy_config
        )
        judgement = await asyncio.to_thread(judge_speech_capture, policy, attributions)
        if judgement.skip_decisions:
            return judgement.skip_decisions[0].action.value
        if judgement.skips_anyone:
            return "another_talker_may_not_be_recorded"
        return None

    def _speech_attributor(self) -> Any:
        if self._attributor is None:
            self._attributor = build_track_overlap_speech_attributor(self._host)
        return self._attributor

    async def _attribution_of_call(self, evidence: "HeardCallEvidence") -> TrackAttribution:
        geo = self._host.coordinate_frame.local_to_geo(evidence.position_m)
        zone_ids = await CurrentZoneMatcher(storage=self._host.storage).match_geo_point(lat=geo.lat, lon=geo.lon)
        return TrackAttribution(
            tier=AttributionTier.TRACK_POSITION,
            track_id=None,
            zone_ids=tuple(zone_ids),
            position_m=evidence.position_m,
        )

    async def _utterance_around(self, evidence: "HeardCallEvidence") -> SpeechUtterance:
        node_id = evidence.source_node_id or ""
        node_sensor_ids = tuple(
            descriptor.sensor_id for descriptor in await self._host.registry.sensors_for_node(node_id)
        )
        start_ns, end_ns = _clip_reach_ns(evidence)
        return SpeechUtterance(
            utterance_id=f"evidence-{evidence.event_time_ns}",
            node_id=node_id,
            sensor_ids=node_sensor_ids or evidence.sensor_ids,
            utterance_start_ns=start_ns,
            utterance_end_ns=end_ns,
            clip_start_ns=start_ns,
            clip_end_ns=end_ns,
            peak_speech_probability=1.0,
        )
