"""Whether a clip that may carry speech may be written as evidence.

Speech has its own rules (``speech_config.py``): its audio is kept only when the operator
turned that on, and never from a zone listed as deny, nor when the talker may be in one. An
evidence clip is raw audio in which no talker can be silenced, so one talker who must
not be recorded bars the whole clip.

Talkers are looked for exactly as the speech pipeline does (tracks, recent solves,
or nobody knows: the full circle around the node), over the clip's length to either
side of the event because a clip may start or end at it.
"""

from __future__ import annotations

import asyncio
import time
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

SPEECH_AUDIO_NOT_KEPT = "speech_audio_not_kept"


class EvidenceSpeechPrivacyGate:
    def __init__(self, host: "FusionNode") -> None:
        self._host = host
        self._attributor: Any = None

    def may_carry_speech(self, *, label_category: str, scores: dict[str, float]) -> bool:
        """The call's own label, or any voice label scoring as high as what starts a speech capture."""
        if label_category in SPEECH_LABEL_CATEGORIES:
            return True
        min_confidence = self._host.settings.stt_trigger_min_confidence
        category_for_label = self._host.taxonomy_provider.category_for_label
        return any(
            score >= min_confidence and category_for_label(label) in SPEECH_LABEL_CATEGORIES
            for label, score in scores.items()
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
        if judgement.must_null_track_ids or judgement.unlocatable_track_ids:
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
        clip_ns = int(evidence.audio.duration_seconds * NANOSECONDS_PER_SECOND) if evidence.audio is not None else 1
        start_ns, end_ns = evidence.event_time_ns - clip_ns, evidence.event_time_ns + clip_ns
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
