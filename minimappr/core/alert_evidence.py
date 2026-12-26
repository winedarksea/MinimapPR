"""Alert evidence: the audio and snapshot of the one call that made a rule fire.

``capture`` runs once per classified call and keeps its audio in memory, unless a rule
that keeps audio off the disk already applies. ``save_for_alerts`` runs when rules fired
on the call; the clip is then written in the background (``evidence_clip_store.py``). Calls
no rule fires on leave nothing behind.

Evidence can outlive everything else kept of a call, so the rules are asked again as they
stand at the write (``withheld_at_write``), and speech barred later takes its clip with it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from minimappr.classifiers.birdnet_threshold_set import birdnet_model_version_for_classification_features
from minimappr.classifiers.birdnet_two_threshold import detection_is_below_display_threshold
from minimappr.classifiers.coyote_score import coyote_score_features, coyote_score_from_features
from minimappr.core.assembly import audio_classifier_source
from minimappr.core.evidence_clip_config import ALERT_EVIDENCE_CATEGORY
from minimappr.core.evidence_clip_policy import RETENTION_CONTEXT_KEY, EvidenceRetentionPolicy
from minimappr.core.evidence_clip_privacy import (
    BARRED_BY_SPEECH_PIPELINE,
    SPEECH_AUDIO_NOT_KEPT,
    BarredSpeechSpans,
    EvidenceSpeechPrivacyGate,
)
from minimappr.core.evidence_clip_store import EvidenceClipRequest, EvidenceClipStore
from minimappr.core.handoff_spatial_status import LOCALIZATION_SOLVE_BEARING_FEATURE_KEY
from minimappr.core.heard_call_evidence import (
    HeardCallEvidence,
    HeldAudioBudget,
    HeldClipAudio,
    direction_of_position,
    highest_scores,
)
from minimappr.core.zones import ZoneMatcher
from minimappr.storage.evidence_clip_queries import (
    EVIDENCE_NOT_SAVED_PREFIX,
    EVIDENCE_PENDING,
    WITHHELD_BY_RETENTION,
)

if TYPE_CHECKING:
    from minimappr.core.classification import ClassifiedResult
    from minimappr.core.fusion_node import FusionNode
    from minimappr.core.fusion_stage_carriers import LocalizedCandidate
    from minimappr.core.speech_contracts import SpeechUtterance

logger = logging.getLogger(__name__)

EVIDENCE_PAYLOAD_KEY = "evidence"

WITHHELD_DISABLED = "disabled"
WITHHELD_BY_ZONE = "suppressed_by_zone"
WITHHELD_BY_UNREADABLE_POLICY = "retention_policy_unreadable"
WITHHELD_BELOW_DISPLAY = "below_display_threshold"
WITHHELD_MEMORY_LIMIT = "memory_limit"


class AlertEvidenceRecorder:
    def __init__(self, host: "FusionNode") -> None:
        self._host = host
        self._speech_privacy = EvidenceSpeechPrivacyGate(host)
        self._barred_speech = BarredSpeechSpans()
        self.audio_budget = HeldAudioBudget(lambda: host.settings.evidence_clip_config().max_held_bytes)
        self.clips = EvidenceClipStore(
            storage=host.storage, config_provider=lambda: host.settings.evidence_clip_config()
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            **self.clips.snapshot(),
            "held_audio_bytes": self.audio_budget.held_bytes,
            "clips_refused_by_memory_limit": self.audio_budget.refused_clips,
        }

    def capture(
        self,
        *,
        product: "LocalizedCandidate",
        classified: "ClassifiedResult",
        reporting_modality: str,
        spatial_display_mode: str,
        position_m: tuple[float, float, float],
        source_node_id: str | None,
        audio_quality: dict[str, Any],
        suppressed_by_zone: bool,
        category: str = ALERT_EVIDENCE_CATEGORY,
    ) -> HeardCallEvidence:
        classification = classified.classification
        contains_speech = self._speech_privacy.may_carry_speech(
            label=classification.label, label_category=classified.label_category, scores=classification.scores
        )
        retention_tier = self._host.retention_policy.tier_for_detection(
            label=classification.label,
            label_category=classified.label_category,
            confidence=classification.confidence,
            suppressed_by_zone=suppressed_by_zone,
        )
        withheld_reason = self._withheld_at_capture(
            classified,
            retention_tier=retention_tier,
            suppressed_by_zone=suppressed_by_zone,
            contains_speech=contains_speech,
            category=category,
        )
        audio = None
        if withheld_reason is None:
            audio = self.hold_audio(product=product, classified=classified, audio_quality=audio_quality)
            withheld_reason = WITHHELD_MEMORY_LIMIT if audio is None else None
        located = reporting_modality == "localized"
        event_time_ns = product.candidate.event_time_ns
        coyote_score = coyote_score_from_features(classification.features)
        return HeardCallEvidence(
            snapshot={
                "event_time_ns": event_time_ns,
                "label": classification.label,
                "label_category": classified.label_category,
                "label_confidence": round(float(classification.confidence), 4),
                "scores": highest_scores(classification.scores),
                **coyote_score_features(coyote_score),
                "source_node_id": source_node_id,
                "reporting_modality": reporting_modality,
                "spatial_display_mode": spatial_display_mode,
                "position_m": [round(float(value), 2) for value in position_m] if located else None,
                "direction": self._direction(product, position_m) if located else None,
            },
            event_time_ns=event_time_ns,
            source_node_id=source_node_id,
            sensor_ids=tuple(product.selected_sensor_ids),
            label=classification.label,
            label_category=classified.label_category,
            label_confidence=float(classification.confidence),
            position_m=tuple(float(value) for value in position_m) if located else None,
            zone_position_m=tuple(float(value) for value in position_m),
            retention_context={
                "classifier": audio_classifier_source(classification.features),
                "retention_tier": retention_tier,
                "label_source": classification.features.get("label_source"),
                "birdnet_model_version": birdnet_model_version_for_classification_features(classification.features),
            },
            audio=audio,
            audio_withheld_reason=withheld_reason,
            contains_speech=contains_speech,
        )

    def hold_audio(
        self, *, product: "LocalizedCandidate", classified: "ClassifiedResult", audio_quality: dict[str, Any]
    ) -> HeldClipAudio | None:
        """The audio a clip of this call would hold; None when the memory for held audio is used up."""
        return self.audio_budget.hold(
            classified.classification_signal if classified.listening_signal is None else classified.listening_signal,
            sample_rate_hz=product.candidate.sample_rate_hz,
            missing_ratio=float(audio_quality.get("missing_ratio") or 0.0),
        )

    def _withheld_at_capture(
        self,
        classified: "ClassifiedResult",
        *,
        retention_tier: str,
        suppressed_by_zone: bool,
        contains_speech: bool,
        category: str = ALERT_EVIDENCE_CATEGORY,
    ) -> str | None:
        """What is already known to keep this call's audio off the disk: then it is not even held."""
        classification = classified.classification
        config = self._host.settings.evidence_clip_config()
        if config.policy_for(category).max_clips_per_period <= 0:
            return WITHHELD_DISABLED
        if suppressed_by_zone:
            return WITHHELD_BY_ZONE
        # With or without a track: the same call's detection row never keeps its audio either.
        if detection_is_below_display_threshold(classification.features):
            return WITHHELD_BELOW_DISPLAY
        if self._host._detection_assembler.audio_is_never_stored(
            label=classification.label,
            classification_features=classification.features,
            retention_tier=retention_tier,
        ):
            return WITHHELD_BY_RETENTION
        if contains_speech and not self._speech_privacy.speech_audio_is_kept():
            return SPEECH_AUDIO_NOT_KEPT
        return None

    async def withheld_at_write(self, evidence: HeardCallEvidence) -> str | None:
        """Every rule as it stands now; for any clip made from a heard call, whatever its category."""
        return (
            self._barred_speech.withheld_reason(evidence)
            or await self._withheld_by_retention_policy(
                {
                    **evidence.retention_context,
                    "label": evidence.label,
                    "confidence": evidence.label_confidence,
                }
            )
            or await self._withheld_by_zone(evidence)
            or await self._speech_privacy.withheld_reason(evidence)
        )

    async def _withheld_by_retention_policy(self, context: dict[str, Any]) -> str | None:
        try:
            policy = await asyncio.to_thread(EvidenceRetentionPolicy.load, self._host.settings)
        except (OSError, ValueError) as error:
            # What the operator meant to exclude is unknown, so nothing is kept until the file is right.
            logger.warning("evidence clips: not saved, the retention policy cannot be read: %s", error)
            return WITHHELD_BY_UNREADABLE_POLICY
        lifetime_seconds = policy.lifetime_seconds(ALERT_EVIDENCE_CATEGORY, context)
        return WITHHELD_BY_RETENTION if lifetime_seconds == 0 else None

    async def _withheld_by_zone(self, evidence: HeardCallEvidence) -> str | None:
        # A matcher of its own, so it reads the zones now instead of using those of some seconds ago.
        zones = ZoneMatcher(storage=self._host.storage)
        geo = self._host.coordinate_frame.local_to_geo(evidence.zone_position_m)
        suppressed, _reasons = await zones.evaluate_detection_policies(
            zone_ids=await zones.match_geo_point(lat=geo.lat, lon=geo.lon),
            label=evidence.label,
            label_category=evidence.label_category,
        )
        return WITHHELD_BY_ZONE if suppressed else None

    def request_for(
        self, evidence: HeardCallEvidence, *, category: str, score: float, **fields: Any
    ) -> EvidenceClipRequest:
        """A clip of a heard call with every rule that can still bar it, whatever its category."""
        if evidence.audio is None:
            raise ValueError("evidence without audio cannot become a clip")
        return EvidenceClipRequest(
            category=category,
            score=score,
            event_time_ns=evidence.event_time_ns,
            label=evidence.label,
            audio=evidence.audio,
            label_confidence=evidence.label_confidence,
            source_node_id=evidence.source_node_id,
            contains_speech=evidence.contains_speech,
            details={**evidence.snapshot, RETENTION_CONTEXT_KEY: evidence.retention_context},
            permit=lambda: self.withheld_at_write(evidence),
            barred_since=lambda: self._barred_speech.withheld_reason(evidence),
            not_before_monotonic=self._speech_privacy.judge_from_monotonic() if evidence.contains_speech else 0.0,
            **fields,
        )

    async def on_speech_barred(self, utterance: "SpeechUtterance") -> None:
        """The speech pipeline may not keep this speech: no clip that may hold it stays either."""
        # Remembered before anything is awaited: a clip being written now is caught by one of the two.
        self._barred_speech.add(utterance)
        clip_ids = await self._host.storage.evidence_clip_ids_overlapping(
            source_node_id=utterance.node_id, start_ns=utterance.utterance_start_ns, end_ns=utterance.utterance_end_ns
        )
        if clip_ids:
            await self.clips.withdraw(clip_ids, alert_status=f"{EVIDENCE_NOT_SAVED_PREFIX}{BARRED_BY_SPEECH_PIPELINE}")

    @staticmethod
    def _direction(product: "LocalizedCandidate", position_m: tuple[float, float, float]) -> dict[str, float] | None:
        solve_bearing = product.extra_classification_features.get(LOCALIZATION_SOLVE_BEARING_FEATURE_KEY)
        if isinstance(solve_bearing, dict):
            return {
                "bearing_deg": round(float(solve_bearing["bearing_deg"]), 1),
                "elevation_deg": round(float(solve_bearing["elevation_deg"]), 1),
            }
        if not product.selected_positions:
            return None
        origin_m = np.mean([np.asarray(item, dtype=np.float64) for item in product.selected_positions.values()], axis=0)
        return direction_of_position(position_m, tuple(origin_m))

    @staticmethod
    def initial_status(evidence: HeardCallEvidence) -> str:
        if evidence.audio is None:
            return f"{EVIDENCE_NOT_SAVED_PREFIX}{evidence.audio_withheld_reason}"
        return EVIDENCE_PENDING

    async def save_for_alerts(
        self, evidence: HeardCallEvidence, *, alert_ids: list[str], detection_id: str
    ) -> None:
        """One clip for all alerts this call raised. Returns before it is written."""
        if evidence.audio is None or not alert_ids:
            return
        refused_status = self.clips.submit(
            self.request_for(
                evidence,
                category=ALERT_EVIDENCE_CATEGORY,
                score=evidence.label_confidence,
                detection_id=detection_id,
                alert_ids=tuple(alert_ids),
            )
        )
        if refused_status is not None:
            await self._host.storage.set_alert_evidence_status(alert_ids, refused_status)
