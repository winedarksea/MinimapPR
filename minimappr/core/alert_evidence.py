"""Alert evidence: the audio and snapshot of the one call that made a rule fire.

``capture`` runs once per classified call and keeps its audio in memory, unless a rule
that keeps audio off the disk already applies. ``save_for_alerts`` runs when rules fired
on the call; the clip is then written in the background (``evidence_clip_store.py``). Calls
no rule fires on leave nothing behind.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from minimappr.classifiers.birdnet_two_threshold import detection_is_below_display_threshold
from minimappr.core.evidence_clip_config import ALERT_EVIDENCE_CATEGORY
from minimappr.core.evidence_clip_privacy import SPEECH_AUDIO_NOT_KEPT, EvidenceSpeechPrivacyGate
from minimappr.core.evidence_clip_store import EvidenceClipRequest, EvidenceClipStore
from minimappr.core.handoff_spatial_status import LOCALIZATION_SOLVE_BEARING_FEATURE_KEY
from minimappr.core.heard_call_evidence import (
    HeardCallEvidence,
    HeldAudioBudget,
    direction_of_position,
    highest_scores,
)
from minimappr.storage.evidence_clip_queries import EVIDENCE_NOT_SAVED_PREFIX, EVIDENCE_PENDING

if TYPE_CHECKING:
    from minimappr.core.classification import ClassifiedResult
    from minimappr.core.fusion_node import FusionNode
    from minimappr.core.fusion_stage_carriers import LocalizedCandidate

EVIDENCE_PAYLOAD_KEY = "evidence"

WITHHELD_DISABLED = "disabled"
WITHHELD_BY_ZONE = "suppressed_by_zone"
WITHHELD_BY_RETENTION = "audio_not_kept_for_this_label"
WITHHELD_BELOW_DISPLAY = "below_display_threshold"
WITHHELD_MEMORY_LIMIT = "memory_limit"


class AlertEvidenceRecorder:
    def __init__(self, host: "FusionNode") -> None:
        self._host = host
        self._speech_privacy = EvidenceSpeechPrivacyGate(host)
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
    ) -> HeardCallEvidence:
        classification = classified.classification
        contains_speech = self._speech_privacy.may_carry_speech(
            label_category=classified.label_category, scores=classification.scores
        )
        withheld_reason = self._withheld_at_capture(
            classified, suppressed_by_zone=suppressed_by_zone, contains_speech=contains_speech
        )
        audio = None
        if withheld_reason is None:
            audio = self.audio_budget.hold(
                classified.classification_signal if classified.listening_signal is None else classified.listening_signal,
                sample_rate_hz=product.candidate.sample_rate_hz,
                missing_ratio=float(audio_quality.get("missing_ratio") or 0.0),
            )
            withheld_reason = WITHHELD_MEMORY_LIMIT if audio is None else None
        located = reporting_modality == "localized"
        event_time_ns = product.candidate.event_time_ns
        return HeardCallEvidence(
            snapshot={
                "event_time_ns": event_time_ns,
                "label": classification.label,
                "label_category": classified.label_category,
                "label_confidence": round(float(classification.confidence), 4),
                "scores": highest_scores(classification.scores),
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
            audio=audio,
            audio_withheld_reason=withheld_reason,
            contains_speech=contains_speech,
        )

    def _withheld_at_capture(
        self,
        classified: "ClassifiedResult",
        *,
        suppressed_by_zone: bool,
        contains_speech: bool,
    ) -> str | None:
        """What is already known to keep this call's audio off the disk: then it is not even held."""
        classification = classified.classification
        config = self._host.settings.evidence_clip_config()
        if config.policy_for(ALERT_EVIDENCE_CATEGORY).max_clips_per_period <= 0:
            return WITHHELD_DISABLED
        if suppressed_by_zone:
            return WITHHELD_BY_ZONE
        # With or without a track: the same call's detection row never keeps its audio either.
        if detection_is_below_display_threshold(classification.features):
            return WITHHELD_BELOW_DISPLAY
        retention_tier = self._host.retention_policy.tier_for_detection(
            label=classification.label,
            label_category=classified.label_category,
            confidence=classification.confidence,
            suppressed_by_zone=False,
        )
        lifetime_seconds = self._host._detection_assembler.audio_lifetime_seconds(
            label=classification.label,
            confidence=classification.confidence,
            classification_features=classification.features,
            retention_tier=retention_tier,
        )
        if lifetime_seconds is not None and lifetime_seconds <= 0:
            return WITHHELD_BY_RETENTION
        if contains_speech and not self._speech_privacy.speech_audio_is_kept():
            return SPEECH_AUDIO_NOT_KEPT
        return None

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
            EvidenceClipRequest(
                category=ALERT_EVIDENCE_CATEGORY,
                score=evidence.label_confidence,
                event_time_ns=evidence.event_time_ns,
                label=evidence.label,
                audio=evidence.audio,
                label_confidence=evidence.label_confidence,
                detection_id=detection_id,
                source_node_id=evidence.source_node_id,
                contains_speech=evidence.contains_speech,
                details=evidence.snapshot,
                alert_ids=tuple(alert_ids),
                permit=lambda: self._speech_privacy.withheld_reason(evidence),
                not_before_monotonic=self._speech_privacy.judge_from_monotonic() if evidence.contains_speech else 0.0,
            )
        )
        if refused_status is not None:
            await self._host.storage.set_alert_evidence_status(alert_ids, refused_status)
