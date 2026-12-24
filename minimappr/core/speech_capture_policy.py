"""Speech capture policy (C3 ``SpeechCapturePolicy``) and audio retention decision.

Runs after attribution and before any audio is read or transcribed, so a skip
means no extraction, no STT call, no transcript row and no file.

Precedence (privacy first):
1. A deny-listed zone always wins, under either policy: an operator who lists a
   zone as deny never wants it captured, even if it is also allow-listed or the
   policy is switched to ``allow_listed_zones_only``.
2. An utterance located in no zone follows ``speech_capture_unzoned_action``.
3. ``allow_listed_zones_only`` requires at least one allow-listed zone.
4. A possible talker whose range was not measured passed 1-3 on the *node's*
   position (or a doubtful one of its own), which says little about where it
   stands. It is then also skipped when the sector it could be in touches a deny
   zone, or (``allow_listed_zones_only``) is not entirely inside the allow zones.
   This step can only turn a capture into a skip.

5. Speech without any direction (no track accounts for it, no solve points anywhere)
   passed 1-3 on the node's position as well. The talker may be anywhere around the
   node, so step 4 applies to the full circle, with its own two skip actions.

A direction that is on no track is judged by step 4 alone (``decide_direction``). Its
sector starts at the node, so a node in a deny zone still blocks; the node being in no
zone says nothing about the talker.
"""

from __future__ import annotations

from dataclasses import dataclass

from minimappr.core.speech_config import (
    SPEECH_CAPTURE_POLICY_ALLOW_LISTED_ZONES_ONLY,
    SPEECH_CAPTURE_POLICY_DENY_LISTED_ZONES,
    SPEECH_UNZONED_ACTION_CAPTURE,
    SPEECH_UNZONED_ACTION_SKIP,
    SpeechCapturePolicyConfig,
)
from minimappr.core.speech_contracts import CapturePolicyAction, CapturePolicyDecision, TrackAttribution


class ZoneListSpeechCapturePolicy:
    """Zone deny/allow lists over ``attribution.zone_ids`` (which already reflect
    the attributed track position, else the node position), then over the bearing
    sector of a talker without a position."""

    def __init__(self, config: SpeechCapturePolicyConfig) -> None:
        if config.policy not in (SPEECH_CAPTURE_POLICY_DENY_LISTED_ZONES, SPEECH_CAPTURE_POLICY_ALLOW_LISTED_ZONES_ONLY):
            raise ValueError(f"unknown speech_capture_policy {config.policy!r}")
        if config.unzoned_action not in (SPEECH_UNZONED_ACTION_CAPTURE, SPEECH_UNZONED_ACTION_SKIP):
            raise ValueError(f"unknown speech_capture_unzoned_action {config.unzoned_action!r}")
        self._config = config

    def decide(self, attribution: TrackAttribution) -> CapturePolicyDecision:
        decision = self._decide_by_zone_ids(attribution)
        if not decision.capture:
            return decision
        return self._bearing_skip(attribution) or decision

    def decide_direction(self, attribution: TrackAttribution) -> CapturePolicyDecision:
        """For a possible talker that is only a direction, with no track and no position of its own."""
        return self._bearing_skip(attribution) or CapturePolicyDecision(
            action=CapturePolicyAction.CAPTURE,
            matched_zone_ids=(),
            reason=f"nothing along the bearing forbids capture ({attribution.tier.value})",
        )

    def _bearing_skip(self, attribution: TrackAttribution) -> CapturePolicyDecision | None:
        evidence = attribution.bearing_zone_evidence
        only_allow_zones = self._config.policy == SPEECH_CAPTURE_POLICY_ALLOW_LISTED_ZONES_ONLY
        if evidence is None or not self._config.zones_restrict_capture:
            return None
        if evidence.sector is None:
            return CapturePolicyDecision(
                action=CapturePolicyAction.SKIP_BEARING_UNPLACED,
                matched_zone_ids=(),
                reason=f"talker known only by direction and the bearing cannot be placed on the map ({attribution.tier.value})",
            )
        touched_zone_ids = evidence.zone_ids_touched(self._config.deny_zone_ids)
        if evidence.utterance_has_direction:
            touches_deny_zone = CapturePolicyAction.SKIP_BEARING_TOUCHES_DENY_ZONE
            not_inside_allow_zones = CapturePolicyAction.SKIP_BEARING_NOT_INSIDE_ALLOW_ZONES
            talker_area = "bearing"
        else:
            touches_deny_zone = CapturePolicyAction.SKIP_UNKNOWN_DIRECTION_NEAR_DENY_ZONE
            not_inside_allow_zones = CapturePolicyAction.SKIP_UNKNOWN_DIRECTION_NOT_INSIDE_ALLOW_ZONES
            talker_area = "talker of unknown direction: the area around the node"
        if touched_zone_ids:
            return CapturePolicyDecision(
                action=touches_deny_zone,
                matched_zone_ids=touched_zone_ids,
                reason=f"{talker_area} reaches deny-listed zone(s) {list(touched_zone_ids)} ({attribution.tier.value})",
            )
        if only_allow_zones and not evidence.is_fully_inside(self._config.allow_zone_ids):
            return CapturePolicyDecision(
                action=not_inside_allow_zones,
                matched_zone_ids=(),
                reason=f"{talker_area} is not entirely inside the allow-listed zones ({attribution.tier.value})",
            )
        return None

    def _decide_by_zone_ids(self, attribution: TrackAttribution) -> CapturePolicyDecision:
        zone_ids = tuple(attribution.zone_ids)
        denied_zone_ids = tuple(zone_id for zone_id in zone_ids if zone_id in self._config.deny_zone_ids)
        if denied_zone_ids:
            return CapturePolicyDecision(
                action=CapturePolicyAction.SKIP_DENY_ZONE,
                matched_zone_ids=denied_zone_ids,
                reason=f"in deny-listed zone(s) {list(denied_zone_ids)} ({attribution.tier.value})",
            )
        if not zone_ids:
            if self._config.unzoned_action == SPEECH_UNZONED_ACTION_SKIP:
                return CapturePolicyDecision(
                    action=CapturePolicyAction.SKIP_UNZONED,
                    matched_zone_ids=(),
                    reason=f"in no zone and speech_capture_unzoned_action=skip ({attribution.tier.value})",
                )
            return CapturePolicyDecision(
                action=CapturePolicyAction.CAPTURE,
                matched_zone_ids=(),
                reason=f"in no zone and speech_capture_unzoned_action=capture ({attribution.tier.value})",
            )
        if self._config.policy == SPEECH_CAPTURE_POLICY_ALLOW_LISTED_ZONES_ONLY:
            allowed_zone_ids = tuple(zone_id for zone_id in zone_ids if zone_id in self._config.allow_zone_ids)
            if not allowed_zone_ids:
                return CapturePolicyDecision(
                    action=CapturePolicyAction.SKIP_NOT_IN_ALLOW_ZONE,
                    matched_zone_ids=(),
                    reason=f"zones {list(zone_ids)} not allow-listed ({attribution.tier.value})",
                )
            return CapturePolicyDecision(
                action=CapturePolicyAction.CAPTURE,
                matched_zone_ids=allowed_zone_ids,
                reason=f"in allow-listed zone(s) {list(allowed_zone_ids)} ({attribution.tier.value})",
            )
        return CapturePolicyDecision(
            action=CapturePolicyAction.CAPTURE,
            matched_zone_ids=(),
            reason=f"zones {list(zone_ids)} not deny-listed ({attribution.tier.value})",
        )


@dataclass(frozen=True, slots=True)
class SpeechAudioRetentionDecision:
    keep_audio: bool
    reason: str


def decide_speech_audio_retention(*, audio_retention_enabled: bool) -> SpeechAudioRetentionDecision:
    """Whether a captured utterance's audio is written to disk. Off (the default)
    = text only: the transcript row carries ``audio_path=None`` and no file is
    ever created, so streaming speech never lands on disk unasked."""
    if audio_retention_enabled:
        return SpeechAudioRetentionDecision(keep_audio=True, reason="speech_audio_retention_enabled=true")
    return SpeechAudioRetentionDecision(keep_audio=False, reason="speech_audio_retention_enabled=false (text only)")
