"""Built-in rule action handlers (log, websocket), split out of ``core/rules.py``."""

from __future__ import annotations

import logging
import time
from typing import Any

from minimappr.interfaces import ActionDescriptor, RuleActionHandler
from minimappr.models import DetectionEvent, TrackState
from minimappr.storage.evidence_clip_queries import AUDIO_SOURCE_NONE, AUDIO_SOURCE_PENDING

logger = logging.getLogger("minimappr.core.rules")


class LoggingRuleActionHandler(RuleActionHandler):
    async def handle(
        self,
        descriptor: ActionDescriptor,
        *,
        detection: DetectionEvent | None = None,
        track: TrackState | None = None,
        alert_id: str | None = None,
        rule_id: str | None = None,
    ) -> dict[str, Any]:
        logger.info(
            "rule_action type=%s destination=%s priority=%s detection=%s track=%s",
            descriptor.action_type,
            descriptor.destination,
            descriptor.priority,
            detection.id if detection else None,
            track.id if track else None,
        )
        return {"delivered": True, "handler": "log"}


class WebsocketRuleActionHandler(RuleActionHandler):
    """Push a fired alert to live websocket clients.

    The payload is **flat**, not nested under an ``"alert"`` key, and carries both
    ``type`` and ``event_type``. The frontend's ``LiveEvent`` enum is
    ``#[serde(tag = "type")]`` over an internally-tagged ``Alert`` struct, so the
    previous nested/untagged shape failed to deserialize and every live alert was
    silently dropped at the websocket boundary. Flat also means the websocket and
    the ``GET /api/v1/alerts`` poll deliver the same shape, so the two paths
    cannot drift again.
    """

    def __init__(self, send_callback) -> None:
        self._send_callback = send_callback

    async def handle(
        self,
        descriptor: ActionDescriptor,
        *,
        detection: DetectionEvent | None = None,
        track: TrackState | None = None,
        alert_id: str | None = None,
        rule_id: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "type": "alert",
            "event_type": "alert",
            "action_type": descriptor.action_type,
            "destination": descriptor.destination,
            "priority": descriptor.priority,
            "status": "sent",
            "timestamp_ns": time.time_ns(),
            "payload": descriptor.payload,
            "detection_id": detection.id if detection else None,
            "track_id": track.id if track else None,
            # A call's audio is written after its alert; the next poll of the alerts says how that went.
            "audio_source": AUDIO_SOURCE_PENDING if detection else AUDIO_SOURCE_NONE,
        }
        # Omit rather than null-fill: the consumer types these as required
        # strings, and an explicit null fails deserialization where absence
        # falls back to a default.
        if alert_id is not None:
            payload["alert_id"] = alert_id
        if rule_id is not None:
            payload["rule_id"] = rule_id
        await self._send_callback(payload)
        return {"delivered": True, "handler": "websocket"}


class NoSenderRuleActionHandler(RuleActionHandler):
    """For a destination that nobody serves, such as ``webhook`` or a misspelled one."""

    def __init__(self, *, repeat_warning_after_seconds: float = 3600.0) -> None:
        self._repeat_warning_after_seconds = repeat_warning_after_seconds
        # Each alert keeps the reason, so the log needs it only now and then.
        self._warned_monotonic: dict[tuple[str | None, str], float] = {}

    async def handle(self, descriptor: ActionDescriptor, *, rule_id: str | None = None, **_event: Any) -> dict[str, Any]:
        reason = f"no {descriptor.destination} sender is set up"
        if descriptor.destination == "mqtt":
            # The only MQTT here is the bridge to Home Assistant.
            reason += "; the destination for Home Assistant is hass"
        self._warn_now_and_then(rule_id, reason)
        return {"delivered": False, "failure_class": "no_sender", "error": reason}

    def _warn_now_and_then(self, rule_id: str | None, reason: str) -> None:
        now = time.monotonic()
        self._warned_monotonic = {
            key: warned for key, warned in self._warned_monotonic.items() if now - warned < self._repeat_warning_after_seconds
        }
        if (rule_id, reason) not in self._warned_monotonic:
            self._warned_monotonic[(rule_id, reason)] = now
            logger.warning("rule %s: %s, so its action did nothing", rule_id, reason)


__all__ = [
    "LoggingRuleActionHandler",
    "NoSenderRuleActionHandler",
    "WebsocketRuleActionHandler",
]
