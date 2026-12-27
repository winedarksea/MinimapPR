"""Send one alert to Home Assistant, as the event the bridge publishes by itself for ``cop`` alerts."""

from __future__ import annotations

from typing import Callable

from minimappr.core.alert_actions.contract import ActionOffer, ActionOutcome, AlertSubject, refused
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.hass.bridge import HassBridge

SEND_TO_HOME_ASSISTANT = "send_to_home_assistant"


class HomeAssistantAlertActions:
    destination = "home_assistant"
    actions = (SEND_TO_HOME_ASSISTANT,)

    def __init__(self, *, bridge: Callable[[], HassBridge | None], is_enabled: Callable[[], bool]) -> None:
        self._bridge = bridge
        self._is_enabled = is_enabled

    async def offers(self, alert: AlertSubject) -> list[ActionOffer]:
        return [
            ActionOffer(
                action=SEND_TO_HOME_ASSISTANT,
                destination=self.destination,
                label="Send to Home Assistant",
                failure_class=self._refusal(),
            )
        ]

    def state_at_arrival(self, alert_id: str, action: str, target_id: str | None) -> None:
        return None

    def still_stands(self, target_id: str | None, state_at_arrival: None) -> bool:
        return True

    async def run(
        self, alert: AlertSubject, action: str, target_id: str | None, state_at_arrival: None
    ) -> ActionOutcome:
        refusal = self._refusal()
        if refusal is not None:
            return ActionOutcome(refused(refusal))
        bridge = self._bridge()
        for message in bridge.mapper.alert_publish({**alert.row, "alert_id": alert.id}):
            if not bridge.enqueue(message):
                return ActionOutcome(refused("queue_full"))
        # The bridge does not report the broker's answer, so this must not read as "received".
        return ActionOutcome(ExecutionResult(status="COMPLETED", detail="handed_to_bridge"))

    def _refusal(self) -> str | None:
        bridge = self._bridge()
        if bridge is None:
            # A split deployment: the ingest process has the broker connection.
            return "bridge_in_other_process" if self._is_enabled() else "bridge_disabled"
        if not bridge.enabled:
            return "bridge_disabled"
        if not bridge.config.publish_events:
            return "bridge_events_off"
        if bridge.discovery_purged:
            return "bridge_purged"
        if bridge.connection_state != "connected":
            return "bridge_not_connected"
        return None
