"""Runs alert actions and records them in ``alert_actions``, never on the alert itself.

The request is stored before anything happens and its outcome after, so a crash in
between leaves a row that says ``UNFINISHED``.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Callable

from minimappr.core.alert_actions.contract import (
    ActionOffer,
    ActionOutcome,
    AlertActionConfig,
    AlertActionHandler,
    AlertSubject,
    refused,
)
from minimappr.core.alert_actions.reasons import reason_in_words
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason

logger = logging.getLogger(__name__)


class AlertActionService:
    def __init__(
        self,
        *,
        storage: Callable[[], Any],
        handlers: list[AlertActionHandler],
        config: AlertActionConfig | None = None,
    ) -> None:
        self._storage = storage
        self._handlers = handlers
        self._config = config or AlertActionConfig()
        self._handler_by_action = {action: handler for handler in handlers for action in handler.actions}
        self._running_requests: set[tuple[str, str, str | None]] = set()
        self._running_action_ids: set[str] = set()
        self._tasks: set[asyncio.Task[dict[str, Any]]] = set()

    @property
    def actions(self) -> list[str]:
        return list(self._handler_by_action)

    async def describe(self, alert_id: str) -> dict[str, Any] | None:
        """What can be done with the alert and what was asked before; None for an unknown alert."""
        alert = await self._alert(alert_id)
        if alert is None:
            return None
        offers = [offer for handler in self._handlers for offer in await handler.offers(alert)]
        history = await self._storage().list_alert_actions(alert_id, limit=self._config.history_rows)
        return {
            "alert_id": alert_id,
            "actions": [_offer_view(offer) for offer in offers],
            "history": [
                {**row, "reason": _reason(row["failure_class"]), "running": row["id"] in self._running_action_ids}
                for row in history
            ],
        }

    async def run(self, alert_id: str, action: str, target_id: str | None) -> dict[str, Any] | None:
        """Record the request, run it, record and return the outcome; None for an unknown alert."""
        state_at_arrival = self._handler_by_action[action].state_at_arrival()
        alert = await self._alert(alert_id)
        if alert is None:
            return None
        # A task of its own: a browser that goes away must not leave a move without its outcome.
        task = asyncio.create_task(
            self._run_and_record(alert, action, target_id, state_at_arrival), name=f"alert-action-{action}"
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return await asyncio.shield(task)

    async def _run_and_record(
        self, alert: AlertSubject, action: str, target_id: str | None, state_at_arrival: Any
    ) -> dict[str, Any]:
        handler = self._handler_by_action[action]
        action_id = f"act-{uuid.uuid4().hex[:16]}"
        request = (alert.id, action, target_id)
        is_duplicate = request in self._running_requests
        self._running_requests.add(request)
        self._running_action_ids.add(action_id)
        try:
            row = {
                "id": action_id,
                "alert_id": alert.id,
                "action": action,
                "destination": handler.destination,
                "target_id": target_id,
                "requested_ns": time.time_ns(),
            }
            await self._storage().insert_alert_action(**row)
            if is_duplicate:
                outcome = ActionOutcome(refused("already_running"), target_id=target_id)
            else:
                outcome = await self._carry_out(handler, alert, action, target_id, state_at_arrival)
            return await self._record(row, outcome)
        finally:
            self._running_action_ids.discard(action_id)
            if not is_duplicate:
                self._running_requests.discard(request)

    async def _carry_out(
        self,
        handler: AlertActionHandler,
        alert: AlertSubject,
        action: str,
        target_id: str | None,
        state_at_arrival: Any,
    ) -> ActionOutcome:
        try:
            return await handler.run(alert, action, target_id, state_at_arrival)
        except Exception as exc:  # noqa: BLE001 - becomes the recorded outcome
            reason = short_failure_reason(exc)
            # Without the exception's text: a camera's can hold its password.
            logger.warning("alert action %s for %s failed: %s", action, alert.id, reason)
            return ActionOutcome(ExecutionResult(status="FAILED", failure_class=reason), target_id=target_id)

    async def _record(self, row: dict[str, Any], outcome: ActionOutcome) -> dict[str, Any]:
        result = outcome.result
        finished = {
            "target_id": outcome.target_id,
            "finished_ns": time.time_ns(),
            "status": result.status,
            "execution_id": result.execution_id,
            "failure_class": result.failure_class,
            "detail": result.detail,
            "result_refs": list(result.result_refs),
            "aimed_at": outcome.aimed_at,
        }
        recorded = True
        try:
            await self._storage().finish_alert_action(row["id"], **finished)
        except Exception:  # noqa: BLE001 - it has happened, so the caller must hear how it went
            logger.exception("could not record the outcome of alert action %s", row["id"])
            recorded = False
        return {**row, **finished, "reason": _reason(result.failure_class), "recorded": recorded}

    async def _alert(self, alert_id: str) -> AlertSubject | None:
        row = await self._storage().get_alert(alert_id)
        return AlertSubject.from_row(row) if row is not None else None


def _reason(failure_class: str | None) -> str | None:
    return reason_in_words(failure_class) if failure_class is not None else None


def _offer_view(offer: ActionOffer) -> dict[str, Any]:
    return {
        "action": offer.action,
        "destination": offer.destination,
        "label": offer.label,
        "target_id": offer.target_id,
        "target_name": offer.target_name,
        "available": offer.failure_class is None,
        "failure_class": offer.failure_class,
        "reason": _reason(offer.failure_class),
        "aimed_at": offer.aimed_at,
    }
