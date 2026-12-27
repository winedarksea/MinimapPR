"""Runs alert actions and records them in ``alert_actions``, never on the alert itself.

The request is stored before anything happens and its outcome after, so a crash in
between leaves a row that says ``UNFINISHED``.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Coroutine

from minimappr.core.alert_actions.contract import (
    ActionOffer,
    ActionOutcome,
    AlertActionConfig,
    AlertActionHandler,
    AlertSubject,
    OngoingAction,
    refused,
)
from minimappr.core.alert_actions.reasons import reason_in_words
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.follow_endings import FOLLOW_ENDINGS_IN_WORDS
from minimappr.storage.alert_action_store import UNFINISHED

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, eq=False)
class _RunningRequest:
    state_at_arrival: Any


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
        self._running_requests: dict[tuple[str, str, str | None], _RunningRequest] = {}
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
                {**row, "reason": _reason(row["failure_class"], row["detail"]), "running": row["id"] in self._running_action_ids}
                for row in history
            ],
        }

    async def run(self, alert_id: str, action: str, target_id: str | None) -> dict[str, Any] | None:
        """Record the request, run it, record and return the outcome; None for an unknown alert.

        For an action that goes on, returns when it has started and records its ending later.
        """
        request = (alert_id, action, target_id)
        handler = self._handler_by_action[action]
        # Decided on arrival: a second click must not take the camera from the first.
        running = self._running_requests.get(request)
        is_duplicate = running is not None and handler.still_stands(target_id, running.state_at_arrival)
        state_at_arrival = None if is_duplicate else handler.state_at_arrival(alert_id, action, target_id)
        this_request = _RunningRequest(state_at_arrival)
        if not is_duplicate:
            self._running_requests[request] = this_request

        def _is_over(_work: Any = None) -> None:
            # Not for a duplicate, nor once the same request was made again.
            if self._running_requests.get(request) is this_request:
                del self._running_requests[request]

        is_kept = False
        try:
            alert = await self._alert(alert_id)
            if alert is None:
                return None
            # A task of its own: a browser that goes away must not leave a move without its outcome.
            work = self._keep(
                self._run_and_record(alert, action, target_id, state_at_arrival, is_duplicate=is_duplicate),
                f"alert-action-{action}",
            )
            is_kept = True
        finally:
            if not is_kept:
                _is_over()
        work.add_done_callback(_is_over)
        return await asyncio.shield(work)

    async def finish(self) -> None:
        """At shutdown, after the cameras were let go: wait until the outcomes are stored."""
        if self._tasks:
            _, unfinished = await asyncio.wait(set(self._tasks), timeout=self._config.shutdown_wait_seconds)
            for task in unfinished:
                logger.warning("%s did not end at shutdown; its record stays unfinished", task.get_name())
                task.cancel()

    def _keep(self, work: Coroutine[Any, Any, Any], name: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(work, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _run_and_record(
        self, alert: AlertSubject, action: str, target_id: str | None, state_at_arrival: Any, *, is_duplicate: bool
    ) -> dict[str, Any]:
        handler = self._handler_by_action[action]
        action_id = f"act-{uuid.uuid4().hex[:16]}"
        self._running_action_ids.add(action_id)
        goes_on = False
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
            if isinstance(outcome, OngoingAction):
                self._keep(self._record_ending(row, outcome), f"alert-action-{action}-ending")
                goes_on = True
                return self._still_running(row, outcome.started)
            return await self._record(row, outcome)
        finally:
            if not goes_on:
                self._running_action_ids.discard(action_id)

    async def _record_ending(self, row: dict[str, Any], action: OngoingAction) -> None:
        try:
            await self._record(row, await action.ending())
        finally:
            self._running_action_ids.discard(row["id"])

    def _still_running(self, row: dict[str, Any], started: ActionOutcome) -> dict[str, Any]:
        """The answer has the fields of a finished one, and the status that the row has now."""
        return {
            **row,
            **_result_fields(started),
            "finished_ns": None,
            "status": UNFINISHED,
            "reason": None,
            "recorded": True,
            "running": True,
        }

    async def _carry_out(
        self,
        handler: AlertActionHandler,
        alert: AlertSubject,
        action: str,
        target_id: str | None,
        state_at_arrival: Any,
    ) -> ActionOutcome | OngoingAction:
        try:
            return await handler.run(alert, action, target_id, state_at_arrival)
        except Exception as exc:  # noqa: BLE001 - becomes the recorded outcome
            reason = short_failure_reason(exc)
            # Without the exception's text: a camera's can hold its password.
            logger.warning("alert action %s for %s failed: %s", action, alert.id, reason)
            return ActionOutcome(ExecutionResult(status="FAILED", failure_class=reason), target_id=target_id)

    async def _record(self, row: dict[str, Any], outcome: ActionOutcome) -> dict[str, Any]:
        finished = {**_result_fields(outcome), "finished_ns": time.time_ns()}
        recorded = True
        try:
            await self._storage().finish_alert_action(row["id"], **finished)
        except Exception:  # noqa: BLE001 - it has happened, so the caller must hear how it went
            logger.exception("could not record the outcome of alert action %s", row["id"])
            recorded = False
        reason = _reason(finished["failure_class"], finished["detail"])
        return {**row, **finished, "reason": reason, "recorded": recorded, "running": False}

    async def _alert(self, alert_id: str) -> AlertSubject | None:
        row = await self._storage().get_alert(alert_id)
        return AlertSubject.from_row(row) if row is not None else None


def _result_fields(outcome: ActionOutcome) -> dict[str, Any]:
    result = outcome.result
    return {
        "target_id": outcome.target_id,
        "status": result.status,
        "execution_id": result.execution_id,
        "failure_class": result.failure_class,
        "detail": result.detail,
        "result_refs": list(result.result_refs),
        "aimed_at": outcome.aimed_at,
    }


def _reason(failure_class: str | None, detail: str | None = None) -> str | None:
    """Why it did not work, or why an action that went on is over."""
    if failure_class is not None:
        return reason_in_words(failure_class)
    return FOLLOW_ENDINGS_IN_WORDS.get(detail) if detail is not None else None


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
