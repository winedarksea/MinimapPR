"""The contract between the alert action service and its destinations.

A new destination is one more ``AlertActionHandler``; routes, table and answers stay as they are.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Protocol

from minimappr.core.alert_evidence import EVIDENCE_PAYLOAD_KEY
from minimappr.core.effectors.base import ExecutionResult
from minimappr.storage.json_columns import json_loads


@dataclass(frozen=True, slots=True)
class AlertActionConfig:
    history_rows: int = 20
    # At shutdown, for actions to store how they ended after their camera was let go.
    shutdown_wait_seconds: float = 5.0


@dataclass(frozen=True, slots=True)
class AlertSubject:
    """The alert an action is about, read once so every part of one request sees the same."""

    id: str
    timestamp_ns: int
    detection_id: str | None
    track_id: str | None
    row: dict[str, Any]
    # None: no snapshot. Transcript alerts and alerts from before snapshots have none.
    evidence: dict[str, Any] | None
    # The stored payload, or the snapshot in it, is not a JSON object.
    evidence_is_unreadable: bool

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "AlertSubject":
        payload = json_loads(row["payload_json"], None)
        evidence = payload.get(EVIDENCE_PAYLOAD_KEY) if isinstance(payload, dict) else None
        return cls(
            id=row["id"],
            timestamp_ns=int(row["timestamp_ns"]),
            detection_id=row["detection_id"],
            track_id=row["track_id"],
            row=row,
            evidence=evidence if isinstance(evidence, dict) else None,
            evidence_is_unreadable=not isinstance(payload, dict)
            or not (evidence is None or isinstance(evidence, dict)),
        )


@dataclass(frozen=True, slots=True)
class ActionOffer:
    """One line of the menu. ``failure_class`` None means available."""

    action: str
    destination: str
    label: str
    # Which camera; None for a destination that has only one.
    target_id: str | None = None
    target_name: str | None = None
    failure_class: str | None = None
    aimed_at: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ActionOutcome:
    result: ExecutionResult
    target_id: str | None = None
    aimed_at: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class OngoingAction:
    """Has started well and goes on. The row stays unfinished until ``ending`` returns."""

    started: ActionOutcome
    ending: Callable[[], Awaitable[ActionOutcome]]


class AlertActionHandler(Protocol):
    destination: str
    actions: tuple[str, ...]

    async def offers(self, alert: AlertSubject) -> list[ActionOffer]:
        """At least one offer per action, also when it is unavailable."""
        ...

    def state_at_arrival(self, alert_id: str, action: str, target_id: str | None) -> Any:
        """What ``run`` must find unchanged; None if nothing.

        Called when the request arrives, before anything is awaited: later a Stop would be missed.
        What may be used by one person at a time is taken here, so that an earlier request ends.
        Not called for a request that already runs.
        """
        ...

    def still_stands(self, target_id: str | None, state_at_arrival: Any) -> bool:
        """False when the running request with this state was overruled and will do nothing more.

        The same request is then a new wish, not a second click.
        """
        ...

    async def run(
        self, alert: AlertSubject, action: str, target_id: str | None, state_at_arrival: Any
    ) -> ActionOutcome | OngoingAction:
        """Do it now. Checks everything itself: the menu may be minutes old."""
        ...


def refused(failure_class: str) -> ExecutionResult:
    return ExecutionResult(status="REJECTED", failure_class=failure_class)
