"""``GET /api/v1/alerts`` and ``PATCH /api/v1/alerts/{id}``. Alert audio: ``alert_audio_routes.py``."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Query, Request

from minimappr.api.request_state import require_state
from minimappr.models import AlertStatus

alert_router = APIRouter()

# ``action_failed`` is the outcome of the rule's own action, which only the server knows. What a
# person's action did is kept in ``alert_actions``.
_STATUSES_SET_BY_PEOPLE = (AlertStatus.SENT, AlertStatus.ACKNOWLEDGED, AlertStatus.DISMISSED)


@alert_router.get("/api/v1/alerts")
async def list_alerts(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
    status: list[AlertStatus] | None = Query(
        default=None, description="Repeat for several, such as `status=sent&status=action_failed`. Applied before `limit`."
    ),
) -> list[dict]:
    state = require_state(request)
    return await state.storage.list_alerts(limit=limit, statuses=status)


@alert_router.patch("/api/v1/alerts/{alert_id}")
async def update_alert_status(
    alert_id: str,
    status: AlertStatus,
    request: Request,
    reason: str | None = Query(default=None),
) -> dict:
    if status not in _STATUSES_SET_BY_PEOPLE:
        allowed = ", ".join(allowed_status.value for allowed_status in _STATUSES_SET_BY_PEOPLE)
        raise HTTPException(status_code=422, detail=f"Only the server sets {status.value}; use one of {allowed}")
    state = require_state(request)
    ok = await state.storage.update_alert_status(
        alert_id=alert_id,
        status=status.value,
        updated_ns=time.time_ns(),
        payload_patch={"operator_reason": reason} if reason else None,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"ok": True, "alert_id": alert_id, "status": status.value}
