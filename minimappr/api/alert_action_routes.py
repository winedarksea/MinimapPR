"""``GET`` and ``POST /api/v1/alerts/{id}/actions``: what can be done with an alert, and doing it.

Answers and refusal codes: ``docs/effectors.md``. The destinations are listed in
``_build_service``; nothing else here knows them.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from minimappr.api.request_state import require_state
from minimappr.api.requesting_page import remember_requesting_page
from minimappr.core.alert_actions.camera_handler import CameraAlertActions
from minimappr.core.alert_actions.follow_handler import CameraFollowAction
from minimappr.core.alert_actions.home_assistant_handler import HomeAssistantAlertActions
from minimappr.core.alert_actions.service import AlertActionService

alert_action_router = APIRouter(dependencies=[Depends(remember_requesting_page)])

_SERVICE_STATE_ATTRIBUTE = "alert_action_service"


class _AlertActionBody(BaseModel):
    # Refuses a misspelled ``target_id``, which would otherwise mean "the only camera".
    model_config = ConfigDict(extra="forbid")

    action: str
    target_id: str | None = Field(default=None, min_length=1, max_length=128)


def _build_service(state: Any) -> AlertActionService:
    # Looked up for each request: the parts are replaced when the server starts again in this process.
    return AlertActionService(
        storage=lambda: state.storage,
        handlers=[
            CameraAlertActions(storage=lambda: state.storage, manager=lambda: state.effector_manager),
            CameraFollowAction(storage=lambda: state.storage, manager=lambda: state.effector_manager),
            HomeAssistantAlertActions(
                bridge=lambda: getattr(state, "hass_bridge", None), is_enabled=lambda: state.settings.hass_enabled
            ),
        ],
    )


def _service(request: Request) -> AlertActionService:
    state = require_state(request)
    service = getattr(state, _SERVICE_STATE_ATTRIBUTE, None)
    if service is None:
        # One for the process: it knows which requests are still running.
        service = _build_service(state)
        setattr(state, _SERVICE_STATE_ATTRIBUTE, service)
    return service


async def stop_alert_actions(state: Any) -> None:
    """Call it after the cameras were stopped and before the storage is closed."""
    service = getattr(state, _SERVICE_STATE_ATTRIBUTE, None)
    if service is not None:
        await service.finish()


@alert_action_router.get("/api/v1/alerts/{alert_id}/actions")
async def list_alert_actions(alert_id: str, request: Request) -> dict:
    described = await _service(request).describe(alert_id)
    if described is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    return described


@alert_action_router.post("/api/v1/alerts/{alert_id}/actions")
async def run_alert_action(alert_id: str, payload: _AlertActionBody, request: Request) -> JSONResponse:
    service = _service(request)
    if payload.action not in service.actions:
        raise HTTPException(status_code=422, detail=f"Unknown action; use one of {', '.join(service.actions)}")
    outcome = await service.run(alert_id, payload.action, payload.target_id)
    if outcome is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    if outcome["running"]:
        # It has started and goes on; the history says how it ends.
        return JSONResponse(status_code=202, content=outcome)
    return JSONResponse(status_code=200 if outcome["status"] == "COMPLETED" else 409, content=outcome)
