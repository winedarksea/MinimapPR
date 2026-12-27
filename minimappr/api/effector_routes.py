"""PTZ camera HTTP routes (``effector_router``, included from ``main.py``).

Action routes return the ``ExecutionResult`` as JSON: 200 when completed, 409
when refused or failed, with a short machine-readable ``failure_class``.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from minimappr.api.requesting_page import remember_requesting_page
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.follow_endings import MANUAL_MOVE
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.core.effectors.reolink_http import PtzDirection
from minimappr.core.effectors.registry import EffectorManager
from minimappr.models import NodeCapability, Vec3

effector_router = APIRouter(dependencies=[Depends(remember_requesting_page)])

_TRACK_LOOKUP_LIMIT = 1000


class _EffectorAimBody(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    track_id: str | None = None
    target: Vec3 | None = None
    # East and north in site meters, for a map click: the server fills in ground height.
    ground_target: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _validate(self) -> "_EffectorAimBody":
        if self.track_id is None and self.target is None and self.ground_target is None:
            raise ValueError("track_id, target or ground_target must be provided")
        return self


class _EffectorSnapshotBody(BaseModel):
    track_id: str | None = None
    detection_id: str | None = None


class _EffectorArmBody(BaseModel):
    zone_id: str | None = None


class _EffectorMoveBody(BaseModel):
    direction: PtzDirection
    speed: Literal["slow", "normal", "fast"] = "normal"
    # One id per button press; the client repeats the request while it is held.
    hold_id: str = Field(min_length=1, max_length=64)


class _EffectorCenterBody(BaseModel):
    # Fractions of the picture from its top left corner.
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class _EffectorStopBody(BaseModel):
    hold_id: str | None = Field(default=None, max_length=64)
    # One id per press; the page sends it with each repeat of that press.
    press_id: str | None = Field(default=None, min_length=1, max_length=64)


def _require_storage_state(request: Request):
    if not hasattr(request.app.state, "storage"):
        raise RuntimeError("Storage is not initialized")
    return request.app.state


async def require_ptz_manager(request: Request, node_id: str) -> EffectorManager:
    state = _require_storage_state(request)
    node = await state.storage.get_node_by_id(node_id)
    if node is None:
        raise HTTPException(status_code=404, detail="Node not found")
    if NodeCapability.PTZ_CAMERA.value not in {str(capability) for capability in node.get("capabilities", [])}:
        raise HTTPException(status_code=404, detail="node has no effector capability")
    return state.effector_manager


async def require_ptz_manager_to_move(
    request: Request,
    node_id: str,
    *,
    owner: MovementOwner,
    reason: str,
    hold_id: str | None = None,
    takes_only_at_rest: bool = False,
) -> tuple[EffectorManager, MovementPermit]:
    """For routes that turn or calibrate the camera: what happens during the lookup or later still counts.

    ``takes_only_at_rest``: for a request that is refused while the camera turns, and must not halt it.
    """
    manager: EffectorManager = _require_storage_state(request).effector_manager
    permit = manager.movement_permit(node_id)
    # Now, or something older could turn it once more during the lookup.
    if hold_id is not None:
        manager.take_camera_to_hold(node_id, permit, hold_id)
    elif not (takes_only_at_rest and manager.is_turning(node_id)):
        manager.take_camera(node_id, permit, owner=owner, reason=reason)
    return await require_ptz_manager(request, node_id), permit


def _execution_response(result: ExecutionResult) -> JSONResponse:
    return JSONResponse(status_code=200 if result.status == "COMPLETED" else 409, content=asdict(result))


@effector_router.get("/api/v1/nodes/{node_id}/effector/status")
async def get_node_effector_status(node_id: str, request: Request) -> dict:
    manager = await require_ptz_manager(request, node_id)
    status = await manager.get_status(node_id)
    return {
        "node_id": node_id,
        "status": status.model_dump(mode="json") if status is not None else None,
        "capabilities": await manager.get_capabilities(node_id),
    }


@effector_router.post("/api/v1/nodes/{node_id}/effector/arm")
async def arm_node_effector(node_id: str, payload: _EffectorArmBody, request: Request) -> JSONResponse:
    manager = await require_ptz_manager(request, node_id)
    return _execution_response(await manager.arm(node_id, zone_id=payload.zone_id))


@effector_router.post("/api/v1/nodes/{node_id}/effector/disarm")
async def disarm_node_effector(node_id: str, request: Request) -> JSONResponse:
    # Like Stop, it must not wait on the database; the lookup only tells why there is no camera.
    manager: EffectorManager = _require_storage_state(request).effector_manager
    result = await manager.disarm(node_id)
    if result.failure_class == "not_found":
        await require_ptz_manager(request, node_id)
    return _execution_response(result)


@effector_router.post("/api/v1/nodes/{node_id}/effector/aim")
async def aim_node_effector(node_id: str, payload: _EffectorAimBody, request: Request) -> JSONResponse:
    target_position = payload.target
    if target_position is None and payload.ground_target is not None:
        ground = _require_storage_state(request).effector_manager.ground_target(node_id, *payload.ground_target)
        if isinstance(ground, str):
            # Known at once, so the camera is not taken from whoever uses it now.
            await require_ptz_manager(request, node_id)
            return _execution_response(ExecutionResult(status="REJECTED", failure_class=ground))
        target_position = ground
    manager, permit = await require_ptz_manager_to_move(
        request, node_id, owner=MovementOwner.MANUAL, reason=MANUAL_MOVE
    )
    if target_position is None:
        tracks = await request.app.state.storage.list_tracks(limit=_TRACK_LOOKUP_LIMIT)
        track = next((row for row in tracks if row["id"] == payload.track_id), None)
        if track is None:
            raise HTTPException(status_code=404, detail="Track not found")
        target_position = tuple(float(value) for value in track["position_m"])
    return _execution_response(
        await manager.slew_to_target(
            node_id, target_position, track_id=payload.track_id, owner=MovementOwner.MANUAL, permit=permit
        )
    )


@effector_router.post("/api/v1/nodes/{node_id}/effector/stop")
async def stop_node_effector(node_id: str, payload: _EffectorStopBody, request: Request) -> JSONResponse:
    # No node lookup first: Stop must not wait on the database.
    manager: EffectorManager = _require_storage_state(request).effector_manager
    return _execution_response(
        await manager.stop_movement(node_id, hold_id=payload.hold_id, press_id=payload.press_id)
    )


@effector_router.post("/api/v1/nodes/{node_id}/effector/move")
async def move_node_effector(node_id: str, payload: _EffectorMoveBody, request: Request) -> JSONResponse:
    manager, permit = await require_ptz_manager_to_move(
        request, node_id, owner=MovementOwner.MANUAL, reason=MANUAL_MOVE, hold_id=payload.hold_id
    )
    return _execution_response(
        await manager.hold_to_move(
            node_id, payload.direction, speed=payload.speed, hold_id=payload.hold_id, permit=permit
        )
    )


@effector_router.post("/api/v1/nodes/{node_id}/effector/center")
async def center_node_effector(node_id: str, payload: _EffectorCenterBody, request: Request) -> JSONResponse:
    manager, permit = await require_ptz_manager_to_move(
        request, node_id, owner=MovementOwner.MANUAL, reason=MANUAL_MOVE
    )
    return _execution_response(await manager.center_on_picture_point(node_id, payload.x, payload.y, permit=permit))


@effector_router.post("/api/v1/nodes/{node_id}/effector/snapshot")
async def snapshot_node_effector(node_id: str, payload: _EffectorSnapshotBody, request: Request) -> JSONResponse:
    manager = await require_ptz_manager(request, node_id)
    return _execution_response(
        await manager.capture(node_id, track_id=payload.track_id, detection_id=payload.detection_id)
    )


@effector_router.get("/api/v1/nodes/{node_id}/effector/snapshot.jpg")
async def node_effector_live_frame(node_id: str, request: Request) -> Response:
    manager = await require_ptz_manager(request, node_id)
    try:
        frame = await manager.live_frame(node_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Snapshot failed: {short_failure_reason(exc)}") from None
    if frame is None:
        raise HTTPException(status_code=404, detail="Effector not found or snapshot unsupported")
    return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@effector_router.get("/api/v1/node-artifacts/{artifact_id}")
async def get_node_artifact(artifact_id: str, request: Request) -> FileResponse:
    state = _require_storage_state(request)
    row = await state.storage.get_node_artifact(artifact_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Artifact not found")
    artifact_path = Path(row["path"]).resolve()
    snapshot_root: Path = state.settings.effector_snapshot_dir.resolve()
    if not artifact_path.exists():
        raise HTTPException(status_code=404, detail="Artifact file no longer exists")
    if not artifact_path.is_relative_to(snapshot_root):
        raise HTTPException(status_code=403, detail="Artifact path is outside snapshot directory")
    return FileResponse(path=artifact_path, media_type="image/jpeg")
