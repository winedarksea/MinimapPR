"""PTZ camera HTTP routes (``effector_router``, included from ``main.py``).

Action routes return the ``ExecutionResult`` as JSON: 200 when completed, 409
when refused or failed, with a short machine-readable ``failure_class``.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, model_validator

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.registry import EffectorManager
from minimappr.models import NodeCapability, Vec3

effector_router = APIRouter()

_TRACK_LOOKUP_LIMIT = 1000


class _EffectorAimBody(BaseModel):
    track_id: str | None = None
    target: Vec3 | None = None

    @model_validator(mode="after")
    def _validate(self) -> "_EffectorAimBody":
        if self.track_id is None and self.target is None:
            raise ValueError("Either track_id or target must be provided")
        return self


class _EffectorSnapshotBody(BaseModel):
    track_id: str | None = None
    detection_id: str | None = None


class _EffectorArmBody(BaseModel):
    zone_id: str | None = None


def _require_storage_state(request: Request):
    if not hasattr(request.app.state, "storage"):
        raise RuntimeError("Storage is not initialized")
    return request.app.state


async def _require_ptz_manager(request: Request, node_id: str) -> EffectorManager:
    state = _require_storage_state(request)
    node = await state.storage.get_node_by_id(node_id)
    if node is None:
        raise HTTPException(status_code=404, detail="Node not found")
    if NodeCapability.PTZ_CAMERA.value not in {str(capability) for capability in node.get("capabilities", [])}:
        raise HTTPException(status_code=404, detail="node has no effector capability")
    return state.effector_manager


def _execution_response(result: ExecutionResult) -> JSONResponse:
    return JSONResponse(status_code=200 if result.status == "COMPLETED" else 409, content=asdict(result))


@effector_router.get("/api/v1/nodes/{node_id}/effector/status")
async def get_node_effector_status(node_id: str, request: Request) -> dict:
    manager = await _require_ptz_manager(request, node_id)
    status = await manager.get_status(node_id)
    return {
        "node_id": node_id,
        "status": status.model_dump(mode="json") if status is not None else None,
        "capabilities": await manager.get_capabilities(node_id),
    }


@effector_router.post("/api/v1/nodes/{node_id}/effector/arm")
async def arm_node_effector(node_id: str, payload: _EffectorArmBody, request: Request) -> JSONResponse:
    manager = await _require_ptz_manager(request, node_id)
    return _execution_response(await manager.arm(node_id, zone_id=payload.zone_id))


@effector_router.post("/api/v1/nodes/{node_id}/effector/disarm")
async def disarm_node_effector(node_id: str, request: Request) -> JSONResponse:
    manager = await _require_ptz_manager(request, node_id)
    return _execution_response(await manager.disarm(node_id))


@effector_router.post("/api/v1/nodes/{node_id}/effector/aim")
async def aim_node_effector(node_id: str, payload: _EffectorAimBody, request: Request) -> JSONResponse:
    manager = await _require_ptz_manager(request, node_id)
    target_position = payload.target
    if target_position is None:
        tracks = await request.app.state.storage.list_tracks(limit=_TRACK_LOOKUP_LIMIT)
        track = next((row for row in tracks if row["id"] == payload.track_id), None)
        if track is None:
            raise HTTPException(status_code=404, detail="Track not found")
        target_position = tuple(float(value) for value in track["position_m"])
    return _execution_response(
        await manager.slew_to_target(node_id, target_position, track_id=payload.track_id)
    )


@effector_router.post("/api/v1/nodes/{node_id}/effector/snapshot")
async def snapshot_node_effector(node_id: str, payload: _EffectorSnapshotBody, request: Request) -> JSONResponse:
    manager = await _require_ptz_manager(request, node_id)
    return _execution_response(
        await manager.capture(node_id, track_id=payload.track_id, detection_id=payload.detection_id)
    )


@effector_router.get("/api/v1/nodes/{node_id}/effector/snapshot.jpg")
async def node_effector_live_frame(node_id: str, request: Request) -> Response:
    manager = await _require_ptz_manager(request, node_id)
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
