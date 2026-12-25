"""PTZ camera calibration routes (``effector_calibration_router``, included from ``main.py``).

Every action answers with its ``ExecutionResult`` plus the calibration state after it.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from minimappr.api.effector_routes import require_ptz_manager
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.registry import EffectorManager
from minimappr.models import Vec3

effector_calibration_router = APIRouter(prefix="/api/v1/nodes/{node_id}/effector/calibration")


class _PointedAtBody(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    # East and north in site meters; the bearing alone is used.
    point: tuple[float, float]


class _MeasuredTag(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    tag_id: int = Field(ge=0)
    # Center of the tag: east, north, up in meters.
    position_m: Vec3


class _TagFitBody(BaseModel):
    tags: list[_MeasuredTag] = Field(min_length=1, max_length=100)
    # Measured from the camera instead of from the site origin.
    relative_to_camera: bool = False

    @field_validator("tags")
    @classmethod
    def _each_tag_once(cls, tags: list[_MeasuredTag]) -> list[_MeasuredTag]:
        if len({tag.tag_id for tag in tags}) != len(tags):
            raise ValueError("each tag may be listed once")
        return tags


def _response(manager: EffectorManager, node_id: str, result: ExecutionResult) -> JSONResponse:
    return JSONResponse(
        status_code=200 if result.status == "COMPLETED" else 409,
        content={**asdict(result), "state": manager.calibration_state(node_id)},
    )


@effector_calibration_router.get("")
async def get_calibration(node_id: str, request: Request) -> dict:
    manager = await require_ptz_manager(request, node_id)
    state = manager.calibration_state(node_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Camera is not connected")
    return state


@effector_calibration_router.post("/survey")
async def survey_tags_in_view(node_id: str, request: Request) -> JSONResponse:
    manager = await require_ptz_manager(request, node_id)
    return _response(manager, node_id, await manager.survey_tags(node_id))


@effector_calibration_router.post("/pointed-at")
async def calibrate_from_pointing(node_id: str, payload: _PointedAtBody, request: Request) -> JSONResponse:
    manager = await require_ptz_manager(request, node_id)
    return _response(manager, node_id, await manager.calibrate_from_pointing(node_id, (*payload.point, 0.0)))


@effector_calibration_router.post("/fit")
async def calibrate_from_tags(node_id: str, payload: _TagFitBody, request: Request) -> JSONResponse:
    manager = await require_ptz_manager(request, node_id)
    result = await manager.calibrate_from_tags(
        node_id,
        {tag.tag_id: tag.position_m for tag in payload.tags},
        relative_to_camera=payload.relative_to_camera,
    )
    return _response(manager, node_id, result)


@effector_calibration_router.delete("")
async def clear_calibration(node_id: str, request: Request) -> JSONResponse:
    manager = await require_ptz_manager(request, node_id)
    return _response(manager, node_id, await manager.clear_calibration(node_id))
