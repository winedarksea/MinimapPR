"""PTZ camera calibration routes (``effector_calibration_router``, included from ``main.py``).

Every action answers with its ``ExecutionResult`` plus the calibration state after it.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from minimappr.api.effector_routes import require_ptz_manager, require_ptz_manager_to_move
from minimappr.api.requesting_page import remember_requesting_page
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.follow_endings import CALIBRATION
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.core.effectors.registry import EffectorManager
from minimappr.core.effectors.tag_layout_fit import TagToTagDistance, TapedTag
from minimappr.models import Vec3

effector_calibration_router = APIRouter(
    prefix="/api/v1/nodes/{node_id}/effector/calibration", dependencies=[Depends(remember_requesting_page)]
)

# Far more than a room needs. The tape fit takes seconds beyond this.
_MOST_TAGS = 16
_MOST_TAG_PAIRS = _MOST_TAGS * (_MOST_TAGS - 1) // 2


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
    tags: list[_MeasuredTag] = Field(min_length=1, max_length=_MOST_TAGS)
    # Measured from the camera instead of from the site origin.
    relative_to_camera: bool = False

    @field_validator("tags")
    @classmethod
    def _each_tag_once(cls, tags: list[_MeasuredTag]) -> list[_MeasuredTag]:
        if len({tag.tag_id for tag in tags}) != len(tags):
            raise ValueError("each tag may be listed once")
        return tags


class _TapedTagBody(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    tag_id: int = Field(ge=0)
    # Straight from the lens to the tag's center.
    distance_m: float = Field(gt=0.0)
    # Above the same floor as the lens height.
    height_m: float
    # From the camera, clockwise from true north: a magnetic reading needs the local
    # declination added first.
    bearing_deg: float


class _TagPairBody(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    tag_ids: tuple[int, int]
    distance_m: float = Field(gt=0.0)


class _TapeFitBody(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    lens_height_m: float
    tags: list[_TapedTagBody] = Field(min_length=1, max_length=_MOST_TAGS)
    tag_distances: list[_TagPairBody] = Field(default_factory=list, max_length=_MOST_TAG_PAIRS)

    @field_validator("tags")
    @classmethod
    def _each_tag_once(cls, tags: list[_TapedTagBody]) -> list[_TapedTagBody]:
        if len({tag.tag_id for tag in tags}) != len(tags):
            raise ValueError("each tag may be listed once")
        return tags


async def _require_ptz_manager_to_calibrate(
    request: Request, node_id: str, *, takes_only_at_rest: bool = False
) -> tuple[EffectorManager, MovementPermit]:
    return await require_ptz_manager_to_move(
        request, node_id, owner=MovementOwner.CALIBRATION, reason=CALIBRATION, takes_only_at_rest=takes_only_at_rest
    )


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
    manager, permit = await _require_ptz_manager_to_calibrate(request, node_id)
    return _response(manager, node_id, await manager.survey_tags(node_id, permit=permit))


@effector_calibration_router.post("/pointed-at")
async def calibrate_from_pointing(node_id: str, payload: _PointedAtBody, request: Request) -> JSONResponse:
    manager, permit = await _require_ptz_manager_to_calibrate(request, node_id, takes_only_at_rest=True)
    result = await manager.calibrate_from_pointing(node_id, (*payload.point, 0.0), permit=permit)
    return _response(manager, node_id, result)


@effector_calibration_router.post("/fit")
async def calibrate_from_tags(node_id: str, payload: _TagFitBody, request: Request) -> JSONResponse:
    manager, permit = await _require_ptz_manager_to_calibrate(request, node_id, takes_only_at_rest=True)
    result = await manager.calibrate_from_tags(
        node_id,
        {tag.tag_id: tag.position_m for tag in payload.tags},
        relative_to_camera=payload.relative_to_camera,
        permit=permit,
    )
    return _response(manager, node_id, result)


@effector_calibration_router.post("/fit-tape")
async def calibrate_from_tape(node_id: str, payload: _TapeFitBody, request: Request) -> JSONResponse:
    manager, permit = await _require_ptz_manager_to_calibrate(request, node_id, takes_only_at_rest=True)
    result = await manager.calibrate_from_tape(
        node_id,
        [
            TapedTag(tag.tag_id, tag.distance_m, tag.height_m - payload.lens_height_m, tag.bearing_deg)
            for tag in payload.tags
        ],
        [TagToTagDistance(*pair.tag_ids, pair.distance_m) for pair in payload.tag_distances],
        permit=permit,
    )
    return _response(manager, node_id, result)


@effector_calibration_router.post("/check")
async def check_calibration(node_id: str, request: Request) -> JSONResponse:
    manager, permit = await _require_ptz_manager_to_calibrate(request, node_id)
    return _response(manager, node_id, await manager.check_calibration(node_id, permit=permit))


@effector_calibration_router.delete("")
async def clear_calibration(node_id: str, request: Request) -> JSONResponse:
    manager, _ = await _require_ptz_manager_to_calibrate(request, node_id)
    return _response(manager, node_id, await manager.clear_calibration(node_id))
