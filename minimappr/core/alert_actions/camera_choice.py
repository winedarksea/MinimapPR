"""Which camera an alert action is for."""

from __future__ import annotations

from typing import Any

from minimappr.core.alert_actions.contract import ActionOutcome, refused
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.core.effectors.registry import EffectorManager
from minimappr.models import NodeCapability


async def ptz_cameras(storage: Any) -> list[dict[str, Any]]:
    return [
        node
        for node in await storage.list_nodes()
        if NodeCapability.PTZ_CAMERA.value in {str(capability) for capability in node.get("capabilities", [])}
    ]


def take_meant_camera(manager: EffectorManager, target_id: str | None, *, reason: str) -> dict[str, MovementPermit]:
    """At arrival: the camera is the person's from now on, also if their request is refused later.

    Returns the state of every camera, because without ``target_id`` only a lookup says which it is.
    """
    permits = manager.movement_permits()
    camera_id = manager.meant_camera_id(target_id)
    if camera_id in permits:
        manager.take_camera(camera_id, permits[camera_id], owner=MovementOwner.MANUAL, reason=reason)
    return permits


def meant_camera_is_still_taken(
    manager: EffectorManager, target_id: str | None, permits: dict[str, MovementPermit]
) -> bool:
    """False once a Stop or somebody else has overruled the request that got these permits."""
    camera_id = manager.meant_camera_id(target_id)
    # An unknown one is refused by the request itself.
    return camera_id not in permits or manager.permit_stands(camera_id, permits[camera_id])


async def chosen_camera(storage: Any, target_id: str | None) -> str | ActionOutcome:
    """The camera's id, or the refusal. Never picks one of several."""
    camera_ids = [camera["id"] for camera in await ptz_cameras(storage)]
    if not camera_ids:
        return ActionOutcome(refused("no_camera"), target_id=target_id)
    if target_id is None and len(camera_ids) > 1:
        return ActionOutcome(refused("camera_not_chosen"))
    camera_id = target_id if target_id is not None else camera_ids[0]
    if camera_id not in camera_ids:
        return ActionOutcome(refused("unknown_camera"), target_id=camera_id)
    return camera_id
