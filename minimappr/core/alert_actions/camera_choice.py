"""Which camera an alert action is for."""

from __future__ import annotations

from typing import Any

from minimappr.core.alert_actions.contract import ActionOutcome, refused
from minimappr.models import NodeCapability


async def ptz_cameras(storage: Any) -> list[dict[str, Any]]:
    return [
        node
        for node in await storage.list_nodes()
        if NodeCapability.PTZ_CAMERA.value in {str(capability) for capability in node.get("capabilities", [])}
    ]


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
