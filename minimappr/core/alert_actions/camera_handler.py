"""Alert actions for cameras. A person asked, so these are manual moves.

They skip the automatic queue: it refuses old sounds, lets a rule replace the target and
turns the camera home. Arming, rate limit and no-go zones apply in ``slew_to_target``.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from minimappr.core.alert_actions.camera_choice import (
    chosen_camera,
    meant_camera_is_still_taken,
    ptz_cameras,
    take_meant_camera,
)
from minimappr.core.alert_actions.camera_target import (
    DIRECTION_HEARD,
    LIVE_TRACK,
    WHERE_HEARD,
    CameraTarget,
    camera_target_for_alert,
)
from minimappr.core.alert_actions.contract import ActionOffer, ActionOutcome, AlertSubject, refused
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.follow_endings import MANUAL_MOVE
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.core.effectors.registry import EffectorManager

POINT_CAMERA = "point_camera"
POINT_CAMERA_AND_SAVE_PHOTO = "point_camera_and_save_photo"

_LABELS = {
    LIVE_TRACK: "Point camera",
    WHERE_HEARD: "Point to where it was heard",
    DIRECTION_HEARD: "Point in the direction it was heard from",
}


class CameraAlertActions:
    destination = "camera"
    actions = (POINT_CAMERA, POINT_CAMERA_AND_SAVE_PHOTO)

    def __init__(self, *, storage: Callable[[], Any], manager: Callable[[], EffectorManager]) -> None:
        self._storage = storage
        self._manager = manager

    async def offers(self, alert: AlertSubject) -> list[ActionOffer]:
        cameras = await ptz_cameras(self._storage())
        if not cameras:
            return [self._offer(action, failure_class="no_camera") for action in self.actions]
        offers: list[ActionOffer] = []
        for camera in cameras:
            target = await self._target(alert, camera["id"])
            if isinstance(target, str):
                failure_class, target = target, None
            else:
                failure_class = await self._manager().foreseeable_aim_refusal(camera["id"], target.position_m)
            offers += [
                self._offer(action, camera=camera, target=target, failure_class=failure_class)
                for action in self.actions
            ]
        return offers

    def state_at_arrival(self, alert_id: str, action: str, target_id: str | None) -> dict[str, MovementPermit]:
        return take_meant_camera(self._manager(), target_id, reason=MANUAL_MOVE)

    def still_stands(self, target_id: str | None, state_at_arrival: dict[str, MovementPermit]) -> bool:
        return meant_camera_is_still_taken(self._manager(), target_id, state_at_arrival)

    async def run(
        self, alert: AlertSubject, action: str, target_id: str | None, state_at_arrival: dict[str, MovementPermit]
    ) -> ActionOutcome:
        camera_id = await chosen_camera(self._storage(), target_id)
        if isinstance(camera_id, ActionOutcome):
            return camera_id
        target = await self._target(alert, camera_id)
        if isinstance(target, str):
            return ActionOutcome(refused(target), target_id=camera_id)
        aimed_at = target.described(now_ns=time.time_ns())
        result = await self._aim(
            alert,
            camera_id,
            target,
            permit=state_at_arrival.get(camera_id, MovementPermit()),
            saves_photo=action == POINT_CAMERA_AND_SAVE_PHOTO,
        )
        return ActionOutcome(result, target_id=camera_id, aimed_at=aimed_at)

    async def _aim(
        self, alert: AlertSubject, camera_id: str, target: CameraTarget, *, permit: MovementPermit, saves_photo: bool
    ) -> ExecutionResult:
        manager = self._manager()
        links = {"track_id": target.track_id, "detection_id": alert.detection_id}
        # Each half has its own limit, so the answer can say which one failed.
        limit_seconds = manager.automatic_aim_config.request_time_limit_seconds
        try:
            async with asyncio.timeout(limit_seconds):
                aim, claim = await manager.aim_for_person(camera_id, target.position_m, permit=permit, **links)
        except Exception as exc:  # noqa: BLE001 - becomes the recorded outcome
            aim, claim = ExecutionResult(status="FAILED", failure_class=short_failure_reason(exc)), None
        if not saves_photo:
            return aim
        if aim.status != "COMPLETED" or claim is None:
            aim.detail = "not_aimed"
            return aim
        try:
            async with asyncio.timeout(limit_seconds):
                return await manager.capture_on_arrival(claim, execution_id=aim.execution_id, **links)
        except Exception as exc:  # noqa: BLE001 - becomes the recorded outcome
            return ExecutionResult(
                status="FAILED",
                execution_id=aim.execution_id,
                failure_class=short_failure_reason(exc),
                detail="aimed_without_still",
            )

    async def _target(self, alert: AlertSubject, camera_id: str) -> CameraTarget | str:
        manager = self._manager()
        if not manager.has_camera(camera_id):
            return "not_found"
        return await camera_target_for_alert(
            alert,
            storage=self._storage(),
            camera_position_m=manager.camera_position_m(camera_id),
            config=manager.automatic_aim_config,
            now_ns=time.time_ns(),
        )

    def _offer(
        self,
        action: str,
        *,
        camera: dict[str, Any] | None = None,
        target: CameraTarget | None = None,
        failure_class: str | None = None,
    ) -> ActionOffer:
        label = _LABELS[target.basis if target is not None else LIVE_TRACK]
        return ActionOffer(
            action=action,
            destination=self.destination,
            label=f"{label} and save photo" if action == POINT_CAMERA_AND_SAVE_PHOTO else label,
            target_id=camera["id"] if camera is not None else None,
            target_name=(camera.get("name") or camera["id"]) if camera is not None else None,
            failure_class=failure_class,
            aimed_at=target.described(now_ns=time.time_ns()) if target is not None else None,
        )
