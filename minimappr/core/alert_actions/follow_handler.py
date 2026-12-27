"""Alert action "Follow": keep the camera on the alert's live track until something ends it."""

from __future__ import annotations

import time
from typing import Any, Callable

from minimappr.core.alert_actions.camera_choice import (
    chosen_camera,
    meant_camera_is_still_taken,
    ptz_cameras,
    take_meant_camera,
)
from minimappr.core.alert_actions.camera_target import CameraTarget, live_track_target
from minimappr.core.alert_actions.contract import (
    ActionOffer,
    ActionOutcome,
    AlertSubject,
    OngoingAction,
    refused,
)
from minimappr.core.effectors.follow_endings import REPLACED_BY_FOLLOW, TRACK_NOT_MEASURED
from minimappr.core.effectors.follow_session import FollowSubject
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.core.effectors.registry import EffectorManager
from minimappr.models import Vec3

FOLLOW_WITH_CAMERA = "follow_with_camera"

_SECONDS_PER_MINUTE = 60.0


class CameraFollowAction:
    destination = "camera"
    actions = (FOLLOW_WITH_CAMERA,)

    def __init__(self, *, storage: Callable[[], Any], manager: Callable[[], EffectorManager]) -> None:
        self._storage = storage
        self._manager = manager

    async def offers(self, alert: AlertSubject) -> list[ActionOffer]:
        cameras = await ptz_cameras(self._storage())
        if not cameras:
            return [self._offer(failure_class="no_camera")]
        target = await self._locate(alert)
        offers = []
        for camera in cameras:
            failure_class = await self._refusal(camera["id"], target)
            offers.append(self._offer(camera=camera, target=target, failure_class=failure_class))
        return offers

    def state_at_arrival(self, alert_id: str, action: str, target_id: str | None) -> dict[str, MovementPermit]:
        manager = self._manager()
        camera_id = manager.meant_camera_id(target_id)
        if camera_id is not None and manager.follows_for_alert(camera_id, alert_id):
            # Asked for again: the session that runs must not be ended by it.
            return manager.movement_permits()
        return take_meant_camera(manager, target_id, reason=REPLACED_BY_FOLLOW)

    def still_stands(self, target_id: str | None, state_at_arrival: dict[str, MovementPermit]) -> bool:
        return meant_camera_is_still_taken(self._manager(), target_id, state_at_arrival)

    async def run(
        self, alert: AlertSubject, action: str, target_id: str | None, state_at_arrival: dict[str, MovementPermit]
    ) -> ActionOutcome | OngoingAction:
        """Answers when the camera has arrived for the first time."""
        camera_id = await chosen_camera(self._storage(), target_id)
        if isinstance(camera_id, ActionOutcome):
            return camera_id
        target = await self._locate(alert)
        refusal = await self._refusal(camera_id, target)
        if refusal is not None or isinstance(target, str):
            return ActionOutcome(refused(refusal or target), target_id=camera_id)
        track = _FollowedTrack(target, locate=lambda: self._locate(alert), max_age_seconds=self._max_age_seconds())
        session = self._manager().start_follow(
            camera_id,
            permit=state_at_arrival.get(camera_id, MovementPermit()),
            subject=FollowSubject(target.track_id, target.label, alert.id, alert.detection_id),
            locate=track.position,
        )
        if isinstance(session, str):
            return ActionOutcome(refused(session), target_id=camera_id)
        first_aim = await session.first_aim
        if first_aim.status != "COMPLETED" or session.ended.done():
            return ActionOutcome(await session.ended, target_id=camera_id, aimed_at=track.described())

        async def _ending() -> ActionOutcome:
            return ActionOutcome(await session.ended, target_id=camera_id, aimed_at=track.described())

        return OngoingAction(
            started=ActionOutcome(first_aim, target_id=camera_id, aimed_at=track.described()), ending=_ending
        )

    async def _locate(self, alert: AlertSubject) -> CameraTarget | str:
        return await live_track_target(
            alert, storage=self._storage(), config=self._manager().automatic_aim_config, now_ns=time.time_ns()
        )

    async def _refusal(self, camera_id: str, target: CameraTarget | str) -> str | None:
        manager = self._manager()
        if not manager.has_camera(camera_id):
            return "not_found"
        if isinstance(target, str):
            return target
        # The ONVIF driver would take an unknown position for the site origin.
        if manager.camera_position_m(camera_id) is None:
            return "camera_position_unknown"
        return await manager.foreseeable_aim_refusal(camera_id, target.position_m)

    def _max_age_seconds(self) -> float:
        return self._manager().automatic_aim_config.max_target_age_seconds

    def _offer(
        self,
        *,
        camera: dict[str, Any] | None = None,
        target: CameraTarget | str | None = None,
        failure_class: str | None = None,
    ) -> ActionOffer:
        minutes = self._manager().follow_config.time_limit_seconds / _SECONDS_PER_MINUTE
        return ActionOffer(
            action=FOLLOW_WITH_CAMERA,
            destination=self.destination,
            label=f"Follow for up to {minutes:.3g} min",
            target_id=camera["id"] if camera is not None else None,
            target_name=(camera.get("name") or camera["id"]) if camera is not None else None,
            failure_class=failure_class,
            aimed_at=target.described(now_ns=time.time_ns()) if isinstance(target, CameraTarget) else None,
        )


class _FollowedTrack:
    """Remembers the last place that was measured.

    An update that does not say how its distance was found is no reason to end, and no place
    to aim at. The camera waits for the next one, as long as an old sound may be aimed at.
    """

    def __init__(self, target: CameraTarget, *, locate: Callable[[], Any], max_age_seconds: float) -> None:
        self._latest = target
        self._locate = locate
        self._max_age_ns = max_age_seconds * 1e9

    async def position(self) -> Vec3 | str | None:
        target = await self._locate()
        if isinstance(target, CameraTarget):
            self._latest = target
            return target.position_m
        if target != TRACK_NOT_MEASURED:
            return target
        return TRACK_NOT_MEASURED if time.time_ns() - self._latest.heard_ns > self._max_age_ns else None

    def described(self) -> dict[str, Any]:
        return self._latest.described(now_ns=time.time_ns())
