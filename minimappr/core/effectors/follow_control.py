"""Starting and ending Follow, for ``EffectorManager``. One session per camera at most.

``MovementState.follow`` is the session that may aim. Stop, disarm, any other move by a person,
calibration and every change of the connection take it away there, before they wait for anything.
"""

from __future__ import annotations

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.follow_endings import REPLACED_BY_FOLLOW
from minimappr.core.effectors.follow_session import (
    FollowConfig,
    FollowedCamera,
    FollowSession,
    FollowSubject,
    LocateTrack,
)
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.models import Vec3

ALREADY_RUNNING = "already_running"


class PtzFollowControlMixin:
    """Uses the manager's runtimes, permits and ``slew_to_target`` with its interlocks."""

    @property
    def follow_config(self) -> FollowConfig:
        return self._config.follow

    def follows_for_alert(self, node_id: str, alert_id: str) -> bool:
        runtime = self._runtimes.get(node_id)
        running = runtime.movement.follow if runtime is not None else None
        return running is not None and running.subject.alert_id == alert_id

    def start_follow(
        self, node_id: str, *, permit: MovementPermit, subject: FollowSubject, locate: LocateTrack
    ) -> FollowSession | str:
        """Replaces a session of this camera; a text says why not. Awaits nothing, so no Stop fits in."""
        runtime = self._runtimes.get(node_id)
        if runtime is None or runtime.driver is None:
            return "not_found"
        refusal = self._permit_refusal(runtime, permit)
        if refusal is not None:
            return refusal
        if subject.alert_id is not None and self.follows_for_alert(node_id, subject.alert_id):
            # A second click, or one by somebody who does not know that it runs. It is no new wish.
            return ALREADY_RUNNING

        async def _aim(target_m: Vec3) -> ExecutionResult:
            return await self.slew_to_target(
                node_id,
                target_m,
                track_id=subject.track_id,
                detection_id=subject.detection_id,
                owner=MovementOwner.MANUAL,
                # The stops as they were when the person asked. Arming only adds permission,
                # and a disarm counts as a stop.
                permit=MovementPermit(runtime, permit.stop_count, runtime.armed, permit.arrival),
                follow=session,
            )

        def _ended() -> None:
            if runtime.movement.follow is session:
                runtime.movement.follow = None
            if not runtime.shut_down:
                self._refresh_status_in_background(runtime)

        self.take_camera(node_id, permit, owner=MovementOwner.MANUAL, reason=REPLACED_BY_FOLLOW)
        session = FollowSession(
            subject=subject,
            camera=FollowedCamera(
                aim=_aim,
                seconds_until_next_slew=lambda: self.seconds_until_next_slew(node_id),
                position_m=lambda: self.camera_position_m(node_id),
            ),
            locate=locate,
            config=self.follow_config,
            on_ended=_ended,
        )
        runtime.movement.follow = runtime.latest_follow = session
        runtime.movement.accept_newest_request()
        self._refresh_status_in_background(runtime)
        return session
