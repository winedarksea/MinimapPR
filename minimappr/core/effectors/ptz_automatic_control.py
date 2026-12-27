"""Automatic control for ``EffectorManager``: queued requests, aim with a still on arrival, return home."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace

from minimappr.core.effectors.automatic_aim import AutomaticAimConfig, CameraRequest
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.ptz_connection import describe_camera_error
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.core.effectors.ptz_runtime import PtzRuntime
from minimappr.models import Vec3

logger = logging.getLogger(__name__)


class PtzAutomaticControlMixin:
    """Uses the manager's runtimes, movement control and automatic aim workers."""

    @property
    def automatic_aim_config(self) -> AutomaticAimConfig:
        return self._config.automatic_aim

    async def queue_request(self, request: CameraRequest) -> str | None:
        """Queue it for the camera's worker; returns why not, or None. Never waits on the camera."""
        return await self._automatic_aim.queue(request)

    def has_camera(self, node_id: str) -> bool:
        return node_id in self._runtimes

    def is_connected(self, node_id: str) -> bool:
        runtime = self._runtimes.get(node_id)
        return runtime is not None and runtime.driver is not None

    def is_turning(self, node_id: str) -> bool:
        runtime = self._runtimes.get(node_id)
        return runtime is not None and runtime.slewing

    def camera_position_m(self, node_id: str) -> Vec3 | None:
        runtime = self._runtimes.get(node_id)
        return runtime.spec.position_m if runtime is not None else None

    def seconds_until_next_slew(self, node_id: str) -> float:
        runtime = self._runtimes.get(node_id)
        return runtime.seconds_until_next_slew(self._config.min_slew_interval_seconds) if runtime is not None else 0.0

    async def aim_and_capture(
        self,
        node_id: str,
        target_pos: Vec3,
        *,
        track_id: str | None = None,
        detection_id: str | None = None,
        arrival: int | None = None,
    ) -> ExecutionResult:
        """Aim, and once the camera has arrived save a still linked to what was aimed at."""
        runtime = self._runtimes.get(node_id)
        permit = self._permit_of_cue(node_id, arrival)
        aim = await self.slew_to_target(
            node_id, target_pos, track_id=track_id, detection_id=detection_id, returns_home=False, permit=permit
        )
        if aim.status != "COMPLETED":
            return aim
        try:
            failure = await self._arrival_failure(runtime)
            if failure is not None:
                return ExecutionResult(status="FAILED", execution_id=aim.execution_id, failure_class=failure)
            if not self._movements.automatic_aim_stands(runtime.movement):
                # Someone turned the camera away: a still would show something else.
                return ExecutionResult(status="REJECTED", execution_id=aim.execution_id, failure_class="superseded")
            still = await self.capture(
                node_id, track_id=track_id, detection_id=detection_id, execution_id=aim.execution_id
            )
            if still.status != "COMPLETED":
                still.detail = "aimed_without_still"
            elif not self._movements.automatic_aim_stands(runtime.movement):
                still.detail = "camera_moved_during_still"
            return still
        finally:
            # Counted from the still, so a short dwell cannot turn the camera during it.
            if self._movements.automatic_aim_stands(runtime.movement):
                self._schedule_home_return(runtime, permit)

    async def _arrival_failure(self, runtime: PtzRuntime) -> str | None:
        """For drivers whose move command answers before the camera has arrived."""
        wait_for_arrival = getattr(runtime.driver, "wait_for_arrival", None)
        if wait_for_arrival is None:
            return None
        try:
            return await wait_for_arrival()
        except Exception as exc:
            logger.warning("ptz node %s arrival check failed: %s", runtime.spec.id, describe_camera_error(runtime, exc))
            return short_failure_reason(exc)

    def _schedule_home_return(self, runtime: PtzRuntime, permit: MovementPermit) -> None:
        """After a configurable dwell on the slewed-to target, return the
        camera to its home bearing. A newer slew supersedes (cancels) any
        pending return; dwell <= 0 disables the behavior.

        ``permit`` is the cue's own. The return belongs to it: a Stop or a person's request that
        came before the cue noticed that its move was done must keep the camera where it is."""
        runtime.cancel_home_return()
        if self._config.slew_dwell_seconds <= 0.0:
            return
        if runtime.driver is None or not hasattr(runtime.driver, "go_home"):
            return
        runtime.home_return_task = asyncio.create_task(
            self._home_return_after_dwell(runtime, permit),
            name=f"ptz-home-return-{runtime.spec.id}",
        )

    async def _home_return_after_dwell(self, runtime: PtzRuntime, permit: MovementPermit) -> None:
        await asyncio.sleep(self._config.slew_dwell_seconds)
        driver = runtime.driver
        # A still that was being taken during a disarm schedules this after it.
        if driver is None or (runtime.spec.safety.require_arm_for_action and not runtime.armed):
            return

        async def _go_home() -> ExecutionResult:
            await driver.go_home()  # type: ignore[attr-defined]
            return ExecutionResult(status="COMPLETED")

        # Detached first: starting any movement cancels a pending home return.
        runtime.home_return_task = None
        # Arming only adds permission, and a disarm counts as a stop.
        permit = replace(permit, armed=runtime.armed)
        result = await self._movements.run(
            runtime.movement, MovementOwner.AUTOMATIC, _go_home, refusal=self._permit_check(runtime, permit)
        )
        if result.status != "COMPLETED":
            logger.info("ptz node %s home return did not finish: %s", runtime.spec.id, result.failure_class)
            return
        runtime.active_track_id = None
        await self._broadcast_status(runtime.spec.id)
        self._refresh_status_in_background(runtime)
