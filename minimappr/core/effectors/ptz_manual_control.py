"""Manual camera control for ``EffectorManager``: hold-to-move, centering, Stop, live settings."""

from __future__ import annotations

import asyncio
import functools
import time
from typing import Any

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.follow_endings import MANUAL_MOVE
from minimappr.core.effectors.ptz_movement import MovementOwner, NewerMove
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.core.effectors.ptz_runtime import PtzRuntime, ptz_spec_from_node_row
from minimappr.core.effectors.reolink_http import PtzDirection
from minimappr.core.effectors.requesting_page import requesting_page
from minimappr.models import Vec3

MANUAL_SPEEDS: dict[str, int] = {"slow": 2, "normal": 10, "fast": 24}


def _rejected(reason: str) -> ExecutionResult:
    return ExecutionResult(status="REJECTED", failure_class=reason)


class PtzManualControlMixin:
    """Uses the manager's runtimes and movement control.

    Manual moves follow arming. They skip the rate limit and the no-go zones,
    which are about aiming at a site position and have none to check here.
    """

    async def refresh_node(self, node: dict[str, Any]) -> None:
        """Apply saved position, orientation, safety and calibration without reconnecting."""
        runtime = self._runtimes.get(str(node["id"]))
        if runtime is None:
            return
        runtime.spec = ptz_spec_from_node_row(node)
        if runtime.driver is not None:
            runtime.apply_settings_to(runtime.driver)
        await self._broadcast_status(runtime.spec.id)

    def ground_target(self, node_id: str, east_m: float, north_m: float) -> Vec3 | str:
        """A map point at the camera's ground level, or the reason there is none.

        A map click has no height, and the site origin is often far above sea
        level, so height 0 would be meters or hundreds of meters off.
        """
        runtime = self._runtimes.get(node_id)
        if runtime is None:
            return "not_found"
        if runtime.spec.position_m is None:
            return "camera_position_unknown"
        if runtime.spec.height_above_ground_m is None:
            return "camera_height_unknown"
        return (east_m, north_m, runtime.spec.position_m[2] - runtime.spec.height_above_ground_m)

    async def stop_movement(
        self, node_id: str, *, hold_id: str | None = None, press_id: str | None = None
    ) -> ExecutionResult:
        runtime = self._runtimes.get(node_id)
        if runtime is None:
            return ExecutionResult(status="FAILED", failure_class="not_found")
        if press_id is not None and await self._is_repeat_after_newer_move(runtime, press_id, hold_id):
            return _rejected("superseded")
        runtime.cancel_home_return()
        driver = runtime.driver
        result = await self._movements.stop(
            runtime.movement,
            getattr(driver, "stop", None),
            hold_id=hold_id,
            wait_for_rest=getattr(driver, "wait_for_rest", None),
            # With a press on Stop before it, the camera must stop now.
            lets_tap_finish=press_id is None,
        )
        self._refresh_status_in_background(runtime)
        return result

    async def _is_repeat_after_newer_move(self, runtime: PtzRuntime, press_id: str, hold_id: str | None) -> bool:
        """The first copy of a press always stops, also when the ones before it got lost.

        A newer request that has not moved the camera yet may never do so. Until that is known, the
        repeat waits: stopping would end that request, and the first copy is still being carried out.
        """
        presses, started_monotonic = self._stop_presses, time.monotonic()
        first_arrival = presses.earlier_arrival(
            (runtime.spec.id, press_id), arrival=self.next_arrival(), now=started_monotonic
        )
        if first_arrival is None:
            return False
        page, movement = requesting_page.get(), runtime.movement
        while (newer := movement.newer_move_of_another_page(since_arrival=first_arrival, page=page)) != NewerMove.NONE:
            if hold_id is not None and movement.is_new_hold(hold_id):
                # Its start may still arrive, and must not take the camera then.
                movement.ended_hold_ids.append(hold_id)
            if newer == NewerMove.HOLDS_CAMERA:
                return True
            if time.monotonic() - started_monotonic > presses.config.newer_move_wait_seconds:
                return False
            await asyncio.sleep(presses.config.newer_move_check_seconds)
        return False

    async def hold_to_move(
        self, node_id: str, direction: PtzDirection, *, speed: str, hold_id: str, permit: MovementPermit | None = None
    ) -> ExecutionResult:
        """Start moving, or keep moving, while a button is held."""
        runtime = self._runtimes.get(node_id)
        rejection = self._manual_rejection(runtime, "move_until")
        if rejection is not None:
            return rejection
        driver = runtime.driver
        held = permit if permit is not None else self.movement_permit(node_id)
        self.take_camera_to_hold(node_id, held, hold_id)
        return await self._movements.hold(
            runtime.movement,
            hold_id,
            functools.partial(driver.move_until, direction, MANUAL_SPEEDS[speed]),
            on_started=lambda: self._movement_started(runtime),
            refusal=self._permit_check(runtime, held),
        )

    def take_camera_to_hold(self, node_id: str, permit: MovementPermit, hold_id: str) -> None:
        """Only the start of a hold takes the camera, not a repeat, which can be late."""
        runtime = self._runtimes.get(node_id)
        if runtime is not None and runtime.movement.is_new_hold(hold_id):
            self.take_camera(node_id, permit, owner=MovementOwner.MANUAL, reason=MANUAL_MOVE, hold_id=hold_id)

    async def center_on_picture_point(
        self, node_id: str, x_fraction: float, y_fraction: float, *, permit: MovementPermit | None = None
    ) -> ExecutionResult:
        runtime = self._runtimes.get(node_id)
        rejection = self._manual_rejection(runtime, "center_on_picture_point")
        if rejection is not None:
            return rejection
        driver = runtime.driver
        result = await self._movements.run(
            runtime.movement,
            MovementOwner.MANUAL,
            lambda: driver.center_on_picture_point(x_fraction, y_fraction),
            on_started=lambda: self._movement_started(runtime),
            refusal=self._permit_check_of_person(runtime, permit, MovementOwner.MANUAL, MANUAL_MOVE),
        )
        self._refresh_status_in_background(runtime)
        return result

    def _manual_rejection(self, runtime: PtzRuntime | None, driver_method: str) -> ExecutionResult | None:
        if runtime is None or runtime.driver is None:
            return ExecutionResult(status="FAILED", failure_class="not_found")
        if runtime.spec.safety.require_arm_for_action and not runtime.armed:
            return _rejected("interlock:disarmed")
        if not hasattr(runtime.driver, driver_method):
            return _rejected("manual_control_unsupported")
        # Asked before starting: a hold answers at once, so a refusal inside the
        # move would reach only a second request, and a short tap sends just one.
        driver_refusal = getattr(runtime.driver, "movement_refusal", None)
        return driver_refusal() if driver_refusal is not None else None

    def _movement_started(self, runtime: PtzRuntime) -> None:
        runtime.cancel_home_return()
        movement_task = runtime.movement.task

        async def _report_while_moving() -> None:
            while movement_task is not None and not movement_task.done():
                await self._connections.refresh_status(runtime)
                await self._broadcast_status(runtime.spec.id)
                await asyncio.wait({movement_task}, timeout=self._config.moving_status_interval_seconds)
            await self._connections.refresh_status(runtime)
            await self._broadcast_status(runtime.spec.id)

        report_task = asyncio.create_task(_report_while_moving(), name=f"ptz-moving-status-{runtime.spec.id}")
        runtime.background_tasks.add(report_task)
        report_task.add_done_callback(runtime.background_tasks.discard)
