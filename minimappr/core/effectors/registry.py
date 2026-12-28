"""EffectorManager: optional PTZ capability driver (lifecycle + status broadcast).

Template: ``FederationCoordinator`` (core/federation.py) — an optional subsystem
that is fully dormant (no background work) when unconfigured, and activates
without a restart once the first PTZ-capable node is registered.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from minimappr.core.effectors.automatic_aim import AutomaticAimConfig, AutomaticAimWorkers
from minimappr.core.effectors.base import EffectorCommand, ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.ptz_automatic_control import PtzAutomaticControlMixin
from minimappr.core.effectors.ptz_capture import PtzCaptureMixin
from minimappr.core.effectors.ptz_calibration_control import PtzCalibrationControlMixin
from minimappr.core.effectors.ptz_connection import PtzConnectionKeeper, describe_camera_error
from minimappr.core.effectors.follow_control import PtzFollowControlMixin
from minimappr.core.effectors.follow_endings import (
    CAMERA_RECONNECTED,
    CAMERA_REMOVED,
    CAMERA_REPLACED,
    DISARMED,
    MANUAL_MOVE,
    SERVER_SHUTDOWN,
)
from minimappr.core.effectors.follow_session import FollowConfig, FollowSession
from minimappr.core.effectors.ptz_movement import HELD_BY_FOLLOW_REASON, MovementOwner, PtzMovementControl
from minimappr.core.effectors.ptz_movement_permit import MovementPermit, PtzMovementPermitMixin
from minimappr.core.effectors.ptz_manual_control import PtzManualControlMixin
from minimappr.core.effectors.ptz_requested_aim import PtzRequestedAimMixin
from minimappr.core.effectors.ptz_runtime import (
    PtzNodeSpec,
    PtzRuntime,
    build_ptz_driver as _build_driver,
    ptz_spec_from_node_row,
)
from minimappr.core.effectors.stop_presses import StopPresses
from minimappr.interfaces import StorageBackend
from minimappr.models import NodeCapability, NodeSafetyConfig, PtzStatus, Vec3

logger = logging.getLogger(__name__)

LiveCallback = Callable[[dict], Awaitable[None]]
TargetZoneResolver = Callable[[Vec3], Awaitable[set[str]]]


@dataclass(slots=True)
class EffectorManagerConfig:
    snapshot_dir: Path
    min_slew_interval_seconds: float = 3.0
    status_poll_interval_seconds: float = 5.0
    slew_dwell_seconds: float = 10.0
    manual_hold_seconds: float = 120.0
    # Status refresh while the camera moves, for the live angle readout.
    moving_status_interval_seconds: float = 0.3
    connect_timeout_seconds: float = 15.0
    status_timeout_seconds: float = 8.0
    # For everything that ends a camera's use: its movement, Follow, the last Stops and the logout.
    closing_limit_seconds: float = 8.0
    # Status failures in a row before the driver is rebuilt: an ONVIF session can
    # stop working for good while the camera itself is fine.
    status_failures_before_reconnect: int = 3
    # Reconnect delay doubles up to this. A camera locks its account after a few
    # wrong passwords, so a bad login must not be retried on every poll.
    max_reconnect_delay_seconds: float = 300.0
    live_frame_max_age_seconds: float = 0.1
    automatic_aim: AutomaticAimConfig = field(default_factory=AutomaticAimConfig)
    follow: FollowConfig = field(default_factory=FollowConfig)


class EffectorManager(
    PtzMovementPermitMixin,
    PtzManualControlMixin,
    PtzRequestedAimMixin,
    PtzCalibrationControlMixin,
    PtzAutomaticControlMixin,
    PtzFollowControlMixin,
    PtzCaptureMixin,
):
    def __init__(
        self,
        *,
        storage: StorageBackend,
        live_callback: LiveCallback | None,
        config: EffectorManagerConfig,
    ) -> None:
        self._storage = storage
        self._live_callback = live_callback
        self._config = config
        self._connections = PtzConnectionKeeper(
            config,
            build_driver=lambda spec, *, snapshot_dir: _build_driver(spec, snapshot_dir=snapshot_dir),
            end_movement=lambda runtime: self._movements.end_current(runtime.movement, CAMERA_RECONNECTED),
        )
        self._movements = PtzMovementControl(manual_hold_seconds=config.manual_hold_seconds)
        self._automatic_aim = AutomaticAimWorkers(self, storage=storage, config=config.automatic_aim)
        self._runtimes: dict[str, PtzRuntime] = {}
        self._lock = asyncio.Lock()
        self._arrivals = itertools.count(1)
        self._stop_presses = StopPresses()
        self._poll_task: asyncio.Task[None] | None = None
        self._target_zone_resolver: TargetZoneResolver | None = None

    @property
    def enabled(self) -> bool:
        return len(self._runtimes) > 0

    async def start(self) -> None:
        nodes = await self._storage.list_nodes()
        specs = [
            ptz_spec_from_node_row(row)
            for row in nodes
            if NodeCapability.PTZ_CAMERA.value in {str(capability) for capability in row.get("capabilities", [])}
        ]
        # Together, so several unreachable cameras cost one timeout, not one each.
        await asyncio.gather(*(self._connect_and_register_runtime(spec, persist=False) for spec in specs))
        self._ensure_poll_task()

    async def stop(self) -> None:
        deadline = self._closing_deadline()
        for runtime in self._runtimes.values():
            runtime.movement.end_follow(SERVER_SHUTDOWN)
            self._connections.prepare_to_close(runtime)
        async with _half_of_the_time_until(deadline):
            await asyncio.gather(self._automatic_aim.stop(), self._end_poll_task())
        async with self._lock:
            runtimes = list(self._runtimes.values())
        await asyncio.gather(*(self._shut_down(runtime, SERVER_SHUTDOWN, deadline) for runtime in runtimes))

    def _closing_deadline(self) -> float:
        return asyncio.get_running_loop().time() + self._config.closing_limit_seconds

    async def _end_poll_task(self) -> None:
        task, self._poll_task = self._poll_task, None
        if task is not None:
            task.cancel()
            await asyncio.wait({task})

    async def register_node(self, node: dict[str, Any]) -> PtzNodeSpec:
        spec = ptz_spec_from_node_row(node)
        await self._connect_and_register_runtime(spec, persist=True)
        self._ensure_poll_task()
        return spec

    def set_target_zone_resolver(self, resolver: TargetZoneResolver | None) -> None:
        self._target_zone_resolver = resolver

    async def detach(self, node_id: str) -> bool:
        async with self._lock:
            runtime = self._runtimes.pop(node_id, None)
            registry_empty = not self._runtimes
        deadline = self._closing_deadline()
        if runtime is not None:
            self._connections.prepare_to_close(runtime)
        async with _half_of_the_time_until(deadline):
            await self._automatic_aim.end_camera(node_id)
        if runtime is not None:
            await self._shut_down(runtime, CAMERA_REMOVED, deadline)
        await self._broadcast_status(node_id)
        if registry_empty:
            # Back to fully dormant: no PTZ nodes means no background work.
            await self._end_poll_task()
        return runtime is not None

    async def list_status(self) -> list[PtzStatus]:
        """Last known status of every camera; never waits on a camera."""
        async with self._lock:
            return [runtime.current_status() for runtime in self._runtimes.values()]

    async def get_status(self, node_id: str) -> PtzStatus | None:
        runtime = self._runtimes.get(node_id)
        return runtime.current_status() if runtime is not None else None

    async def get_capabilities(self, node_id: str) -> dict[str, Any] | None:
        runtime = self._runtimes.get(node_id)
        if runtime is None or runtime.driver is None:
            return None
        try:
            caps = await runtime.driver.get_capabilities()
        except Exception as exc:
            logger.debug("ptz node %s get_capabilities failed: %s", node_id, describe_camera_error(runtime, exc))
            return None
        return {
            "movement_strategies": caps.movement_strategies,
            "selected_movement_strategy": caps.selected_movement_strategy,
            "snapshot_strategies": caps.snapshot_strategies,
            "selected_snapshot_strategy": caps.selected_snapshot_strategy,
            "has_zoom": caps.has_zoom,
            "extra": caps.extra,
        }

    async def get_safety(self, node_id: str) -> NodeSafetyConfig | None:
        runtime = self._runtimes.get(node_id)
        if runtime is not None:
            return runtime.spec.safety
        row = await self._storage.get_node_by_id(node_id)
        if row is None:
            return None
        return NodeSafetyConfig.model_validate(row.get("safety") or {})

    async def update_safety(
        self,
        node_id: str,
        safety: NodeSafetyConfig,
    ) -> NodeSafetyConfig | None:
        if not await self._storage.update_node_operator_fields(node_id, safety=safety.model_dump(mode="json")):
            return None
        runtime = self._runtimes.get(node_id)
        if runtime is not None:
            runtime.spec.safety = safety
        await self._broadcast_status(node_id)
        return safety

    async def arm(self, node_id: str, *, zone_id: str | None = None) -> ExecutionResult:
        runtime = self._runtimes.get(node_id)
        if runtime is None or runtime.driver is None:
            return ExecutionResult(status="FAILED", failure_class="not_found")
        try:
            accepted = await runtime.driver.arm(zone_id=zone_id)
        except Exception as exc:
            logger.warning("ptz node %s arm failed: %s", node_id, describe_camera_error(runtime, exc))
            return ExecutionResult(status="FAILED", failure_class=short_failure_reason(exc))
        if accepted:
            runtime.armed = True
        await self._broadcast_status(node_id)
        if not accepted:
            return ExecutionResult(status="REJECTED", failure_class="driver_refused")
        return ExecutionResult(status="COMPLETED")

    async def disarm(self, node_id: str) -> ExecutionResult:
        runtime = self._runtimes.get(node_id)
        if runtime is None or runtime.driver is None:
            return ExecutionResult(status="FAILED", failure_class="not_found")
        runtime.cancel_home_return()
        await self._movements.end_current(runtime.movement, DISARMED)
        try:
            accepted = await runtime.driver.disarm()
        except Exception as exc:
            logger.warning("ptz node %s disarm failed: %s", node_id, describe_camera_error(runtime, exc))
            return ExecutionResult(status="FAILED", failure_class=short_failure_reason(exc))
        if accepted:
            runtime.armed = False
            # One can have begun while the driver was asked.
            await self._movements.end_current(runtime.movement, DISARMED)
        await self._broadcast_status(node_id)
        if not accepted:
            return ExecutionResult(status="REJECTED", failure_class="driver_refused")
        return ExecutionResult(status="COMPLETED")

    async def slew_to_target(
        self,
        node_id: str,
        target_pos: Vec3,
        *,
        track_id: str | None = None,
        detection_id: str | None = None,
        execution_id: str | None = None,
        owner: MovementOwner = MovementOwner.AUTOMATIC,
        returns_home: bool = True,
        arrival: int | None = None,
        on_started: Callable[[], None] | None = None,
        permit: MovementPermit | None = None,
        follow: FollowSession | None = None,
    ) -> ExecutionResult:
        """``permit``: the camera as a person's request found it; without one, as it is now.

        ``arrival``: the place of a rule's cue among those requests.
        """
        runtime = self._runtimes.get(node_id)
        if runtime is None or runtime.driver is None:
            return ExecutionResult(
                status="FAILED",
                execution_id=execution_id or uuid.uuid4().hex,
                failure_class="not_found",
            )

        if owner >= MovementOwner.MANUAL and follow is None:
            permit_refusal = self._permit_check_of_person(runtime, permit, owner, MANUAL_MOVE)
        else:
            permit = permit or self._permit_of_cue(node_id, arrival)
            permit_refusal = self._permit_check(runtime, permit)
        rejection = permit_refusal()
        if rejection is None and owner == MovementOwner.AUTOMATIC and runtime.movement.follow is not None:
            rejection = HELD_BY_FOLLOW_REASON
        rejection = rejection or await self._check_interlocks(runtime, target_pos)
        if rejection is not None:
            logger.info("ptz node %s slew rejected: %s", node_id, rejection)
            return ExecutionResult(
                status="REJECTED",
                execution_id=execution_id or uuid.uuid4().hex,
                failure_class=rejection,
            )

        command = EffectorCommand(target_position_m=target_pos, track_id=track_id, detection_id=detection_id)
        driver = runtime.driver

        def _started() -> None:
            self._movement_started(runtime)
            if on_started is not None:
                on_started()

        result = await self._movements.run(
            runtime.movement, owner, lambda: driver.execute(command), on_started=_started, refusal=permit_refusal,
            follow=follow,
        )
        if execution_id is not None:
            result.execution_id = execution_id
        if result.status == "COMPLETED":
            runtime.last_slew_ns = time.time_ns()
            runtime.active_track_id = track_id
            # A person who aimed the camera wants it to stay there.
            if owner == MovementOwner.AUTOMATIC and returns_home:
                self._schedule_home_return(runtime, permit)
        await self._broadcast_status(node_id)
        self._refresh_status_in_background(runtime)
        return result

    # ------------------------------------------------------------------

    async def _check_interlocks(self, runtime: PtzRuntime, target_pos: Vec3) -> str | None:
        """Pre-execution safety gate for camera movement commands. Reasons that stay come first."""
        safety = runtime.spec.safety
        if safety.require_arm_for_action and not runtime.armed:
            return "interlock:disarmed"

        if safety.no_go_zone_ids and self._target_zone_resolver is not None:
            target_zone_ids = await self._target_zone_resolver(target_pos)
            no_go_ids = {zone_id.strip().lower() for zone_id in safety.no_go_zone_ids}
            if {zone_id.strip().lower() for zone_id in target_zone_ids} & no_go_ids:
                return "interlock:no_go_zone"

        if runtime.seconds_until_next_slew(self._config.min_slew_interval_seconds) > 0.0:
            return "rate_limited"
        return None

    async def _connect_and_register_runtime(self, spec: PtzNodeSpec, *, persist: bool) -> None:
        if persist:
            await self._storage.update_node_operator_fields(
                spec.id,
                transport=spec.transport,
                safety=spec.safety.model_dump(mode="json"),
                metadata=spec.metadata,
            )

        # Known before it is connected, which can take a while: a node edit or deletion in
        # the meantime must reach it. ``connecting`` keeps the status poll from connecting too.
        runtime = PtzRuntime(spec=spec, connecting=True)
        async with self._lock:
            replaced = self._runtimes.get(spec.id)
            self._runtimes[spec.id] = runtime
        # The old driver stops the camera and logs out before the new one connects.
        if replaced is not None:
            # At once, before the cues of its queue are ended.
            replaced.movement.end_follow(CAMERA_REPLACED)
            self._connections.prepare_to_close(replaced)
            deadline = self._closing_deadline()
            async with _half_of_the_time_until(deadline):
                await self._automatic_aim.end_camera(spec.id)
            await self._shut_down(replaced, CAMERA_REPLACED, deadline)
            # Only to say why it ended.
            runtime.latest_follow = replaced.latest_follow
        await self._connections.try_connect(runtime)
        await self._broadcast_status(spec.id)

    async def _shut_down(self, runtime: PtzRuntime, reason: str, deadline: float) -> None:
        async with _half_of_the_time_until(deadline):
            await self._movements.end_current(runtime.movement, reason)
            if runtime.latest_follow is not None:
                # Its last aim halts the camera, which needs the driver.
                await asyncio.wait({runtime.latest_follow.ended})
        await self._connections.shut_down(runtime, limit_seconds=deadline - asyncio.get_running_loop().time())

    def _ensure_poll_task(self) -> None:
        if not self._runtimes:
            return
        if self._poll_task is not None and not self._poll_task.done():
            return
        self._poll_task = asyncio.create_task(self._poll_loop(), name="ptz-status-poll")

    async def _poll_loop(self) -> None:
        polls: list[tuple[PtzRuntime, asyncio.Task[None]]] = []
        try:
            while True:
                await asyncio.sleep(self._config.status_poll_interval_seconds)
                # Not all together: a camera that does not answer would hold up the next poll of the others.
                polls = [(runtime, poll) for runtime, poll in polls if not poll.done()]
                for runtime in list(self._runtimes.values()):
                    if any(polled is runtime for polled, _ in polls):
                        continue
                    name = f"ptz-status-poll-{runtime.spec.id}"
                    polls.append((runtime, asyncio.create_task(self._poll_and_report(runtime), name=name)))
        finally:
            for _, poll in polls:
                poll.cancel()
            await asyncio.gather(*(poll for _, poll in polls), return_exceptions=True)

    async def _poll_once(self) -> None:
        """One poll of every camera, until each answered or ran out of time."""
        await asyncio.gather(*(self._poll_and_report(runtime) for runtime in list(self._runtimes.values())))

    async def _poll_and_report(self, runtime: PtzRuntime) -> None:
        try:
            await self._poll_runtime(runtime)
        except Exception as exc:
            # One bad driver must never end the polls.
            logger.warning("ptz node %s status poll failed: %s", runtime.spec.id, describe_camera_error(runtime, exc))

    async def _poll_runtime(self, runtime: PtzRuntime) -> None:
        if runtime.driver is not None:
            await self._connections.refresh_status(runtime)
            await self._remember_motor_count_state(runtime)
        if self._connections.should_reconnect(runtime):
            await self._connections.try_connect(runtime)
        await self._broadcast_status(runtime.spec.id)

    def _refresh_status_in_background(self, runtime: PtzRuntime) -> None:
        async def _refresh_and_broadcast() -> None:
            await self._connections.refresh_status(runtime)
            await self._broadcast_status(runtime.spec.id)

        task = asyncio.create_task(_refresh_and_broadcast(), name=f"ptz-status-refresh-{runtime.spec.id}")
        runtime.background_tasks.add(task)
        task.add_done_callback(runtime.background_tasks.discard)

    async def _broadcast_status(self, node_id: str) -> None:
        if self._live_callback is None:
            return
        runtime = self._runtimes.get(node_id)
        if runtime is None:
            payload = {
                "type": "node_capability_status",
                "node_id": node_id,
                "effector_id": node_id,
                "capability": "ptz_camera",
                "status": {"state": "deleted"},
                "state": "deleted",
            }
        else:
            status = runtime.current_status()
            status_payload = status.model_dump(mode="json")
            payload = {
                "type": "node_capability_status",
                "node_id": node_id,
                "effector_id": node_id,
                "capability": "ptz_camera",
                "status": status_payload,
                **status_payload,
            }
        try:
            await self._live_callback(payload)
        except Exception:
            logger.debug("ptz status broadcast failed for %s", node_id, exc_info=True)


@contextlib.asynccontextmanager
async def _half_of_the_time_until(deadline: float) -> AsyncIterator[None]:
    """Goes on without what takes longer, so that time is left to stop the motor and log out."""
    now = asyncio.get_running_loop().time()
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout_at(now + max(0.0, deadline - now) / 2.0):
            yield
