"""Connects, polls and shuts down one camera's driver on behalf of ``EffectorManager``."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Awaitable, Callable

from minimappr.core.effectors.base import Effector
from minimappr.core.effectors.error_redaction import describe_error_safely, short_failure_reason
from minimappr.core.effectors.follow_endings import CAMERA_RECONNECTED
from minimappr.core.effectors.ptz_runtime import PtzRuntime
from minimappr.core.effectors.shared_live_frame import SharedLiveFrame
from minimappr.models import PtzStatus

if TYPE_CHECKING:
    from minimappr.core.effectors.registry import EffectorManagerConfig

logger = logging.getLogger(__name__)


def describe_camera_error(runtime: PtzRuntime, exc: BaseException) -> str:
    return describe_error_safely(exc, secrets=runtime.spec.secrets)


class PtzConnectionKeeper:
    def __init__(
        self,
        config: "EffectorManagerConfig",
        *,
        build_driver: Callable[..., Effector | None],
        end_movement: Callable[[PtzRuntime], Awaitable[None]],
    ) -> None:
        self._config = config
        self._build_driver = build_driver
        self._end_movement = end_movement

    def should_reconnect(self, runtime: PtzRuntime) -> bool:
        driver_is_stuck = runtime.consecutive_status_failures >= self._config.status_failures_before_reconnect
        return (
            (runtime.driver is None or driver_is_stuck)
            and not runtime.slewing
            and not runtime.connecting
            and time.monotonic() >= runtime.next_connect_attempt_monotonic
        )

    async def try_connect(self, runtime: PtzRuntime) -> None:
        """Connect a new driver and swap it in; on failure keep the old one and back off."""
        if runtime.shut_down:
            return
        runtime.connecting = True
        try:
            await self._connect(runtime)
        finally:
            runtime.connecting = False

    async def _connect(self, runtime: PtzRuntime) -> None:
        try:
            driver = self._build_driver(runtime.spec, snapshot_dir=self._config.snapshot_dir)
        except (TypeError, ValueError) as exc:
            # Such as a port that is no number: it must not keep the server from starting.
            logger.warning("ptz node %s has unusable settings: %s", runtime.spec.id, describe_camera_error(runtime, exc))
            driver = None
        if driver is None:
            runtime.connect_failure_reason = "driver_not_configured"
            return
        try:
            await asyncio.wait_for(driver.connect(), timeout=self._config.connect_timeout_seconds)
        except BaseException as exc:
            await self._close_driver(runtime, driver)
            if not isinstance(exc, Exception):
                raise
            runtime.connect_failure_reason = short_failure_reason(exc)
            runtime.connect_retry_delay_seconds = min(
                self._config.max_reconnect_delay_seconds,
                max(self._config.status_poll_interval_seconds, runtime.connect_retry_delay_seconds * 2.0),
            )
            runtime.next_connect_attempt_monotonic = time.monotonic() + runtime.connect_retry_delay_seconds
            logger.warning(
                "ptz node %s failed to connect (next attempt in %.0f s): %s",
                runtime.spec.id,
                runtime.connect_retry_delay_seconds,
                describe_camera_error(runtime, exc),
            )
            return
        previous_driver = runtime.driver
        move_was_running = await self._end_movements(runtime)
        if previous_driver is not None and not runtime.shut_down:
            # Before anybody can move the new one: its last Stops would halt that move.
            await self._close_driver(runtime, previous_driver)
            move_was_running = await self._end_movements(runtime) or move_was_running
        if runtime.shut_down:
            await self._close_driver(runtime, driver)
            return
        # Also between two aims. The person asked for the camera as it was connected then.
        runtime.movement.end_follow(CAMERA_RECONNECTED)
        # The settings may have changed while it was connecting.
        runtime.apply_settings_to(driver)
        driver.on_motor_started = runtime.movement.motor_was_started
        runtime.driver = driver
        runtime.connect_failure_reason = None
        runtime.connect_retry_delay_seconds = 0.0
        runtime.next_connect_attempt_monotonic = 0.0
        runtime.consecutive_status_failures = 0
        if runtime.live_frame is not None:
            runtime.live_frame.close()
        runtime.live_frame = (
            SharedLiveFrame(driver.live_frame, max_age_seconds=self._config.live_frame_max_age_seconds)
            if hasattr(driver, "live_frame")
            else None
        )
        if move_was_running and hasattr(driver, "stop"):
            # The old connection was failing, so its Stop may not have arrived.
            with contextlib.suppress(Exception):
                await driver.stop()
        await self.refresh_status(runtime)

    async def _end_movements(self, runtime: PtzRuntime) -> bool:
        """Those that started while this was connecting; their Stop needs the driver they run on."""
        self.prepare_to_close(runtime)
        was_moving = runtime.slewing
        while runtime.slewing:
            await self._end_movement(runtime)
        return was_moving

    def prepare_to_close(self, runtime: PtzRuntime) -> None:
        """From here on a movement ends without waiting for its Stop, which closing the driver sends."""
        prepare = getattr(runtime.driver, "prepare_to_close", None)
        if prepare is not None:
            prepare()

    async def refresh_status(self, runtime: PtzRuntime) -> None:
        """Ask the camera for its status and remember the answer."""
        driver = runtime.driver
        if driver is None:
            return
        node_id = runtime.spec.id
        runtime.last_status_question += 1
        question = runtime.last_status_question
        try:
            raw = await asyncio.wait_for(driver.get_status(), timeout=self._config.status_timeout_seconds)
        except Exception as exc:
            logger.debug("ptz node %s get_status failed: %s", node_id, describe_camera_error(runtime, exc))
            raw = {"state": "error", "failure_reason": short_failure_reason(exc)}
        if question < runtime.last_answered_status_question:
            return
        runtime.last_answered_status_question = question
        state = raw.get("state", "offline")
        if state == "error":
            runtime.consecutive_status_failures += 1
        else:
            runtime.consecutive_status_failures = 0
        previous_seen_ns = runtime.camera_status.last_seen_ns if runtime.camera_status is not None else None
        runtime.camera_status = PtzStatus(
            node_id=node_id,
            state=state,
            pan_deg=raw.get("pan_deg"),
            tilt_deg=raw.get("tilt_deg"),
            bearing_deg=raw.get("bearing_deg"),
            elevation_deg=raw.get("elevation_deg"),
            zoom=raw.get("zoom"),
            last_seen_ns=previous_seen_ns if state == "error" else time.time_ns(),
            active_track_id=raw.get("active_track_id"),
            failure_reason=raw.get("failure_reason"),
        )

    async def shut_down(self, runtime: PtzRuntime, *, limit_seconds: float) -> None:
        runtime.shut_down = True
        runtime.cancel_home_return()
        for task in list(runtime.background_tasks):
            task.cancel()
        if runtime.live_frame is not None:
            runtime.live_frame.close()
        driver, runtime.driver = runtime.driver, None
        if driver is not None:
            await self._close_driver(runtime, driver, limit_seconds=limit_seconds)

    async def _close_driver(
        self, runtime: PtzRuntime, driver: Effector, *, limit_seconds: float | None = None
    ) -> None:
        close = getattr(driver, "close", None)
        if close is None:
            return
        if limit_seconds is None:
            limit_seconds = self._config.closing_limit_seconds
        try:
            await asyncio.wait_for(close(), timeout=limit_seconds)
        except Exception as exc:
            logger.debug("ptz node %s driver close failed: %s", runtime.spec.id, describe_camera_error(runtime, exc))
