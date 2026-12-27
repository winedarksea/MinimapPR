"""Effector driver for Reolink PTZ cameras over their HTTP API.

Chosen with ``transport.driver = "reolink"``. It exists beside the ONVIF driver
because ONVIF on these cameras has no position readback and only continuous
moves, while the HTTP API reports motor positions.

Aiming at a site position needs a calibration that still applies: motor counts
convert to angles, but only the calibration says which way count 0 faces. Manual
moves and centering on a picture point need none.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from minimappr.core.effectors.base import EffectorCapabilities, EffectorCommand, ExecutionResult
from minimappr.core.effectors.closed_loop_slew import PAN_AXIS, TILT_AXIS, ClosedLoopSlew, SlewError
from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.motor_order_sequence import MotorOrderSequence
from minimappr.core.effectors.ptz_calibration_record import CameraPictureSettings, PtzCalibration
from minimappr.core.effectors.ptz_mount_calibration import CalibrationError, direction_to
from minimappr.core.effectors.ptz_view_geometry import PtzOptics, picture_point_offset_deg
from minimappr.core.effectors.reolink_http import (
    PtzDirection,
    ReolinkCameraError,
    ReolinkHttpClient,
    ReolinkPosition,
)
from minimappr.models import Vec3

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReolinkLiveViewConfig:
    # The camera scales the picture itself; 16:9, about 50 kB instead of 630 kB.
    width: int = 896
    height: int = 512


@dataclass(frozen=True, slots=True)
class ReolinkMovementConfig:
    degrees_per_count: float = 360.0 / PAN_AXIS.counts_per_turn
    # Tilt 460 is taken as straight up (90 degrees). Good enough for click-to-center;
    # calibration measures it.
    zenith_tilt_counts: int = 460
    # Holding "up" ends this many seconds of travel below the top: one position
    # read, the wait for the next one, and the Stop.
    hold_up_reaction_seconds: float = 0.7
    # A move in progress already reads the position; status reuses reads this fresh.
    status_reuse_seconds: float = 0.6
    # A read slower than this ends an upward hold, before the motor reaches the top.
    hold_up_read_limit_seconds: float = 0.4
    hold_check_seconds: float = 0.05
    # An unanswered start may already turn the motor, so a hold does not wait longer for it.
    # Answers normally take 0.2 to 0.45 s.
    hold_start_limit_seconds: float = 0.9
    # A start request that was cut short may reach the camera after the Stop that ended it.
    late_start_seconds: float = 1.0
    # At shutdown, unless the motor is known to rest. Below the manager's limit for closing.
    closing_stop_limit_seconds: float = 6.0
    closing_stop_pause_seconds: float = 0.2
    # Tracking, patrol and guard can be switched on in the camera's app at any time.
    self_movement_check_interval_seconds: float = 15.0


_UPWARD = {PtzDirection.UP, PtzDirection.LEFT_UP, PtzDirection.RIGHT_UP}


class ReolinkPtzDriver:
    def __init__(
        self,
        *,
        effector_id: str,
        client: ReolinkHttpClient,
        live_view: ReolinkLiveViewConfig | None = None,
    ) -> None:
        self._effector_id = effector_id
        self._client = client
        self._live_view = live_view or ReolinkLiveViewConfig()
        self._self_movement_sources: list[str] = []
        self._self_movement_checked_monotonic = 0.0
        self._model: str | None = None
        self._armed = False
        self._movement = ReolinkMovementConfig()
        self._optics = PtzOptics()
        self._slew = ClosedLoopSlew(self)
        self._orders = MotorOrderSequence()
        # Repeated by the next status poll, unless the camera was started anew since.
        self._failed_stop_order: int | None = None
        self._start_may_land_until_monotonic = float("-inf")
        self._repeated_stop: asyncio.Task[None] | None = None
        self._is_closing = False
        self._picture: CameraPictureSettings | None = None
        self._position_m: Vec3 | None = None
        self.calibration: PtzCalibration | None = None
        self._motor_count = MotorCountMonitor()
        # A power cut can shift the count unnoticed, so a new connection starts unchecked.
        self.count_checked_since_connect = False
        # Replaced whenever the count may mean other directions than before; a new
        # connection has its own. Sightings are only comparable within one.
        self.count_epoch = object()
        self._count_epoch_of_move: object | None = None

    async def connect(self) -> None:
        await self._client.login()
        # A previous connection, or a server that was killed, may have left it turning:
        # this camera does not stop by itself.
        await self._client.stop()
        self._model = (await self._client.device_info()).get("model")
        await self._check_camera_settings()

    async def _check_camera_settings(self) -> None:
        """Settings that can change in the camera's app and make moves or aims wrong."""
        await self._check_self_movement()
        try:
            self._picture = CameraPictureSettings(*await self._client.picture_flip_and_mirror())
        except ReolinkCameraError as exc:
            if exc.reason not in {"command_refused", "bad_response"}:
                raise
            # Only calibration needs them, and it says so.
            self._picture = None

    async def _check_self_movement(self) -> None:
        sources = await self._client.self_movement_sources()
        self._self_movement_checked_monotonic = time.monotonic()
        if sources and sources != self._self_movement_sources:
            logger.warning(
                "ptz node %s moves on its own (%s); moving it is refused until that is turned off",
                self._effector_id,
                ", ".join(sources),
            )
        self._self_movement_sources = sources

    async def close(self) -> None:
        self._is_closing = True
        try:
            async with asyncio.timeout(self._movement.closing_stop_limit_seconds):
                await self._stop_until_at_rest()
        except TimeoutError:
            logger.error("ptz node %s: Stop was not confirmed before the connection closed", self._effector_id)
        finally:
            self._cancel_repeated_stop()
        await self._client.close()

    async def _stop_until_at_rest(self) -> None:
        """A move that was cut off may have left its Stop unfinished, and nobody sends one after this."""
        while not self._orders.is_rest_confirmed or self._repeated_stop is not None:
            self._cancel_repeated_stop()
            with contextlib.suppress(ReolinkCameraError):
                await self.stop()
            if self._repeated_stop is not None:
                # A start may still land; the next Stop comes after that.
                await asyncio.sleep(max(0.0, self._start_may_land_until_monotonic - time.monotonic()))
            elif not self._orders.is_rest_confirmed:
                await asyncio.sleep(self._movement.closing_stop_pause_seconds)

    async def get_capabilities(self) -> EffectorCapabilities:
        return EffectorCapabilities(
            snapshot_strategies=["reolink_http"],
            selected_snapshot_strategy="reolink_http",
            has_zoom=True,
            extra={"model": self._model, "self_movement_sources": list(self._self_movement_sources), "manual_controls": True},
        )

    # -- calibration -----------------------------------------------------

    def apply_calibration(self, position_m: Vec3 | None, saved_calibration: Any) -> None:
        self._position_m = position_m
        first_time = self.calibration is None
        self.calibration = PtzCalibration.from_config(saved_calibration)
        if first_time and self.calibration is not None and self.calibration.motor_count_shifted:
            # Found by an earlier connection. Later on, this driver knows better than the record.
            self._motor_count.jumped = True

    def calibration_outdated_by(self) -> list[str]:
        if self.calibration is None:
            return []
        changed = self.calibration.outdated_by(position_m=self._position_m, picture=self._picture)
        return [*changed, "motor_count"] if self.motor_count_shifted else changed

    @property
    def motor_count_shifted(self) -> bool:
        return self._motor_count.jumped

    def motor_count_confirmed(self) -> None:
        """A known tag was where the count says, or a new calibration uses the count as it is now."""
        self._motor_count.trust_again()
        self.count_checked_since_connect = True

    def motor_count_refuted(self) -> None:
        self._motor_count.jumped = True
        # Tags recorded so far belong to the count as it was.
        self.count_epoch = object()

    def picture_settings(self) -> CameraPictureSettings:
        if self._picture is None:
            raise CalibrationError("picture_settings_unknown")
        return self._picture

    def survey_angles(self, position: ReolinkPosition, x_fraction: float, y_fraction: float) -> tuple[float, float]:
        """Motor pan and elevation in degrees at which this picture point would be in the middle."""
        if self._picture is not None:
            x_fraction, y_fraction = self._picture.picture_point_as_mounted(x_fraction, y_fraction)
        elevation_deg = self._elevation_deg(position)
        pan_deg, tilt_deg = picture_point_offset_deg(
            x_fraction,
            y_fraction,
            zoom_counts=position.zoom_counts,
            elevation_deg=elevation_deg,
            optics=self._optics,
        )
        return position.pan_counts * self._movement.degrees_per_count + pan_deg, elevation_deg + tilt_deg

    def counts_facing(self, position: ReolinkPosition, x_fraction: float, y_fraction: float) -> tuple[int, int]:
        return self.counts_at(*self.survey_angles(position, x_fraction, y_fraction))

    def counts_at(self, pan_deg: float, elevation_deg: float) -> tuple[int, int]:
        scale = self._movement.degrees_per_count
        return (
            round(pan_deg / scale) % PAN_AXIS.counts_per_turn,
            round(self._movement.zenith_tilt_counts - (90.0 - elevation_deg) / scale),
        )

    def can_reach(self, tilt_counts: int) -> bool:
        return TILT_AXIS.is_reachable(tilt_counts)

    async def turn_to_counts(self, pan_counts: int, tilt_counts: int) -> None:
        with self._one_count_epoch():
            await self._slew.slew_to(pan_counts=pan_counts, tilt_counts=tilt_counts)

    async def full_still(self) -> bytes:
        return await self._client.still_jpeg()

    # -- movement --------------------------------------------------------

    async def arm(self, *, zone_id: str | None = None) -> bool:
        del zone_id
        self._armed = True
        return True

    async def disarm(self) -> bool:
        self._armed = False
        return True

    async def execute(self, command: EffectorCommand) -> ExecutionResult:
        refusal = self.aim_refusal()
        if refusal is not None:
            return refusal
        try:
            direction, _ = direction_to(self.calibration.camera_position_m, command.target_position_m)
        except CalibrationError as exc:
            return ExecutionResult(status="REJECTED", failure_class=exc.reason)
        await self.turn_to_counts(*self.counts_at(*self.calibration.mount.pan_and_elevation(direction)))
        return ExecutionResult(status="COMPLETED")

    def aim_refusal(self) -> ExecutionResult | None:
        """Why no aim at a site position would work now, wherever it is."""
        refusal = self.movement_refusal()
        if refusal is not None:
            return refusal
        if self.calibration is None:
            return ExecutionResult(status="REJECTED", failure_class="not_calibrated")
        outdated_by = self.calibration_outdated_by()
        if outdated_by:
            return ExecutionResult(status="REJECTED", failure_class=f"calibration_outdated:{outdated_by[0]}")
        return None

    def movement_refusal(self) -> ExecutionResult | None:
        if self._self_movement_sources:
            return ExecutionResult(
                status="REJECTED", failure_class=f"camera_moves_itself:{self._self_movement_sources[0]}"
            )
        return None

    async def stop(self) -> None:
        await self._stop(self._orders.next_order())

    async def _stop(self, order: int) -> None:
        async def _give_way_to_a_newer_start() -> None:
            await self._orders.wait_for_newer_start(order, self._movement.hold_start_limit_seconds)
            if self._orders.is_replaced(order):
                raise ReolinkCameraError("superseded")

        # As it is sent: a start that lands later is not stopped by it, however late it is confirmed.
        start_could_land = time.monotonic() < self._start_may_land_until_monotonic
        can_be_overtaken = start_could_land or self._orders.is_start_unanswered
        try:
            await self._client.stop(before_repeat=_give_way_to_a_newer_start)
        except BaseException:
            if not self._orders.is_replaced(order):
                self._failed_stop_order = order
            raise
        if self._orders.has_newer_start(order):
            # The motor turns again or is about to; that move ends with a Stop of its own.
            return
        self._failed_stop_order = None
        self._cancel_repeated_stop()
        if not can_be_overtaken:
            # Otherwise the motor may turn once more, and another Stop follows.
            self._orders.stop_confirmed(order)
            self._motor_count.movement_stopped(time.monotonic())
        elif start_could_land or time.monotonic() < self._start_may_land_until_monotonic:
            self._repeated_stop = asyncio.create_task(self._stop_again(), name=f"ptz-stop-again-{self._effector_id}")

    @property
    def _stop_is_due(self) -> bool:
        return self._failed_stop_order is not None and not self._orders.has_newer_start(self._failed_stop_order)

    async def _repeat_failed_stop(self) -> None:
        try:
            await self._stop(self._failed_stop_order)
        except ReolinkCameraError:
            if self._stop_is_due:
                raise

    async def _stop_again(self) -> None:
        await asyncio.sleep(max(0.0, self._start_may_land_until_monotonic - time.monotonic()))
        # From here on nothing may cancel it, itself included.
        self._repeated_stop = None
        with contextlib.suppress(ReolinkCameraError):
            await self.stop()

    def _cancel_repeated_stop(self) -> None:
        task, self._repeated_stop = self._repeated_stop, None
        if task is not None:
            task.cancel()

    async def start_moving(self, direction: PtzDirection, *, speed: int) -> None:
        if self._is_closing:
            raise ReolinkCameraError("unreachable")
        # This move sends its own Stop; repeating an older one would cut it short.
        self._cancel_repeated_stop()
        self._motor_count.movement_started(speed)
        try:
            with self._orders.start():
                await self._client.start_moving(direction, speed=speed)
        except BaseException:
            self._start_may_land_until_monotonic = time.monotonic() + self._movement.late_start_seconds
            raise

    async def position(self) -> ReolinkPosition:
        """Raises ``position_jumped`` instead of steering by a count that just shifted."""
        position, jumped = await self._read_position()
        # A status poll can be the one that sees the jump, and it does not steer.
        jumped_during_move = self._count_epoch_of_move not in (None, self.count_epoch)
        if jumped or jumped_during_move:
            raise SlewError("position_jumped")
        return position

    @contextlib.contextmanager
    def _one_count_epoch(self) -> Iterator[None]:
        """Around one move, which a shift of the count ends."""
        outer = self._count_epoch_of_move
        self._count_epoch_of_move = outer or self.count_epoch
        try:
            yield
        finally:
            self._count_epoch_of_move = outer

    async def _read_position(self) -> tuple[ReolinkPosition, bool]:
        asked = time.monotonic()
        position = await self._client.position()
        jumped = self._motor_count.observe(position, asked=asked, answered=time.monotonic())
        if jumped:
            self.count_epoch = object()
            logger.error(
                "ptz node %s: the motor count jumped to pan %d, tilt %d; aiming is refused until it is checked",
                self._effector_id,
                position.pan_counts,
                position.tilt_counts,
            )
        return position, jumped

    async def move_until(self, direction: PtzDirection, speed: int, expired: Callable[[], bool]) -> ExecutionResult:
        """Move while ``expired()`` is false, keeping "up" clear of the flip at the top."""
        with self._one_count_epoch():
            return await self._move_until(direction, speed, expired)

    async def _move_until(self, direction: PtzDirection, speed: int, expired: Callable[[], bool]) -> ExecutionResult:
        refusal = self.movement_refusal()
        if refusal is not None:
            return refusal
        going_up = direction in _UPWARD
        at_the_top = ExecutionResult(status="REJECTED", failure_class="target_out_of_range")
        if going_up and not await self._may_go_up(speed):
            return at_the_top
        try:
            async with asyncio.timeout(self._movement.hold_start_limit_seconds):
                await self.start_moving(direction, speed=speed)
            while not expired():
                if going_up:
                    async with asyncio.timeout(self._movement.hold_up_read_limit_seconds):
                        if not await self._may_go_up(speed):
                            return at_the_top
                await asyncio.sleep(self._movement.hold_check_seconds)
        except TimeoutError:
            raise ReolinkCameraError("timeout") from None
        finally:
            await asyncio.shield(self.stop())
        return ExecutionResult(status="COMPLETED")

    async def _may_go_up(self, speed: int) -> bool:
        reaction_counts = TILT_AXIS.rate(speed) * self._movement.hold_up_reaction_seconds
        return (await self.position()).tilt_counts + reaction_counts < TILT_AXIS.highest_counts

    async def center_on_picture_point(self, x_fraction: float, y_fraction: float) -> ExecutionResult:
        refusal = self.movement_refusal()
        if refusal is not None:
            return refusal
        with self._one_count_epoch():
            position = await self.position()
            await self.turn_to_counts(*self.counts_facing(position, x_fraction, y_fraction))
        return ExecutionResult(status="COMPLETED")

    def _elevation_deg(self, position: ReolinkPosition) -> float:
        return 90.0 - (self._movement.zenith_tilt_counts - position.tilt_counts) * self._movement.degrees_per_count

    async def get_status(self) -> dict[str, Any]:
        if self._stop_is_due:
            await self._repeat_failed_stop()
        check_age_seconds = time.monotonic() - self._self_movement_checked_monotonic
        if check_age_seconds > self._movement.self_movement_check_interval_seconds:
            await self._check_camera_settings()
        position = self._client.recent_position(self._movement.status_reuse_seconds)
        if position is None:
            position, _ = await self._read_position()
        return {
            **self._site_direction_status(position),
            "state": "idle",
            "armed": self._armed,
            "pan_deg": round(position.pan_counts * self._movement.degrees_per_count, 1),
            "tilt_deg": round(self._elevation_deg(position), 1),
            "zoom": round(self._optics.magnification(position.zoom_counts), 2),
        }

    def _site_direction_status(self, position: ReolinkPosition) -> dict[str, float]:
        if self.calibration is None or self.calibration_outdated_by():
            return {}
        east, north, up = self.calibration.mount.site_direction(
            position.pan_counts * self._movement.degrees_per_count, self._elevation_deg(position)
        )
        return {
            "bearing_deg": round(math.degrees(math.atan2(east, north)) % 360.0, 1),
            "elevation_deg": round(math.degrees(math.atan2(up, math.hypot(east, north))), 1),
        }

    async def snapshot(self, *, dest_path: Path) -> Path:
        jpeg = await self._client.still_jpeg()

        def _write() -> None:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(jpeg)

        await asyncio.to_thread(_write)
        return dest_path

    async def live_frame(self) -> bytes:
        return await self._client.still_jpeg(width=self._live_view.width, height=self._live_view.height)
