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
from typing import Any, AsyncIterator, Callable, Iterator

from minimappr.core.effectors.base import EffectorCapabilities, EffectorCommand, ExecutionResult
from minimappr.core.effectors.closed_loop_slew import PAN_AXIS, TILT_AXIS, ClosedLoopSlew, SlewError
from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.ptz_calibration_record import CameraPictureSettings, PtzCalibration
from minimappr.core.effectors.ptz_mount_calibration import CalibrationError, direction_to
from minimappr.core.effectors.ptz_view_geometry import PtzOptics, picture_point_offset_deg
from minimappr.core.effectors.reolink_http import (
    PtzDirection,
    ReolinkCameraError,
    ReolinkHttpClient,
    ReolinkPosition,
)
from minimappr.core.effectors.reolink_motor_orders import ReolinkMotorOrdersMixin, ReolinkMovementConfig
from minimappr.core.effectors.upward_move_limit import (
    POSITION_UNKNOWN,
    FinishedUpwardMove,
    UpwardMoveConfig,
    UpwardMoveLimit,
)
from minimappr.models import Vec3

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReolinkLiveViewConfig:
    # The camera scales the picture itself; 16:9, about 50 kB instead of 630 kB.
    width: int = 896
    height: int = 512


_UPWARD = {PtzDirection.UP, PtzDirection.LEFT_UP, PtzDirection.RIGHT_UP}


def _rejected(reason: str) -> ExecutionResult:
    return ExecutionResult(status="REJECTED", failure_class=reason)


def _raise_unless_only_unanswered(reading: asyncio.Task[ReolinkPosition]) -> None:
    """The next one may be answered. A shift of the count ends the move."""
    error = reading.exception()
    if error is not None and not isinstance(error, ReolinkCameraError):
        raise error


class ReolinkPtzDriver(ReolinkMotorOrdersMixin):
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
        self._upward = UpwardMoveConfig()
        self._last_upward_move: FinishedUpwardMove | None = None
        self._optics = PtzOptics()
        self._slew = ClosedLoopSlew(self)
        self._init_motor_orders()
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
        self._motor_count.may_turn_since_before()
        await self._client.stop()
        self._motor_count.movement_stopped(time.monotonic())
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
        await self._stop_for_good()
        await self._client.close()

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
        self._refuse_when_closing()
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

    async def move_until(
        self,
        direction: PtzDirection,
        speed: int,
        expired: Callable[[], bool],
        *,
        begins: Callable[[], None] = lambda: None,
    ) -> ExecutionResult:
        """Move while ``expired()`` is false, keeping "up" clear of the flip at the top.

        ``begins`` is called when nothing speaks against the move any more, right before its start.
        """
        refusal = self.movement_refusal()
        if refusal is not None:
            return refusal
        with self._one_count_epoch():
            if direction in _UPWARD:
                return await self._move_up_until(direction, speed, expired, begins)
            begins()
            async with self._turning(direction, speed, start_limit_seconds=self._movement.hold_start_limit_seconds):
                while not expired():
                    await asyncio.sleep(self._movement.hold_check_seconds)
        return ExecutionResult(status="COMPLETED")

    async def _move_up_until(
        self, direction: PtzDirection, speed: int, expired: Callable[[], bool], begins: Callable[[], None]
    ) -> ExecutionResult:
        config = self._upward
        await self._let_late_stop_finish()
        try:
            async with asyncio.timeout(config.first_position_limit_seconds):
                await self.position()
        except TimeoutError:
            return _rejected(POSITION_UNKNOWN)
        limit = UpwardMoveLimit(self._motor_count, speed=speed, config=config, previous=self._last_upward_move)
        if (reason := limit.why_not_start()) is not None:
            return _rejected(reason)
        begins()
        reading: asyncio.Task[ReolinkPosition] | None = None
        start_limit_seconds = min(self._movement.hold_start_limit_seconds, limit.seconds_left())
        try:
            async with self._turning(direction, speed, start_limit_seconds=start_limit_seconds):
                limit.motor_started()
                try:
                    while not expired():
                        if reading is None or reading.done():
                            if reading is not None:
                                _raise_unless_only_unanswered(reading)
                            reading = asyncio.create_task(self.position())
                        if (reason := limit.why_not_go_on()) is not None:
                            return _rejected(reason)
                        # Not for the answer: the limit and the end of the hold do not wait for it.
                        await asyncio.sleep(self._movement.hold_check_seconds)
                finally:
                    if reading is not None:
                        reading.cancel()
        finally:
            self._last_upward_move = limit.finished()
        return ExecutionResult(status="COMPLETED")

    @contextlib.asynccontextmanager
    async def _turning(self, direction: PtzDirection, speed: int, *, start_limit_seconds: float) -> AsyncIterator[None]:
        await self._let_late_stop_finish()
        try:
            try:
                async with asyncio.timeout(start_limit_seconds):
                    await self.start_moving(direction, speed=speed)
            except TimeoutError:
                raise ReolinkCameraError("timeout") from None
            yield
        finally:
            await asyncio.shield(self.stop())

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
        self._refuse_when_closing()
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
