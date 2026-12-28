"""Starting and stopping the motor of a Reolink camera, which turns on until it obeys a Stop.

Part of ``ReolinkPtzDriver``. The camera is at rest only when it confirmed a Stop that was sent
after everything else it may have been told, however late that arrived.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from minimappr.core.effectors.closed_loop_slew import PAN_AXIS, TILT_AXIS
from minimappr.core.effectors.given_up_starts import GivenUpStarts
from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.motor_order_sequence import MotorOrderSequence
from minimappr.core.effectors.reolink_http import (
    PtzDirection,
    ReolinkCameraError,
    ReolinkHttpClient,
    ReolinkPosition,
)
from minimappr.core.effectors.upward_move_limit import (
    UPWARD,
    UpwardMoveConfig,
    UpwardMoveLimit,
    UpwardMoveRefused,
)
from minimappr.core.effectors.upward_reach import UpwardReach

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReolinkMovementConfig:
    degrees_per_count: float = 360.0 / PAN_AXIS.counts_per_turn
    # Tilt 460 is taken as straight up (90 degrees). Good enough for click-to-center;
    # calibration measures it.
    zenith_tilt_counts: int = 460
    # A move in progress already reads the position; status reuses reads this fresh.
    status_reuse_seconds: float = 0.6
    hold_check_seconds: float = 0.05
    # An unanswered start may already turn the motor, so a hold does not wait longer for it.
    # Answers normally take 0.2 to 0.45 s.
    hold_start_limit_seconds: float = 0.9
    # A start that was given up may still land. So long after it comes a further Stop, then at
    # twice the distance and so on. The position is read as often, to see a turn at once.
    late_start_seconds: float = 1.0
    # Given up on after this, unless the camera was out of reach for longer than half of it.
    late_start_watch_seconds: float = 15.0
    # A new move lets such a Stop finish, or the camera could obey it after the start.
    late_stop_answer_limit_seconds: float = 0.4
    # From a person's Stop until it says that the camera did not confirm it.
    rest_confirmation_limit_seconds: float = 7.5
    # Between two readings that show whether it rests. The slowest turn makes 2 to 3 counts in it.
    rest_reading_interval_seconds: float = 0.2
    # At shutdown, unless the motor is known to rest. Below the manager's limit for closing.
    closing_stop_limit_seconds: float = 6.5
    closing_stop_pause_seconds: float = 0.2
    # Tracking, patrol and guard can be switched on in the camera's app at any time.
    self_movement_check_interval_seconds: float = 15.0


class ReolinkMotorOrdersMixin:
    _effector_id: str
    _client: ReolinkHttpClient
    _movement: ReolinkMovementConfig
    _motor_count: MotorCountMonitor

    def _init_motor_orders(self) -> None:
        self._upward = UpwardMoveConfig()
        self._upward_reach = UpwardReach(TILT_AXIS)
        self._upward_watch: asyncio.Task[None] | None = None
        # Why the last upward move was stopped before anybody asked for it.
        self.upward_move_ended_by: str | None = None
        self._orders = MotorOrderSequence()
        # Called when the camera has accepted a start.
        self.on_motor_started: Callable[[], None] = lambda: None
        self._given_up_starts = GivenUpStarts()
        # Repeated by the next status poll, unless the camera was started anew since.
        self._failed_stop_order: int | None = None
        self._late_start_watch: asyncio.Task[None] | None = None
        self._late_stop: asyncio.Task[None] | None = None
        self._resting_read: asyncio.Task[None] | None = None
        self._closing = asyncio.Event()

    async def _read_position(self) -> tuple[ReolinkPosition, bool]:
        raise NotImplementedError

    # -- start -----------------------------------------------------------

    async def start_moving(self, direction: PtzDirection, *, speed: int) -> None:
        self._refuse_when_closing()
        await self._let_late_stop_finish()
        self._refuse_when_closing()
        limit = self._upward_limit(speed) if direction in UPWARD else None
        if limit is not None and (reason := limit.why_not_start()) is not None:
            raise UpwardMoveRefused(reason)
        self._cancel_resting_read()
        self._end_upward_watch()
        self._motor_count.movement_started(speed, direction, now=time.monotonic())
        try:
            with self._orders.start():
                if limit is not None:
                    self._upward_watch = asyncio.create_task(
                        self._stop_at_upward_limit(limit), name=f"ptz-upward-limit-{self._effector_id}"
                    )
                await self._client.start_moving(direction, speed=speed, send=self._given_up_starts.send)
            self._motor_count.start_accepted()
            if limit is not None:
                limit.motor_started()
            self.on_motor_started()
        finally:
            if self._given_up_starts.may_land and self._late_start_watch is None and not self._closing.is_set():
                self._late_start_watch = asyncio.create_task(
                    self._watch_for_late_starts(), name=f"ptz-late-start-{self._effector_id}"
                )

    # -- up --------------------------------------------------------------

    def _upward_limit(self, speed: int) -> UpwardMoveLimit:
        return UpwardMoveLimit(self._motor_count, speed=speed, config=self._upward, reach=self._upward_reach)

    async def _stop_at_upward_limit(self, limit: UpwardMoveLimit) -> None:
        """Beside whatever ordered the move, which may be waiting for a late answer."""
        while (reason := limit.why_not_go_on()) is None:
            await asyncio.sleep(self._upward.check_seconds)
        self.upward_move_ended_by, self._upward_watch = reason, None
        # A failed one is repeated by the next status read, and whoever ordered the move sends its own.
        with contextlib.suppress(ReolinkCameraError):
            await self.stop()

    def _end_upward_watch(self) -> None:
        self.upward_move_ended_by = None
        if self._upward_watch is not None:
            self._upward_watch.cancel()
            self._upward_watch = None

    @property
    def was_stopped_below_top(self) -> bool:
        return self.upward_move_ended_by is not None

    async def wait_until_up_is_safe(self, speed: int) -> None:
        """For an aim, whose own last move may not show in the position yet."""
        deadline = time.monotonic() + self._upward.clear_limit_seconds
        limit = self._upward_limit(speed)
        while (reason := limit.why_not_start()) is not None:
            if not limit.is_height_uncertain() or time.monotonic() >= deadline:
                raise UpwardMoveRefused(reason)
            await asyncio.sleep(self._upward.clear_check_seconds)
            await self._read_position()

    def _refuse_when_closing(self) -> None:
        if self._closing.is_set():
            raise ReolinkCameraError("unreachable")

    async def _let_late_stop_finish(self) -> None:
        if self._late_stop is not None and not self._late_stop.done():
            await asyncio.wait({self._late_stop}, timeout=self._movement.late_stop_answer_limit_seconds)
            self._late_stop.cancel()

    async def _watch_for_late_starts(self) -> None:
        """Stops the motor when a start that was given up lands after the Stop that followed it."""
        pause_seconds = stop_distance_seconds = self._movement.late_start_seconds
        next_stop_monotonic = time.monotonic() + stop_distance_seconds
        previous: ReolinkPosition | None = None
        try:
            while self._given_up_starts.may_land or self._is_stop_owed:
                is_answered = await self._given_up_starts.wait_for_answer(pause_seconds)
                if self._orders.is_start_in_force:
                    # Somebody moves it again, and that move ends with a Stop of its own.
                    previous = None
                    continue
                position = None if is_answered else await self._position_unless_late(pause_seconds)
                turns = None not in (previous, position) and position != previous
                previous = position
                is_due = time.monotonic() >= next_stop_monotonic
                if self._orders.is_start_in_force or not (is_answered or turns or is_due):
                    continue
                if is_due:
                    stop_distance_seconds *= 2.0
                    next_stop_monotonic = time.monotonic() + stop_distance_seconds
                self._late_stop = asyncio.create_task(self.stop(), name=f"ptz-late-stop-{self._effector_id}")
                await asyncio.wait({self._late_stop})
                if not self._late_stop.cancelled():
                    # A failed one is repeated by the next status read and by this loop.
                    self._late_stop.exception()
        finally:
            self._late_start_watch = None

    @property
    def _is_stop_owed(self) -> bool:
        """The last one did not count as the end of the movement, and no failed one is repeated either."""
        return self._motor_count.is_moving and not (self._orders.is_start_in_force or self._stop_is_due)

    async def _position_unless_late(self, limit_seconds: float) -> ReolinkPosition | None:
        with contextlib.suppress(ReolinkCameraError, TimeoutError):
            async with asyncio.timeout(limit_seconds):
                return (await self._read_position())[0]
        return None

    # -- stop ------------------------------------------------------------

    async def stop(self) -> None:
        """Returns early when the driver closes: ``close`` then stops the motor, within one limit for all."""
        if self._upward_watch is not None:
            self._upward_watch.cancel()
            self._upward_watch = None
        if self._closing.is_set():
            # So that ``close`` knows of a Stop that is still owed.
            self._orders.next_order()
            return
        stopping = asyncio.create_task(self._stop(self._orders.next_order()))
        closing = asyncio.create_task(self._closing.wait())
        try:
            await asyncio.wait({stopping, closing}, return_when=asyncio.FIRST_COMPLETED)
            if stopping.done():
                stopping.result()
        finally:
            closing.cancel()
            stopping.cancel()

    async def _stop(self, order: int) -> None:
        async def _give_way_to_a_newer_start() -> None:
            await self._orders.wait_for_newer_start(order, self._movement.hold_start_limit_seconds)
            if self._orders.is_replaced(order):
                raise ReolinkCameraError("superseded")

        # As it is sent: a start that lands later is not stopped by it, however late it is confirmed.
        sent_monotonic = time.monotonic()
        can_be_overtaken = self._orders.is_start_unanswered
        try:
            await self._client.stop(before_repeat=_give_way_to_a_newer_start)
        except BaseException:
            if not self._orders.is_replaced(order):
                self._failed_stop_order = order
            raise
        if self._orders.has_newer_start(order):
            # The motor turns again or is about to; that move ends with a Stop of its own.
            raise ReolinkCameraError("superseded")
        self._failed_stop_order = None
        self._given_up_starts.stop_confirmed(sent_monotonic, watch_seconds=self._movement.late_start_watch_seconds)
        self._motor_count.stop_answered(sent=sent_monotonic)
        if can_be_overtaken:
            # The motor may turn once more, and another Stop follows.
            return
        self._orders.stop_confirmed(order)
        if self._given_up_starts.may_land:
            # At rest for now, but the watch goes on.
            return
        self._motor_count.movement_stopped(time.monotonic())
        self._read_once_at_rest()

    async def wait_for_rest(self, *, since_monotonic: float) -> None:
        """After a person's Stop: until the camera confirmed the last one.

        While an older start may still land, two equal readings must show the rest too. If it lands
        after that, the watch stops it.
        """
        deadline = since_monotonic + self._movement.rest_confirmation_limit_seconds
        previous: ReolinkPosition | None = None
        while not self._is_at_rest:
            if self._orders.is_start_in_force:
                raise ReolinkCameraError("superseded")
            if time.monotonic() >= deadline:
                raise ReolinkCameraError("timeout")
            position = None
            if self._orders.is_rest_confirmed:
                position = await self._position_unless_late(deadline - time.monotonic())
            if position is not None and position == previous and self._orders.is_rest_confirmed:
                return
            previous = position
            await asyncio.sleep(self._movement.rest_reading_interval_seconds)

    @property
    def _is_at_rest(self) -> bool:
        return self._orders.is_rest_confirmed and not self._given_up_starts.may_land

    @property
    def _stop_is_due(self) -> bool:
        return self._failed_stop_order is not None and not self._orders.has_newer_start(self._failed_stop_order)

    async def _repeat_failed_stop(self) -> None:
        try:
            await self._stop(self._failed_stop_order)
        except ReolinkCameraError:
            if self._stop_is_due:
                raise

    def _read_once_at_rest(self) -> None:
        """What later readings are compared with. Without it a shift could hide behind the move."""
        self._cancel_resting_read()
        if self._closing.is_set():
            return

        async def _read() -> None:
            await asyncio.sleep(self._motor_count.seconds_until_rest(time.monotonic()))
            with contextlib.suppress(ReolinkCameraError):
                await self._read_position()

        self._resting_read = asyncio.create_task(_read(), name=f"ptz-resting-read-{self._effector_id}")

    def _cancel_resting_read(self) -> None:
        if self._resting_read is not None:
            self._resting_read.cancel()

    # -- close -----------------------------------------------------------

    def prepare_to_close(self) -> None:
        """Nothing starts from now on, and nobody waits for a Stop any more except ``close``."""
        self._closing.set()

    async def _stop_for_good(self) -> None:
        self.prepare_to_close()
        self._cancel_resting_read()
        if self._late_start_watch is not None:
            self._late_start_watch.cancel()
        try:
            async with asyncio.timeout(self._movement.closing_stop_limit_seconds):
                await self._stop_until_at_rest()
        except TimeoutError:
            logger.error("ptz node %s: the camera was not known to rest when its connection closed", self._effector_id)
        finally:
            self._given_up_starts.cancel_requests()

    async def _stop_until_at_rest(self) -> None:
        """A move that was cut off may have left its Stop unfinished, and nobody sends one after this."""
        while not self._is_at_rest:
            with contextlib.suppress(ReolinkCameraError):
                await self._stop(self._orders.next_order())
            if self._given_up_starts.may_land:
                await self._given_up_starts.wait_for_answer(self._movement.late_start_seconds)
            elif not self._is_at_rest:
                await asyncio.sleep(self._movement.closing_stop_pause_seconds)
