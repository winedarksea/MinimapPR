"""Who may move a camera, and stopping it whatever else is going on.

One movement runs at a time. A manual one replaces an automatic one and then
keeps automatic aiming away for a while; ``stop`` waits for nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Awaitable, Callable, Protocol

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.follow_endings import CALIBRATION, MANUAL_MOVE, STOPPED

logger = logging.getLogger(__name__)


class MovementOwner(IntEnum):
    """Higher values take the camera from lower ones."""

    AUTOMATIC = 0
    MANUAL = 1
    CALIBRATION = 2


@dataclass(frozen=True, slots=True)
class HoldToMoveConfig:
    # The browser renews a held button about three times a second. Without a
    # renewal (page closed, network lost) the camera stops after this long.
    renewal_limit_seconds: float = 0.9
    longest_hold_seconds: float = 30.0
    check_seconds: float = 0.05


class Follower(Protocol):
    """Aims again and again until ``end``, which must not wait."""

    def end(self, reason: str) -> None: ...


class NewerMove(Enum):
    """What a newer request makes of a repeated Stop."""

    NONE = "none"
    # Accepted by the server, not yet by the camera: it may still be refused or fail.
    WAITS = "waits"
    HOLDS_CAMERA = "holds_camera"


@dataclass(slots=True)
class AcceptedRequest:
    """By a person, and allowed to move the camera."""

    arrival: int = 0
    # As in ``requesting_page``.
    page: str | None = None
    has_moved_camera: bool = False


HELD_BY_FOLLOW_REASON = "held_by_follow"


@dataclass(slots=True)
class MovementState:
    """One camera's movement; lives in ``PtzRuntime``."""

    task: asyncio.Task[ExecutionResult] | None = None
    owner: MovementOwner = MovementOwner.AUTOMATIC
    manual_until_monotonic: float = 0.0
    # Counts stops, so a move that was waiting its turn does not start after one.
    stop_count: int = 0
    # Why the last of them: Stop itself, or what ended the movement in its place.
    stop_reason: str = STOPPED
    # The newest request by a person, as numbered on arrival, and what it was for.
    taken_by_arrival: int = 0
    taken_for: str = MANUAL_MOVE
    # The held button that took it. Its repeats can overtake each other before it starts.
    taken_by_hold_id: str | None = None
    taken_by_page: str | None = None
    # The newest of these requests that was allowed to move the camera.
    accepted: AcceptedRequest = field(default_factory=AcceptedRequest)
    start_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    hold_id: str | None = None
    starting_hold_id: str | None = None
    # Nothing speaks against the hold any more. Until then letting go leaves it a short pulse.
    hold_has_begun: asyncio.Event = field(default_factory=asyncio.Event)
    # Let go before it had begun.
    tapped_hold_id: str | None = None
    hold_renewed_monotonic: float = 0.0
    # A renewal can arrive after the Stop that ended its hold.
    ended_hold_ids: deque[str] = field(default_factory=lambda: deque(maxlen=32))
    # The one session that may aim. It keeps automatic moves away, also between its aims.
    follow: Follower | None = None

    def end_follow(self, reason: str) -> None:
        follow, self.follow = self.follow, None
        if follow is not None:
            follow.end(reason)

    def take(
        self, arrival: int, owner: MovementOwner, reason: str, *, hold_id: str | None = None, page: str | None = None
    ) -> None:
        """A person wants the camera now: what was asked for earlier may not move it any more."""
        if arrival <= self.taken_by_arrival:
            return
        if hold_id is not None and hold_id == self.taken_by_hold_id:
            # Nobody takes it from themselves: the first request of this hold still stands.
            return
        self.end_waiting_hold()
        self.taken_by_arrival, self.taken_for, self.taken_by_hold_id = arrival, reason, hold_id
        self.taken_by_page = page
        self.end_follow(reason)
        if self.is_moving and self.owner <= owner:
            self.task.cancel()

    def end_waiting_hold(self) -> None:
        """Also one that has not started: a repeat that is still looked up must not start it later."""
        hold_id, self.taken_by_hold_id = self.taken_by_hold_id, None
        if hold_id is not None:
            self.ended_hold_ids.append(hold_id)

    def accept_newest_request(self) -> None:
        self.accepted = AcceptedRequest(self.taken_by_arrival, self.taken_by_page)

    def motor_was_started(self) -> None:
        """For the driver, when the camera has accepted an order. A replaced movement gives none any more."""
        self.accepted.has_moved_camera = True

    def newer_move_of_another_page(self, *, since_arrival: int, page: str | None) -> NewerMove:
        """Not for a request of the same page: its Stop can overtake the movement that it is meant for."""
        accepted = self.accepted
        if accepted.arrival <= since_arrival or accepted.page in (None, page):
            return NewerMove.NONE
        is_in_use = self.is_moving or self.follow is not None
        if accepted.has_moved_camera:
            return NewerMove.HOLDS_CAMERA if is_in_use else NewerMove.NONE
        return NewerMove.WAITS if is_in_use or self.start_lock.locked() else NewerMove.NONE

    def is_new_hold(self, hold_id: str) -> bool:
        return hold_id != self.hold_id and hold_id not in self.ended_hold_ids

    def is_tap(self, hold_id: str) -> bool:
        """Its movement was accepted, but the driver still finds out whether the motor may start."""
        is_current = self.hold_id == hold_id and self.starting_hold_id != hold_id
        return is_current and self.is_moving and not self.hold_has_begun.is_set()

    @property
    def is_moving(self) -> bool:
        return self.task is not None and not self.task.done()


def _rejected(reason: str) -> ExecutionResult:
    return ExecutionResult(status="REJECTED", failure_class=reason)


class PtzMovementControl:
    def __init__(self, *, manual_hold_seconds: float, hold: HoldToMoveConfig | None = None) -> None:
        self._manual_hold_seconds = manual_hold_seconds
        self._hold = hold or HoldToMoveConfig()

    async def run(
        self,
        state: MovementState,
        owner: MovementOwner,
        move: Callable[[], Awaitable[ExecutionResult]],
        *,
        on_started: Callable[[], None] | None = None,
        refusal: Callable[[], str | None] | None = None,
        follow: Follower | None = None,
    ) -> ExecutionResult:
        """Run ``move`` as the only movement and return its result.

        ``move`` must stop the camera itself when cancelled. ``refusal`` says why the
        request no longer stands; it is asked again right before ``move`` begins.
        ``follow`` is the session this move belongs to; any other move by a person ends it.
        """
        stop_count = state.stop_count
        task_or_rejection = await self._start(state, owner, move, on_started, refusal, follow)
        if isinstance(task_or_rejection, ExecutionResult):
            return task_or_rejection
        task = task_or_rejection
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.wait({task})
            raise
        finally:
            if owner >= MovementOwner.MANUAL:
                self._extend_manual_hold(state)
        if task.cancelled():
            return _rejected("superseded" if state.stop_count == stop_count else state.stop_reason)
        error = task.exception()
        if error is not None:
            logger.warning("camera movement failed: %s", short_failure_reason(error))
            return ExecutionResult(status="FAILED", failure_class=short_failure_reason(error))
        if follow is not None and state.follow is follow and task.result().status == "COMPLETED":
            # It may have found the camera aimed already. From now on this Follow holds it.
            state.motor_was_started()
        return task.result()

    async def _start(
        self, state, owner, move, on_started, refusal, follow=None
    ) -> asyncio.Task[ExecutionResult] | ExecutionResult:
        stop_count = state.stop_count
        accepted_before = state.accepted

        def _refusal() -> str | None:
            if state.stop_count != stop_count:
                return state.stop_reason
            if follow is not None and state.follow is not follow:
                return STOPPED
            return refusal() if refusal is not None else None

        is_new_request_of_person = follow is None and owner >= MovementOwner.MANUAL
        is_held_by_higher = state.is_moving and state.owner > owner
        if is_new_request_of_person and not is_held_by_higher and _refusal() is None:
            # Already now: the movement before it can need seconds to end.
            state.accept_newest_request()
        accepted = state.accepted
        outcome = await self._start_in_turn(state, owner, move, on_started, _refusal, follow)
        if isinstance(outcome, ExecutionResult) and state.accepted is accepted:
            state.accepted = accepted_before
        return outcome

    async def _start_in_turn(
        self, state, owner, move, on_started, refusal, follow
    ) -> asyncio.Task[ExecutionResult] | ExecutionResult:
        async with state.start_lock:
            # Before anything is taken from a movement that may be newer than this request.
            if (reason := refusal()) is not None:
                return _rejected(reason)
            if follow is None and owner >= MovementOwner.MANUAL:
                state.end_follow(CALIBRATION if owner == MovementOwner.CALIBRATION else MANUAL_MOVE)
            elif follow is None and state.follow is not None:
                return _rejected(HELD_BY_FOLLOW_REASON)
            if owner < MovementOwner.MANUAL and time.monotonic() < state.manual_until_monotonic:
                return _rejected("held_by_manual")
            if state.is_moving:
                if state.owner > owner:
                    return _rejected("held_by_" + state.owner.name.lower())
                await self._cancel_current(state)
                if (reason := refusal()) is not None:
                    return _rejected(reason)
            if owner >= MovementOwner.MANUAL:
                self._extend_manual_hold(state)
            if follow is None and owner < MovementOwner.MANUAL:
                state.accepted = AcceptedRequest()
            state.owner = owner
            state.task = asyncio.create_task(_move_unless_refused(move, refusal), name="ptz-movement")
            if on_started is not None:
                on_started()
            return state.task

    async def hold(
        self, state: MovementState, hold_id: str, move_until: Callable[..., Awaitable[ExecutionResult]],
        *, on_started: Callable[[], None] | None = None, refusal: Callable[[], str | None] | None = None,
    ) -> ExecutionResult:
        """Start a hold-to-move, or renew it when ``hold_id`` is already moving.

        ``move_until(expired, begins=...)`` moves until ``expired()`` is true, and calls ``begins`` right
        before it starts the motor. Returns then, or says why the camera does not move.
        """
        if hold_id in state.ended_hold_ids:
            # What ended it while this request was looked up; nothing for a repeat that came later.
            reason = refusal() if refusal is not None else None
            return _rejected(reason or "hold_ended")
        state.hold_renewed_monotonic = time.monotonic()
        if state.hold_id == hold_id and (state.is_moving or state.starting_hold_id == hold_id):
            self._extend_manual_hold(state)
            if state.starting_hold_id == hold_id:
                return ExecutionResult(status="COMPLETED")
            return await self._outcome_of_beginning(state, state.task)
        if state.hold_id == hold_id:
            # It ended by itself: a limit, an error or another command.
            state.ended_hold_ids.append(hold_id)
            return _rejected(_why_it_ended(state.task))
        if refusal is not None and (reason := refusal()) is not None:
            # Before it takes the place of a hold that began after the Stop.
            state.ended_hold_ids.append(hold_id)
            return _rejected(reason)
        started = time.monotonic()

        def _expired() -> bool:
            now = time.monotonic()
            return (
                state.hold_id != hold_id
                or state.tapped_hold_id == hold_id
                or now - state.hold_renewed_monotonic > self._hold.renewal_limit_seconds
                or now - started > self._hold.longest_hold_seconds
            )

        async def _move() -> ExecutionResult:
            return await move_until(_expired, begins=begun.set)

        begun = asyncio.Event()
        previous_hold_id, state.hold_id = state.hold_id, hold_id
        if previous_hold_id is not None:
            state.ended_hold_ids.append(previous_hold_id)
        state.starting_hold_id = hold_id
        try:
            outcome = await self._start(state, MovementOwner.MANUAL, _move, on_started, refusal)
        finally:
            if state.starting_hold_id == hold_id:
                state.starting_hold_id = None
        if isinstance(outcome, ExecutionResult):
            # Or a renewal would take whatever is moving instead for this hold.
            state.ended_hold_ids.append(hold_id)
            if state.hold_id == hold_id:
                state.hold_id = None
            return outcome
        outcome.add_done_callback(_log_hold_failure)
        state.hold_has_begun = begun
        return await self._outcome_of_beginning(state, outcome)

    async def _outcome_of_beginning(
        self, state: MovementState, task: asyncio.Task[ExecutionResult]
    ) -> ExecutionResult:
        begun = state.hold_has_begun
        beginning = asyncio.create_task(begun.wait())
        try:
            await asyncio.wait({task, beginning}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            beginning.cancel()
        if not begun.is_set():
            return _rejected(_why_it_ended(task))
        # Nobody could renew it while this answer was awaited.
        state.hold_renewed_monotonic = time.monotonic()
        return ExecutionResult(status="COMPLETED")

    async def stop(
        self, state: MovementState, stop_motor: Callable[[], Awaitable[None]] | None, *, hold_id: str | None = None,
        wait_for_rest: Callable[..., Awaitable[None]] | None = None, lets_tap_finish: bool = False,
    ) -> ExecutionResult:
        """Stop now. Skips every queue, lock and interlock.

        ``lets_tap_finish``: letting go of a hold that has not begun yet leaves it its shortest pulse.
        Anything else that ends the hold ends it at once.
        ``wait_for_rest(since_monotonic=...)`` raises when the motor may turn again after an accepted Stop.
        """
        pressed_monotonic = time.monotonic()
        if lets_tap_finish and hold_id is not None and state.is_tap(hold_id):
            tap = state.task
            state.tapped_hold_id = hold_id
            state.ended_hold_ids.append(hold_id)
            await asyncio.wait({tap})
            if state.task is not tap or state.start_lock.locked():
                return _rejected("superseded")
        state.end_follow(STOPPED)
        state.stop_count += 1
        state.stop_reason = STOPPED
        state.end_waiting_hold()
        for ended in {hold_id, state.hold_id} - {None}:
            state.ended_hold_ids.append(ended)
        state.hold_id = None
        self._extend_manual_hold(state)
        stopped_task = state.task
        if stopped_task is not None:
            stopped_task.cancel()
        if stop_motor is None:
            return _rejected("stop_unsupported")
        try:
            await stop_motor()
            if stopped_task is not None and not stopped_task.done():
                await asyncio.wait({stopped_task})
                # A start request already on its way can land after the first Stop. A newer
                # movement waited for the same end and must not be halted by this.
                if state.task is stopped_task:
                    await stop_motor()
            if wait_for_rest is not None:
                await wait_for_rest(since_monotonic=pressed_monotonic)
        except Exception as exc:
            logger.error("camera did not accept Stop: %s", short_failure_reason(exc))
            return ExecutionResult(status="FAILED", failure_class=short_failure_reason(exc))
        return ExecutionResult(status="COMPLETED")

    def automatic_aim_stands(self, state: MovementState) -> bool:
        """After an automatic aim: nobody has moved, stopped or taken the camera since."""
        return (
            state.owner == MovementOwner.AUTOMATIC
            and not state.is_moving
            and time.monotonic() >= state.manual_until_monotonic
        )

    async def end_current(self, state: MovementState, reason: str) -> None:
        """For disarm and shutdown: end Follow and the running move, and drop one still waiting."""
        state.end_follow(reason)
        state.end_waiting_hold()
        state.stop_count += 1
        state.stop_reason = reason
        await self._cancel_current(state)

    async def _cancel_current(self, state: MovementState) -> None:
        if state.is_moving:
            state.task.cancel()
            await asyncio.wait({state.task})

    def _extend_manual_hold(self, state: MovementState) -> None:
        state.manual_until_monotonic = time.monotonic() + self._manual_hold_seconds


def _why_it_ended(task: asyncio.Task[ExecutionResult] | None) -> str:
    if task is None or task.cancelled():
        return "hold_ended"
    error = task.exception()
    if error is not None:
        return short_failure_reason(error)
    return task.result().failure_class or "hold_ended"


async def _move_unless_refused(
    move: Callable[[], Awaitable[ExecutionResult]], refusal: Callable[[], str | None]
) -> ExecutionResult:
    # A task starts one turn of the event loop after it is created. From here on a Stop cancels it.
    if (reason := refusal()) is not None:
        return _rejected(reason)
    return await move()


def _log_hold_failure(task: asyncio.Task[Any]) -> None:
    with contextlib.suppress(asyncio.CancelledError):
        error = task.exception()
        if error is not None:
            logger.warning("camera hold-to-move failed: %s", short_failure_reason(error))
