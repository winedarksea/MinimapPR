"""One camera following one track, from the request until the first thing that ends it.

A session never starts again. Whoever ends it calls ``end``, which waits for nothing: from
then on no aim of this session can begin, and one that runs is stopped by its cancellation.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.follow_endings import (
    FOLLOW_ENDINGS_IN_WORDS,
    SERVER_SHUTDOWN,
    TIME_LIMIT,
    TRACK_NOT_MEASURED,
)
from minimappr.models import PtzFollowStatus, Vec3

logger = logging.getLogger(__name__)

FOLLOWED_UNTIL_REFUSED = "followed_until_refused"
_NANOSECONDS = 1_000_000_000


@dataclass(frozen=True, slots=True)
class FollowConfig:
    # From the start of one aim to the start of the next; the camera's own rate limit counts too.
    reaim_interval_seconds: float = 4.0
    time_limit_seconds: float = 300.0
    # Smaller turns are not worth the motor noise beside the microphones.
    minimum_turn_degrees: float = 2.0
    # Above every camera timeout added up, so it ends only an aim that is stuck.
    aim_time_limit_seconds: float = 60.0


@dataclass(frozen=True, slots=True)
class FollowSubject:
    track_id: str
    label: str | None = None
    alert_id: str | None = None
    detection_id: str | None = None


# Where the track is; a text is the reason to end; None: nothing new is known, so stay.
LocateTrack = Callable[[], Awaitable[Vec3 | str | None]]


@dataclass(frozen=True, slots=True)
class FollowedCamera:
    """What a session may ask of its camera."""

    aim: Callable[[Vec3], Awaitable[ExecutionResult]]
    seconds_until_next_slew: Callable[[], float]
    position_m: Callable[[], Vec3 | None]


class FollowSession:
    def __init__(
        self,
        *,
        subject: FollowSubject,
        camera: FollowedCamera,
        locate: LocateTrack,
        config: FollowConfig,
        on_ended: Callable[[], None],
    ) -> None:
        self.subject = subject
        self._camera = camera
        self._locate = locate
        self._config = config
        self._on_ended = on_ended
        self._ended_by: str | None = None
        self._last_aim: ExecutionResult | None = None
        self._started_ns = time.time_ns()
        self._ended_ns: int | None = None
        event_loop = asyncio.get_running_loop()
        # The first finished aim, or why there was none.
        self.first_aim: asyncio.Future[ExecutionResult] = event_loop.create_future()
        # How it all went, once the camera has halted.
        self.ended: asyncio.Future[ExecutionResult] = event_loop.create_future()
        self._loop_task = asyncio.create_task(self._follow(), name=f"ptz-follow-{subject.track_id}")
        self._loop_task.add_done_callback(self._finish)
        self._time_limit = event_loop.call_later(config.time_limit_seconds, self.end, TIME_LIMIT)

    def end(self, reason: str) -> None:
        """The first reason counts."""
        if self._ended_by is None and not self._loop_task.done():
            self._ended_by = reason
            self._loop_task.cancel()

    def status(self) -> PtzFollowStatus:
        outcome = self.ended.result() if self.ended.done() else None
        reason = self._ended_by or (outcome and (outcome.failure_class or outcome.detail))
        return PtzFollowStatus(
            active=reason is None,
            track_id=self.subject.track_id,
            label=self.subject.label,
            alert_id=self.subject.alert_id,
            started_ns=self._started_ns,
            until_ns=self._started_ns + int(self._config.time_limit_seconds * _NANOSECONDS),
            ended_ns=self._ended_ns,
            ended_reason=reason,
            ended_reason_text=FOLLOW_ENDINGS_IN_WORDS.get(reason) if reason is not None else None,
        )

    async def _follow(self) -> ExecutionResult:
        """Returns only when the session is over: every refusal is final."""
        aimed_from_to: tuple[Vec3, Vec3] | None = None
        while True:
            while (seconds := self._camera.seconds_until_next_slew()) > 0.0:
                await asyncio.sleep(seconds)
            looked_monotonic = time.monotonic()
            # After the wait, so the camera gets the newest position.
            target = await self._locate()
            if target is None and aimed_from_to is None:
                target = TRACK_NOT_MEASURED
            if isinstance(target, str):
                return self._over(target)
            if target is not None:
                camera_position_m = self._camera.position_m()
                if camera_position_m is None:
                    return self._refused(ExecutionResult(status="REJECTED", failure_class="camera_position_unknown"))
                if (
                    aimed_from_to is None
                    or aimed_from_to[0] != camera_position_m
                    or _turn_degrees(camera_position_m, aimed_from_to[1], target) >= self._config.minimum_turn_degrees
                ):
                    async with asyncio.timeout(self._config.aim_time_limit_seconds):
                        result = await self._camera.aim(target)
                    if result.status != "COMPLETED":
                        return self._refused(result)
                    aimed_from_to, self._last_aim = (camera_position_m, target), result
                    if not self.first_aim.done():
                        self.first_aim.set_result(result)
            await asyncio.sleep(max(0.0, looked_monotonic + self._config.reaim_interval_seconds - time.monotonic()))

    def _over(self, reason: str) -> ExecutionResult:
        if self._last_aim is None:
            return ExecutionResult(status="REJECTED", failure_class=reason)
        return ExecutionResult(status="COMPLETED", execution_id=self._last_aim.execution_id, detail=reason)

    def _refused(self, result: ExecutionResult) -> ExecutionResult:
        if self._last_aim is None:
            return result
        return ExecutionResult(
            status=result.status,
            execution_id=self._last_aim.execution_id,
            failure_class=result.failure_class,
            detail=FOLLOWED_UNTIL_REFUSED,
        )

    def _finish(self, loop_task: asyncio.Task[ExecutionResult]) -> None:
        self._time_limit.cancel()
        self._ended_ns = time.time_ns()
        error = None if loop_task.cancelled() else loop_task.exception()
        if self._ended_by is not None or loop_task.cancelled():
            outcome = self._over(self._ended_by or SERVER_SHUTDOWN)
        elif error is not None:
            outcome = self._refused(ExecutionResult(status="FAILED", failure_class=short_failure_reason(error)))
        else:
            outcome = loop_task.result()
        logger.info(
            "camera follow of track %s ended: %s", self.subject.track_id, outcome.failure_class or outcome.detail
        )
        self.ended.set_result(outcome)
        if not self.first_aim.done():
            self.first_aim.set_result(outcome)
        self._on_ended()


def _turn_degrees(camera_m: Vec3, aimed_m: Vec3, target_m: Vec3) -> float:
    """How far the camera must turn from one point to the other."""
    aimed, wanted = (tuple(p - c for p, c in zip(point, camera_m)) for point in (aimed_m, target_m))
    lengths = math.hypot(*aimed) * math.hypot(*wanted)
    if lengths == 0.0:
        # At the camera itself: the driver says why that cannot be aimed at.
        return 180.0
    cosine = sum(a * w for a, w in zip(aimed, wanted)) / lengths
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
