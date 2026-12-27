"""Starts that nobody waits for any more, but that the camera may still obey.

Their requests are listened to beyond the move that gave them up: the answer tells when the
camera obeyed, and a Stop sent after that ends the matter. Closing the connection instead
would not help, because the camera may have read the request already. Without an answer the
start can land at any later moment, so further Stops are due for a while.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from minimappr.core.effectors.reolink_http import ReolinkCameraError


@dataclass(slots=True, eq=False)
class _GivenUpStart:
    request: asyncio.Task[Any]
    given_up_monotonic: float
    obeyed_by_monotonic: float | None = None
    # When the first Stop after it was confirmed; until then the camera may have been out of reach.
    reached_again_monotonic: float | None = None


def _may_land_later(request: asyncio.Task[Any]) -> bool:
    """Not when the camera answered, whatever it said, nor when the request never left."""
    if not request.done() or request.cancelled():
        return True
    error = request.exception()
    return isinstance(error, ReolinkCameraError) and error.may_be_obeyed_later


class GivenUpStarts:
    def __init__(self) -> None:
        self._starts: list[_GivenUpStart] = []
        self._answered = asyncio.Event()

    @property
    def may_land(self) -> bool:
        """Or have landed, without a Stop since."""
        return bool(self._starts)

    async def send(self, send_request: Callable[[], Awaitable[Any]]) -> Any:
        """Send one request that starts the motor. A caller that is cancelled gives it up, not the camera."""
        request = asyncio.ensure_future(send_request())
        try:
            return await asyncio.shield(request)
        except BaseException as exc:
            # A failed one that is over needs nothing: the Stop that ends the move comes after it.
            if isinstance(exc, asyncio.CancelledError) or _may_land_later(request):
                start = _GivenUpStart(request, time.monotonic())
                self._starts.append(start)
                request.add_done_callback(lambda _: self._request_ended(start))
            raise

    def _request_ended(self, start: _GivenUpStart) -> None:
        if not _may_land_later(start.request):
            # Also after an error: a Stop costs nothing, and the camera may have turned first.
            start.obeyed_by_monotonic = time.monotonic()
            self._answered.set()

    def _forget(self, start: _GivenUpStart) -> None:
        with contextlib.suppress(ValueError):
            self._starts.remove(start)

    def stop_confirmed(self, sent_monotonic: float, *, watch_seconds: float) -> None:
        """The camera obeyed a Stop that was sent then."""
        for start in list(self._starts):
            if sent_monotonic < start.given_up_monotonic:
                continue
            if start.reached_again_monotonic is None:
                start.reached_again_monotonic = sent_monotonic
            # A network that was away delivers a request again after growing pauses, at most as
            # long as it has been trying.
            silent_seconds = start.reached_again_monotonic - start.given_up_monotonic
            is_out_of_time = sent_monotonic - start.given_up_monotonic >= max(watch_seconds, 2.0 * silent_seconds)
            is_stopped = start.obeyed_by_monotonic is not None and start.obeyed_by_monotonic <= sent_monotonic
            if is_stopped or is_out_of_time:
                self._forget(start)
                start.request.cancel()

    async def wait_for_answer(self, limit_seconds: float) -> bool:
        """False when none came."""
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(limit_seconds):
                await self._answered.wait()
        was_answered = self._answered.is_set()
        self._answered.clear()
        return was_answered

    def cancel_requests(self) -> None:
        for start in self._starts:
            start.request.cancel()
