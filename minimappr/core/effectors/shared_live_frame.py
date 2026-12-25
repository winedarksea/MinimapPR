"""One in-memory live frame shared by every viewer of a camera."""

from __future__ import annotations

import asyncio
import time
from typing import Awaitable, Callable


class SharedLiveFrame:
    """Coalesces viewers onto one camera request at a time.

    A still takes the camera about half a second, so two viewers fetching
    separately would halve each other's frame rate.
    """

    def __init__(self, fetch_frame: Callable[[], Awaitable[bytes]], *, max_age_seconds: float) -> None:
        self._fetch_frame = fetch_frame
        self._max_age_seconds = max_age_seconds
        self._frame: bytes | None = None
        self._frame_monotonic = 0.0
        self._fetch_task: asyncio.Task[bytes] | None = None

    async def get(self) -> bytes:
        if self._frame is not None and time.monotonic() - self._frame_monotonic <= self._max_age_seconds:
            return self._frame
        if self._fetch_task is None or self._fetch_task.done():
            self._fetch_task = asyncio.create_task(self._fetch(), name="ptz-live-frame")
            self._fetch_task.add_done_callback(_consume_task_exception)
        # Shielded: one viewer closing the page must not cancel the others' frame.
        return await asyncio.shield(self._fetch_task)

    def close(self) -> None:
        self._frame = None
        if self._fetch_task is not None:
            self._fetch_task.cancel()

    async def _fetch(self) -> bytes:
        frame = await self._fetch_frame()
        self._frame = frame
        self._frame_monotonic = time.monotonic()
        return frame


def _consume_task_exception(task: asyncio.Task[bytes]) -> None:
    """Every viewer may have left; asyncio would then log the error with its text."""
    if not task.cancelled():
        task.exception()
