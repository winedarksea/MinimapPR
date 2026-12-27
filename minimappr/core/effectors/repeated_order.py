"""Sends an order again and again until one of the requests is answered well."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable


async def send_until_accepted(
    send: Callable[[], Awaitable[None]],
    *,
    attempts: int,
    repeat_after_seconds: float,
    limit_seconds: float,
    before_repeat: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """An attempt that fails is repeated at once, one without an answer after a while.

    The earlier ones are still listened to, because a slow answer to the first is as good as one to
    the last. Raises the last attempt's error, or ``TimeoutError`` when the limit is over.
    """
    sent: list[asyncio.Task[None]] = []
    try:
        async with asyncio.timeout(limit_seconds):
            for attempt in range(1, attempts + 1):
                if attempt > 1 and before_repeat is not None:
                    await before_repeat()
                    if _is_any_accepted(sent):
                        return
                sent.append(asyncio.create_task(send()))
                if attempt < attempts:
                    is_accepted = await _is_accepted_within(repeat_after_seconds, sent)
                else:
                    is_accepted = await _is_accepted_in_the_end(sent)
                if is_accepted:
                    return
        # All have failed, so this raises.
        sent[-1].result()
    finally:
        for task in sent:
            task.add_done_callback(_forget_outcome)
            task.cancel()


async def _is_accepted_within(seconds: float, sent: list[asyncio.Task[None]]) -> bool:
    """False as soon as the newest has failed."""
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(seconds):
            while not sent[-1].done() and not _is_any_accepted(sent):
                await _wait_for_next_answer(sent)
    return _is_any_accepted(sent)


async def _is_accepted_in_the_end(sent: list[asyncio.Task[None]]) -> bool:
    while not _is_any_accepted(sent) and not all(task.done() for task in sent):
        await _wait_for_next_answer(sent)
    return _is_any_accepted(sent)


async def _wait_for_next_answer(sent: list[asyncio.Task[None]]) -> None:
    await asyncio.wait([task for task in sent if not task.done()], return_when=asyncio.FIRST_COMPLETED)


def _is_any_accepted(sent: list[asyncio.Task[None]]) -> bool:
    return any(task.done() and not task.cancelled() and task.exception() is None for task in sent)


def _forget_outcome(task: asyncio.Task[None]) -> None:
    """Or Python reports the error of an attempt that nobody waited for."""
    if not task.cancelled():
        task.exception()
