"""The write transaction every cleanup batch runs in.

Two rules keep cleanup out of the way of audio. A batch takes SQLite's write
lock before it reads, because the API process commits to the same file and a
transaction that reads first cannot upgrade once its snapshot is stale. And
while the other process holds that lock, cleanup gives up the write guard after
a few milliseconds and tries again later, instead of keeping the guard (and the
shared connection) for SQLite's usual five seconds.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import time
from collections.abc import AsyncIterator, Coroutine, Sequence
from typing import Any, TypeVar

from minimappr.storage.retention_batching import RETENTION_BATCHES

logger = logging.getLogger(__name__)

_Result = TypeVar("_Result")


async def run_to_completion(work: Coroutine[Any, Any, _Result]) -> _Result:
    """Await ``work``; if cancelled meanwhile, finish it before cancelling.

    For a commit followed by deleting files: once the rows are gone nothing
    else knows the files. Runs as its own task, so the caller must not already
    hold the write guard.
    """
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # A second cancellation (shutdown deadline) does reach the task.
        try:
            await task
        except Exception:  # noqa: BLE001 - must not replace the cancellation
            logger.exception("cleanup batch failed while shutting down")
        raise


def _is_lock_contention(error: sqlite3.OperationalError) -> bool:
    return (getattr(error, "sqlite_errorcode", 0) & 0xFF) == sqlite3.SQLITE_BUSY


class RetentionWriteBatchMixin:
    async def fetch_between_batches(self, sql: str, params: Sequence[Any] = ()) -> list[Any]:
        """A housekeeping read that cannot land inside another task's transaction.

        On the shared connection it would become part of that transaction and
        pin its snapshot; if the other process then commits, the task's own
        write (an ingest frame) fails with "database is locked". The guard costs
        ingest nothing extra: the connection runs one statement at a time anyway.
        """
        async with self._write_guard():
            return list(await self._require_db().execute_fetchall(sql, params))

    @contextlib.asynccontextmanager
    async def retention_write_batch(self) -> AsyncIterator[None]:
        async with contextlib.AsyncExitStack() as open_batch:
            give_up_at = time.monotonic() + RETENTION_BATCHES.write_lock_give_up_seconds
            while True:
                try:
                    await open_batch.enter_async_context(
                        self.begin_batch(write_lock_wait_ms=RETENTION_BATCHES.write_lock_wait_ms)
                    )
                    break
                except sqlite3.OperationalError as error:
                    if not _is_lock_contention(error) or time.monotonic() >= give_up_at:
                        raise
                await asyncio.sleep(RETENTION_BATCHES.write_lock_retry_seconds)
            yield
