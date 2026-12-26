"""A read-only SQLite connection for the Analysis pages, apart from the one that stores calls.

One connection does one statement at a time. A year of calls takes seconds to
count, and on the shared connection every write of the ingest waited for it.
In WAL mode a reader and a writer do not wait for each other.

Statements of requests that overlap must not mix on it: one that starts while
another's result is still open sees the database as that other one does, and
with steady traffic new calls would never appear. So requests take turns, each
in a transaction of its own (``snapshot``).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from pathlib import Path

import aiosqlite

# How often a running statement checks whether the storage is closing: some tens of milliseconds.
_VM_STEPS_BETWEEN_CLOSING_CHECKS = 1_000_000


class AnalyticsReadConnection:
    """``close`` ends running and waiting reads with "interrupted"."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._connection: aiosqlite.Connection | None = None
        self._is_closing = False
        self._turn = asyncio.Lock()

    async def open(self) -> None:
        """The database must exist, in WAL mode."""
        await self.close()
        connection = await aiosqlite.connect(f"{self._db_path.absolute().as_uri()}?mode=ro", uri=True)
        connection.row_factory = aiosqlite.Row
        await connection.set_progress_handler(lambda: self._is_closing, _VM_STEPS_BETWEEN_CLOSING_CHECKS)
        self._is_closing = False
        self._turn = asyncio.Lock()
        self._connection = connection

    @contextlib.asynccontextmanager
    async def snapshot(self) -> AsyncIterator[aiosqlite.Connection]:
        """The connection for one request, whose statements all see the database at one moment.

        That moment is the first statement, once earlier requests are done, so
        everything committed before the request is in it. Keep it short: do
        work on the rows after it.
        """
        async with self._turn:
            connection = self._connection
            if connection is None:
                raise RuntimeError("Storage is not initialized")
            try:
                await connection.execute_fetchall("BEGIN")
                yield connection
            finally:
                # Also after a cancelled BEGIN, which may still be carried out. Not once closed.
                if connection is self._connection:
                    await connection.rollback()

    async def close(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            # Without this a shutdown would wait until a long read is done.
            self._is_closing = True
            await connection.close()
