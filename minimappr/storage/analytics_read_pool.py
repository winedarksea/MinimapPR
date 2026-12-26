"""Read-only SQLite connections for the Analysis pages, apart from the one that stores calls.

One connection does one statement at a time. A year of calls takes seconds to
count, and on the shared connection every write of the ingest waited for it.
In WAL mode a reader and a writer do not wait for each other.

Each request has a connection to itself, in a transaction of its own. Requests
that read many calls never hold the last one: it is left to those answered in
milliseconds, such as a page of one label or of the review queue.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from pathlib import Path

import aiosqlite

# How often a running statement checks whether it is still wanted: some tens of milliseconds.
_VM_STEPS_BETWEEN_CHECKS = 1_000_000


class _Reader:
    def __init__(self, connection: aiosqlite.Connection) -> None:
        self.connection = connection
        # Nobody waits for the statement that runs now: it ends with "interrupted".
        self.is_abandoned = False
        self.is_closing = False

    @classmethod
    async def open(cls, db_path: Path) -> _Reader:
        reader = cls(await aiosqlite.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True))
        reader.connection.row_factory = aiosqlite.Row
        await reader.connection.set_progress_handler(lambda: reader.is_abandoned or reader.is_closing, _VM_STEPS_BETWEEN_CHECKS)
        return reader

    async def begin(self) -> None:
        # The request before may have been cancelled while its statement still ran.
        # Statements run in the order they were asked for, so after this it is over.
        await self.connection.rollback()
        self.is_abandoned = False
        await self.connection.execute_fetchall("BEGIN")

    async def end(self) -> None:
        self.is_abandoned = True
        await self.connection.rollback()

    async def close(self) -> None:
        await self.connection.close()


class AnalyticsReadPool:
    """``close`` ends running reads with "interrupted" and waiting ones with "not initialized"."""

    def __init__(self, db_path: Path, *, connections: int) -> None:
        if connections < 2:
            raise ValueError("The analytics reads need a connection besides the one kept for short requests")
        self._db_path = db_path
        self._connections = connections
        self._readers: list[_Reader] = []
        self._idle: list[_Reader] = []
        # Both let requests in in the order they came.
        self._turns = asyncio.Semaphore(connections)
        self._turns_of_many_calls = asyncio.Semaphore(connections - 1)

    async def open(self) -> None:
        """The database must exist, in WAL mode."""
        await self.close()
        opened: list[_Reader] = []
        try:
            for _ in range(self._connections):
                opened.append(await _Reader.open(self._db_path))
        except BaseException:
            for reader in opened:
                await reader.close()
            raise
        self._turns = asyncio.Semaphore(self._connections)
        self._turns_of_many_calls = asyncio.Semaphore(self._connections - 1)
        self._readers, self._idle = opened, list(opened)

    @contextlib.asynccontextmanager
    async def snapshot(self, *, reads_many_calls: bool = False) -> AsyncIterator[aiosqlite.Connection]:
        """A connection for one request, whose statements all see the database at one moment.

        That moment is the first statement, so everything committed before the
        request is in it. Keep it short: do work on the rows after it. Say
        `reads_many_calls` when the time grows with all the calls stored in the
        period, not with those of one label or page.
        """
        if not reads_many_calls:
            async with self._turns, self._lent() as connection:
                yield connection
            return
        async with self._turns_of_many_calls, self._turns, self._lent() as connection:
            yield connection

    @contextlib.asynccontextmanager
    async def _lent(self) -> AsyncIterator[aiosqlite.Connection]:
        if not self._readers:
            raise RuntimeError("Storage is not initialized")
        idle = self._idle
        reader = idle.pop()
        try:
            await reader.begin()
            yield reader.connection
        finally:
            try:
                if reader in self._readers:  # Not once closed.
                    await reader.end()
            finally:
                idle.append(reader)

    async def close(self) -> None:
        readers, self._readers, self._idle = self._readers, [], []
        # Without this a shutdown would wait until every long read is done.
        for reader in readers:
            reader.is_closing = True
        for reader in readers:
            await reader.close()
