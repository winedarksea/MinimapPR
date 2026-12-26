"""A read-only SQLite connection for the Analysis pages, apart from the one that stores calls.

One connection does one statement at a time. A year of calls takes seconds to
count, and on the shared connection every write of the ingest waited for it.
In WAL mode a reader and a writer do not wait for each other, and each statement
here sees everything committed before it began.

Read every statement to its end (``fetchall``): a half-read one keeps its old
view of the database and stops the WAL file from being reused.
"""

from __future__ import annotations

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

    async def open(self) -> None:
        """The database must exist, in WAL mode."""
        await self.close()
        connection = await aiosqlite.connect(f"{self._db_path.absolute().as_uri()}?mode=ro", uri=True)
        connection.row_factory = aiosqlite.Row
        await connection.set_progress_handler(lambda: self._is_closing, _VM_STEPS_BETWEEN_CLOSING_CHECKS)
        self._is_closing = False
        self._connection = connection

    def require(self) -> aiosqlite.Connection:
        if self._connection is None:
            raise RuntimeError("Storage is not initialized")
        return self._connection

    async def close(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            # Without this a shutdown would wait until a long read is done.
            self._is_closing = True
            await connection.close()
