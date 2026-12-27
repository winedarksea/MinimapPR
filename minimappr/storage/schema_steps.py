"""Changes the schema at start-up when several servers may start on one database."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Awaitable, Callable
from typing import Any

# The first server builds an index for as long as reading every stored call takes:
# minutes on a small computer with a large database.
_LONGEST_WAIT_FOR_ANOTHER_SERVER_S = 900.0
_PAUSE_BETWEEN_TRIES_S = 0.2


async def run_missing_steps(db: Any, missing_steps: Callable[[Any], Awaitable[list[str]]]) -> None:
    """Run the statements that `missing_steps` finds, all or none; no lock when there are none."""
    await db.commit()  # What the steps before this one left open.
    give_up_at = time.monotonic() + _LONGEST_WAIT_FOR_ANOTHER_SERVER_S
    while await missing_steps(db):
        try:
            await db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() > give_up_at:
                raise
            await asyncio.sleep(_PAUSE_BETWEEN_TRIES_S)
            continue
        try:
            # Asked again: another server may have run them before the lock was ours.
            for statement in await missing_steps(db):
                await db.execute(statement)
            await db.commit()
        except BaseException:
            await db.rollback()
            raise


async def stored_schema(db: Any, kind: str) -> dict[str, str]:
    """The statement that made each "index", "table" or "trigger", by name, as it was written."""
    return dict(await db.execute_fetchall("SELECT name, sql FROM sqlite_master WHERE type = ?", (kind,)))
