"""Copies the write-ahead log into the database away from the shared connection.

SQLite does this by itself inside whichever commit pushes the log past 1,000
pages, and that commit then writes and syncs the whole log while its caller
holds the write guard. Bulk deletes fill the log quickly, so the stall lands on
them or on an ingest frame. A PASSIVE checkpoint blocks neither readers nor
writers; run from its own connection it leaves almost nothing for a commit.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)


def checkpoint_wal_passively(db_path: Path) -> None:
    """Blocking: run via ``asyncio.to_thread``. Best effort; a commit does it otherwise."""
    try:
        with contextlib.closing(sqlite3.connect(db_path)) as connection:
            connection.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
    except sqlite3.Error:
        logger.warning("WAL checkpoint after a cleanup batch failed", exc_info=True)
