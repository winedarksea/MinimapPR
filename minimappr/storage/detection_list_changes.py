"""Which calls were stored, or got another time, since a list of calls was begun.

``detection_paging`` needs it to list every call once: row numbers do not tell,
SQLite uses that of a deleted row again, and a changed time moves a call to
another place in the list. Triggers fill the table, so no writer can forget it.
They also drop the oldest entries beyond a number, and the regular cleanup drops
the old ones (``changed_ns``). A revision that does not know the table keeps
filling it up to that number, which does no harm.
"""

from __future__ import annotations

from typing import Any

from minimappr.storage.schema_steps import run_missing_steps, stored_schema


# `timestamp_ns_before` is NULL for a stored call. AUTOINCREMENT: numbers must go
# on counting when the cleanup has emptied the table.
_CREATE_TABLE = """CREATE TABLE detection_list_changes (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id TEXT NOT NULL,
    timestamp_ns_before INTEGER,
    changed_ns INTEGER NOT NULL DEFAULT (CAST(strftime('%s', 'now') AS INTEGER) * 1000000000)
)"""


async def ensure_detection_list_changes(db: Any, *, entries_kept: int) -> None:
    triggers = _triggers(entries_kept)

    async def missing_steps(db: Any) -> list[str]:
        steps = []
        columns = {row[1] for row in await db.execute_fetchall("PRAGMA table_info(detection_list_changes)")}
        if "changed_ns" not in columns:
            # Without the column it is from a development revision. Lists open now have to be begun again.
            steps += ["DROP TABLE IF EXISTS detection_list_changes", _CREATE_TABLE]
        stored = await stored_schema(db, "trigger")
        for name, wanted in triggers.items():
            if stored.get(name) != wanted:  # Also when another number of entries is to be kept.
                steps += [f"DROP TRIGGER IF EXISTS {name}", wanted]
        return steps

    await run_missing_steps(db, missing_steps)


def _triggers(entries_kept: int) -> dict[str, str]:
    drop_oldest = f"""DELETE FROM detection_list_changes
            WHERE sequence <= (SELECT MAX(sequence) FROM detection_list_changes) - {int(entries_kept)};"""
    return {
        "detection_list_change_stored": f"""CREATE TRIGGER detection_list_change_stored AFTER INSERT ON detections
        BEGIN
            INSERT INTO detection_list_changes (detection_id, timestamp_ns_before) VALUES (NEW.id, NULL);
            {drop_oldest}
        END""",
        "detection_list_change_moved": f"""CREATE TRIGGER detection_list_change_moved
        AFTER UPDATE OF timestamp_ns ON detections
        WHEN OLD.timestamp_ns <> NEW.timestamp_ns
        BEGIN
            INSERT INTO detection_list_changes (detection_id, timestamp_ns_before) VALUES (NEW.id, OLD.timestamp_ns);
            {drop_oldest}
        END""",
    }


async def newest_change(db: Any) -> int:
    rows = list(await db.execute_fetchall("SELECT seq FROM sqlite_sequence WHERE name = 'detection_list_changes'"))
    return int(rows[0][0]) if rows else 0


async def has_every_change_after(db: Any, sequence: int) -> bool:
    """Whether no entry after `sequence` was dropped, and `sequence` is from this database."""
    newest = await newest_change(db)
    ((oldest_kept,),) = await db.execute_fetchall("SELECT MIN(sequence) FROM detection_list_changes")
    oldest = newest + 1 if oldest_kept is None else oldest_kept
    return oldest <= sequence + 1 and sequence <= newest
