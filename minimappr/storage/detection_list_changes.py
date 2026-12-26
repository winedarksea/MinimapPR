"""Which calls were stored, or got another time, since a list of calls was begun.

``detection_paging`` needs it to list every call once: row numbers do not tell,
SQLite uses that of a deleted row again, and a changed time moves a call to
another place in the list. Triggers fill the table, so no writer can forget it,
and drop the oldest entries, so it never grows. A revision that does not know the
table keeps filling it, which does no harm.
"""

from __future__ import annotations

from typing import Any

# About a day of the busiest site. A list left open for longer has to be begun again.
KEPT_CHANGES = 50_000


async def ensure_detection_list_changes(db: Any) -> None:
    # `timestamp_ns_before` is NULL for a stored call. `sequence` keeps counting up
    # without AUTOINCREMENT, because the newest entry is never dropped.
    await db.execute(
        """
        CREATE TABLE IF NOT EXISTS detection_list_changes (
            sequence INTEGER PRIMARY KEY,
            detection_id TEXT NOT NULL,
            timestamp_ns_before INTEGER
        )
        """
    )
    drop_oldest = f"""
        DELETE FROM detection_list_changes
        WHERE sequence <= (SELECT MAX(sequence) FROM detection_list_changes) - {int(KEPT_CHANGES)};
    """
    # Created anew at every start, so that another KEPT_CHANGES takes effect.
    await db.execute("DROP TRIGGER IF EXISTS detection_list_change_stored")
    await db.execute(
        f"""
        CREATE TRIGGER detection_list_change_stored AFTER INSERT ON detections
        BEGIN
            INSERT INTO detection_list_changes (detection_id, timestamp_ns_before) VALUES (NEW.id, NULL);
            {drop_oldest}
        END
        """
    )
    await db.execute("DROP TRIGGER IF EXISTS detection_list_change_moved")
    await db.execute(
        f"""
        CREATE TRIGGER detection_list_change_moved AFTER UPDATE OF timestamp_ns ON detections
        WHEN OLD.timestamp_ns <> NEW.timestamp_ns
        BEGIN
            INSERT INTO detection_list_changes (detection_id, timestamp_ns_before) VALUES (NEW.id, OLD.timestamp_ns);
            {drop_oldest}
        END
        """
    )


async def newest_change(db: Any) -> int:
    row = await (await db.execute("SELECT MAX(sequence) FROM detection_list_changes")).fetchall()
    return int(row[0][0] or 0)


async def has_every_change_after(db: Any, sequence: int) -> bool:
    """Whether the kept entries go back to `sequence`, and `sequence` is from this database."""
    ((oldest, newest),) = await (
        await db.execute("SELECT MIN(sequence), MAX(sequence) FROM detection_list_changes")
    ).fetchall()
    return oldest <= sequence + 1 and sequence <= newest if newest is not None else sequence == 0
