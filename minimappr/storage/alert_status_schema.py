"""The index behind the alert status queries, and the end of the ``escalated`` status.

``escalated`` meant two things: the rule's action failed, or a person pressed Escalate,
which notified nobody. The first is now ``action_failed``; the second is ``sent`` again,
which is what an open alert is.
"""

from __future__ import annotations

from typing import Any

from minimappr.models import AlertStatus
from minimappr.storage.json_columns import json_loads

RETIRED_ESCALATED_STATUS = "escalated"
# One commit per batch, so the other process of a split server never waits long for the write lock.
ROWS_PER_MIGRATION_BATCH = 500


async def ensure_alert_status_index(db: Any) -> None:
    await db.execute("CREATE INDEX IF NOT EXISTS idx_alerts_status_ts ON alerts(status, timestamp_ns DESC)")


def _action_failed(payload: Any) -> bool:
    # A routine skip ("superseded") is stored undelivered too, but nothing went wrong.
    if not isinstance(payload, dict) or payload.get("skipped") is True:
        return False
    return bool(payload.get("error")) or bool(payload.get("failure_class")) or payload.get("delivered") is False


async def retire_escalated_status(db: Any) -> None:
    """Changes only ``status``. Needs the status index; without old rows it is one lookup and no write."""
    while True:
        rows = await (
            await db.execute(
                "SELECT rowid AS row_number, payload_json FROM alerts WHERE status = ? LIMIT ?",
                (RETIRED_ESCALATED_STATUS, ROWS_PER_MIGRATION_BATCH),
            )
        ).fetchall()
        if not rows:
            return
        await db.executemany(
            "UPDATE alerts SET status = ? WHERE rowid = ? AND status = ?",
            [
                (
                    (
                        AlertStatus.ACTION_FAILED if _action_failed(json_loads(row["payload_json"], {})) else AlertStatus.SENT
                    ).value,
                    row["row_number"],
                    RETIRED_ESCALATED_STATUS,
                )
                for row in rows
            ],
        )
        await db.commit()
