"""Rows of ``alert_actions``: what people asked to be done with an alert, and how it went.

Mixed into :class:`minimappr.storage.db.Storage`. The table is additive, and a row never
touches its alert. There is no foreign key: cleanup removes rows with their alert itself,
so that it can count them.
"""

from __future__ import annotations

from typing import Any

from minimappr.models import DetectionEvent, TrackState
from minimappr.storage.json_columns import json_dumps, json_loads

UNFINISHED = "UNFINISHED"

_NANOSECONDS_PER_SECOND = 1_000_000_000
_EARLIEST_NS = -(2**63)


async def ensure_alert_action_table(db: Any) -> None:
    await db.execute(
        """
        CREATE TABLE IF NOT EXISTS alert_actions (
            id TEXT PRIMARY KEY,
            alert_id TEXT NOT NULL,
            action TEXT NOT NULL,
            destination TEXT NOT NULL,
            target_id TEXT,
            requested_ns INTEGER NOT NULL,
            finished_ns INTEGER,
            status TEXT NOT NULL,
            execution_id TEXT,
            failure_class TEXT,
            detail TEXT,
            result_refs_json TEXT NOT NULL DEFAULT '[]',
            aimed_at_json TEXT
        )
        """
    )
    await db.execute("CREATE INDEX IF NOT EXISTS idx_alert_actions_alert ON alert_actions(alert_id, requested_ns DESC)")


def expired_alert_actions(*, now_ns: int, operational_ttls_seconds: dict[str, int]) -> tuple[str, tuple[int, ...]]:
    """Rows past their own age limit, and rows whose alert is gone or goes in the same cleanup."""

    def cutoff_ns(key: str) -> int:
        ttl_seconds = operational_ttls_seconds.get(key)
        if ttl_seconds is None or ttl_seconds < 0:
            return _EARLIEST_NS
        return now_ns - int(ttl_seconds * _NANOSECONDS_PER_SECOND)

    return (
        "requested_ns <= ? OR NOT EXISTS "
        "(SELECT 1 FROM alerts a WHERE a.id = alert_actions.alert_id AND a.timestamp_ns > ?)",
        (cutoff_ns("alert_actions"), cutoff_ns("alerts")),
    )


class AlertActionStoreMixin:
    async def insert_alert_action(
        self,
        *,
        id: str,
        alert_id: str,
        action: str,
        destination: str,
        target_id: str | None,
        requested_ns: int,
    ) -> None:
        db = self._require_db()
        async with self._write_guard():
            await db.execute(
                "INSERT INTO alert_actions (id, alert_id, action, destination, target_id, requested_ns, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (id, alert_id, action, destination, target_id, requested_ns, UNFINISHED),
            )
            await self._commit_if_needed(db)

    async def finish_alert_action(
        self,
        action_id: str,
        *,
        finished_ns: int,
        target_id: str | None,
        status: str,
        execution_id: str,
        failure_class: str | None,
        detail: str | None,
        result_refs: list[str],
        aimed_at: dict[str, Any] | None,
    ) -> None:
        db = self._require_db()
        async with self._write_guard():
            await db.execute(
                """
                UPDATE alert_actions
                SET finished_ns = ?, target_id = COALESCE(?, target_id), status = ?, execution_id = ?,
                    failure_class = ?, detail = ?, result_refs_json = ?, aimed_at_json = ?
                WHERE id = ?
                """,
                (
                    finished_ns, target_id, status, execution_id, failure_class, detail, json_dumps(result_refs),
                    json_dumps(aimed_at) if aimed_at is not None else None, action_id,
                ),
            )
            await self._commit_if_needed(db)

    async def list_alert_actions(self, alert_id: str, *, limit: int) -> list[dict[str, Any]]:
        """Newest first."""
        rows = await self.fetch_between_batches(
            "SELECT * FROM alert_actions WHERE alert_id = ? ORDER BY requested_ns DESC, rowid DESC LIMIT ?",
            (alert_id, limit),
        )
        items = [dict(row) for row in rows]
        for item in items:
            item["result_refs"] = json_loads(item.pop("result_refs_json"), [])
            item["aimed_at"] = json_loads(item.pop("aimed_at_json"), None)
        return items

    async def get_track(self, track_id: str) -> TrackState | None:
        rows = await self.fetch_between_batches("SELECT * FROM tracks WHERE id = ?", (track_id,))
        return self._row_to_track(rows[0]) if rows else None

    async def newest_localized_detection_of_track(self, track_id: str) -> DetectionEvent | None:
        rows = await self.fetch_between_batches(
            "SELECT * FROM detections WHERE track_id = ? AND reporting_modality = 'localized' "
            "ORDER BY timestamp_ns DESC LIMIT 1",
            (track_id,),
        )
        return self._row_to_detection(rows[0]) if rows else None
