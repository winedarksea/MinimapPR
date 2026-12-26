"""Rows of the ``alerts`` table: list, insert, status update and count.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db``,
``_write_guard`` and ``_commit_if_needed``). An alert's link to its saved sound is in
``evidence_clip_queries.py``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from typing import Any

from minimappr.models import AlertStatus
from minimappr.storage.evidence_clip_queries import alert_audio_view
from minimappr.storage.json_columns import json_dumps, json_loads


def _any_of(clauses: Sequence[str]) -> str:
    return f"({' OR '.join(clauses)})"


def _newest_of_each_status(
    statuses: Sequence[AlertStatus], clauses: Sequence[str], params: Sequence[object], limit: int
) -> tuple[str, list[object]]:
    """The newest ``limit`` rows of each status, read from the status index.

    ``status IN (...)`` would sort every open alert ever raised, payloads included,
    and open alerts are never cleared unless someone answers them.
    """
    condition = "".join(["status = ?", *([f" AND {_any_of(clauses)}"] if clauses else [])])
    one_status = (
        f"SELECT * FROM (SELECT rowid FROM alerts WHERE {condition} ORDER BY timestamp_ns DESC LIMIT ?)"
    )
    wanted = list(dict.fromkeys(status.value for status in statuses))
    bound = [value for status in wanted for value in (status, *params, limit)]
    return f"alerts WHERE rowid IN ({' UNION ALL '.join([one_status] * len(wanted))})", bound


class AlertStoreMixin:
    async def list_alerts(
        self,
        limit: int = 100,
        *,
        detection_id: str | None = None,
        track_id: str | None = None,
        statuses: Sequence[AlertStatus] | None = None,
    ) -> list[dict]:
        """Newest first. ``statuses`` is applied before ``limit``; None means every status."""
        db = self._require_db()
        clauses: list[str] = []
        params: list[object] = []
        if detection_id is not None:
            clauses.append("detection_id = ?")
            params.append(detection_id)
        if track_id is not None:
            clauses.append("track_id = ?")
            params.append(track_id)
        if statuses is None:
            source = f"alerts{f' WHERE {_any_of(clauses)}' if clauses else ''}"
        else:
            source, params = _newest_of_each_status(statuses, clauses, params, limit)
        rows = await (
            await db.execute(f"SELECT * FROM {source} ORDER BY timestamp_ns DESC LIMIT ?", (*params, limit))
        ).fetchall()
        result: list[dict] = []
        now_ns = time.time_ns()
        for row in rows:
            item = dict(row)
            item["payload"] = json_loads(item.pop("payload_json"), {})
            if "updated_ns" not in item or item["updated_ns"] is None:
                item["updated_ns"] = item["timestamp_ns"]
            item.update(alert_audio_view(item, now_ns=now_ns))
            result.append(item)
        return result

    async def insert_alert(
        self,
        *,
        timestamp_ns: int,
        rule_id: str | None,
        detection_id: str | None,
        track_id: str | None,
        destination: str,
        priority: str,
        status: str,
        payload: dict[str, Any] | None = None,
        alert_id: str | None = None,
        evidence_status: str | None = None,
    ) -> str:
        db = self._require_db()
        final_id = alert_id or f"alr-{uuid.uuid4().hex[:16]}"
        async with self._write_guard():
            # The linked row may already be cleaned up: store no link, as ON DELETE SET NULL would.
            await db.execute(
                """
                INSERT INTO alerts (
                    id, timestamp_ns, rule_id, detection_id, track_id,
                    destination, priority, status, updated_ns, payload_json, evidence_status
                )
                VALUES (
                    ?, ?, ?,
                    (SELECT id FROM detections WHERE id = ?),
                    (SELECT id FROM tracks WHERE id = ?),
                    ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    final_id,
                    timestamp_ns,
                    rule_id,
                    detection_id,
                    track_id,
                    destination,
                    priority,
                    status,
                    timestamp_ns,
                    json_dumps(payload or {}),
                    evidence_status,
                ),
            )
            await self._commit_if_needed(db)
        return final_id

    async def update_alert_status(
        self,
        *,
        alert_id: str,
        status: str,
        updated_ns: int,
        payload_patch: dict[str, Any] | None = None,
        only_if_status: str | None = None,
    ) -> bool:
        """``only_if_status`` leaves any other status as it is; the patch still applies."""
        db = self._require_db()
        async with self._write_guard():
            row = await (
                await db.execute("SELECT payload_json FROM alerts WHERE id = ? LIMIT 1", (alert_id,))
            ).fetchone()
            if row is None:
                return False
            payload = json_loads(row["payload_json"], {})
            if payload_patch:
                payload.update(payload_patch)
            await db.execute(
                """
                UPDATE alerts
                SET status = CASE WHEN ? IS NULL OR status = ? THEN ? ELSE status END,
                    updated_ns = ?, payload_json = ?
                WHERE id = ?
                """,
                (only_if_status, only_if_status, status, updated_ns, json_dumps(payload), alert_id),
            )
            await self._commit_if_needed(db)
        return True

    async def count_alerts(self, *, statuses: Sequence[AlertStatus]) -> int:
        marks = ",".join("?" * len(statuses))
        row = await (
            await self._require_db().execute(
                f"SELECT COUNT(1) AS c FROM alerts WHERE status IN ({marks})", [status.value for status in statuses]
            )
        ).fetchone()
        return int(row["c"])

    async def recent_alert_count(self, since_ns: int) -> int:
        db = self._require_db()
        row = await (
            await db.execute("SELECT COUNT(1) AS c FROM alerts WHERE timestamp_ns >= ?", (since_ns,))
        ).fetchone()
        return int(row["c"] if row is not None else 0)
