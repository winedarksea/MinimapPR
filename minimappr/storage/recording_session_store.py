"""Recording-session columns (C1) and the retention queries over them.

Mixed into :class:`minimappr.storage.db.Storage`; relies on its
``_require_db`` / ``_write_guard`` / ``_commit_if_needed``. Columns are added
by the existing additive ``_ensure_columns`` migration and written by
``Storage.upsert_capture_session`` from the ``CaptureSessionRecord`` fields of
the same names (``render_status`` / ``render_errors`` as JSON objects).
"""

from __future__ import annotations

import json
from typing import Any

RECORDING_SESSION_COLUMNS: dict[str, str] = {
    "raw_store_path": "TEXT",
    "render_status_json": "TEXT NOT NULL DEFAULT '{}'",
    "manifest_path": "TEXT",
    "object_count": "INTEGER",
    "render_backend": "TEXT",
    "render_errors_json": "TEXT NOT NULL DEFAULT '{}'",
    "stop_reason": "TEXT",
    "render_audio_source": "TEXT",
}


def recording_session_column_values(record: Any) -> tuple[object, ...]:
    """Upsert values in ``RECORDING_SESSION_COLUMNS`` order."""
    raw_store_path = getattr(record, "raw_store_path", None)
    manifest_path = getattr(record, "manifest_path", None)
    return (
        str(raw_store_path) if raw_store_path else None,
        json.dumps(dict(getattr(record, "render_status", None) or {}), sort_keys=True),
        str(manifest_path) if manifest_path else None,
        getattr(record, "object_count", None),
        getattr(record, "render_backend", None),
        json.dumps(dict(getattr(record, "render_errors", None) or {}), sort_keys=True),
        getattr(record, "stop_reason", None),
        getattr(record, "render_audio_source", None),
    )


class RecordingSessionStoreMixin:
    async def list_capture_sessions_ended_before(
        self,
        cutoff_ns: int,
        *,
        capture_kind: str,
        with_raw_store_only: bool = False,
        limit: int = 500,
    ) -> list[dict]:
        """Finished ``capture_kind`` sessions whose end (or creation) predates cutoff.

        Sessions still recording or rendering are excluded so retention never
        deletes files under an active writer. Kind and raw-store filters live in
        SQL: filtering after the LIMIT let 500 rows retention never touches
        (calibration captures, rows whose raw store already went) starve every
        newer candidate forever. A NULL kind is a pre-kind ``recording`` row.
        """
        db = self._require_db()
        raw_store_clause = "AND raw_store_path IS NOT NULL AND raw_store_path != '' " if with_raw_store_only else ""
        rows = await (
            await db.execute(
                "SELECT * FROM capture_sessions "
                "WHERE state IN ('completed', 'failed') "
                "AND COALESCE(capture_kind, 'recording') = ? "
                f"{raw_store_clause}"
                "AND COALESCE(end_time_ns, created_ns) < ? "
                "ORDER BY COALESCE(end_time_ns, created_ns) ASC LIMIT ?",
                (capture_kind, cutoff_ns, limit),
            )
        ).fetchall()
        return [dict(row) for row in rows]

    async def list_nonterminal_capture_sessions(self, *, limit: int = 500) -> list[dict]:
        """Sessions not completed/failed, oldest first (stale-session recovery)."""
        db = self._require_db()
        rows = await (
            await db.execute(
                "SELECT * FROM capture_sessions WHERE state NOT IN ('completed', 'failed') "
                "ORDER BY COALESCE(start_time_ns, created_ns) ASC LIMIT ?",
                (limit,),
            )
        ).fetchall()
        return [dict(row) for row in rows]

    async def clear_capture_session_raw_store_path(self, session_id: str) -> None:
        """Retention removed the raw store: forget its path so re-render reports it missing.

        A finished record still held in memory by ``CaptureSessionManager`` keeps
        its path until restart, so consumers (re-render, downloads) must check
        the directory exists rather than trust the column.
        """
        db = self._require_db()
        async with self._write_guard():
            await db.execute(
                "UPDATE capture_sessions SET raw_store_path = NULL WHERE session_id = ?",
                (session_id,),
            )
            await self._commit_if_needed(db)
