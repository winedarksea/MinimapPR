"""Rows of saved evidence clips, and their link from the alerts they explain.

Mixed into :class:`minimappr.storage.db.Storage`. The row stores a file *name*;
the directory is a setting. Files are written before their row and deleted after
it, always outside the write guard (``core/evidence_clip_store.py``,
``evidence_clip_retention.py``); the orphan sweep covers a crash in between.

Migration is additive: one new table and two nullable columns on ``alerts``. A
revision that does not know them still opens the database and writes alerts; the
clips it leaves behind are reclaimed once a newer revision runs again.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from minimappr.storage.retention_batching import RETENTION_BATCHES

_EVIDENCE_CLIPS_DDL = """
CREATE TABLE IF NOT EXISTS evidence_clips (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    quota_period TEXT NOT NULL,
    score REAL NOT NULL,
    event_time_ns INTEGER NOT NULL,
    created_ns INTEGER NOT NULL,
    label TEXT NOT NULL,
    label_confidence REAL,
    detection_id TEXT,
    source_node_id TEXT,
    file_name TEXT NOT NULL,
    clip_ns INTEGER NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}'
)
"""
# ``detection_id`` is no foreign key: evidence outlives the detection it came from.
_ALERT_COLUMNS = {
    "evidence_clip_id": "TEXT REFERENCES evidence_clips(id) ON DELETE SET NULL",
    # NULL: raised before evidence existed, or by something other than a heard call.
    "evidence_status": "TEXT",
}
# Added after the table first existed.
_CLIP_COLUMNS = {"clip_ns": "INTEGER NOT NULL DEFAULT 0"}
_INDEXES_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_evidence_clips_quota ON evidence_clips(category, quota_period, score)",
    "CREATE INDEX IF NOT EXISTS idx_evidence_clips_age ON evidence_clips(category, created_ns)",
    "CREATE INDEX IF NOT EXISTS idx_evidence_clips_file_name ON evidence_clips(file_name)",
    "CREATE INDEX IF NOT EXISTS idx_alerts_evidence_clip_id ON alerts(evidence_clip_id)",
)

EVIDENCE_PENDING = "pending"
EVIDENCE_SAVED = "saved"
EVIDENCE_NOT_SAVED_PREFIX = "not_saved:"
NOT_SAVED_QUOTA = f"{EVIDENCE_NOT_SAVED_PREFIX}quota_full"
NOT_SAVED_BETTER_CLIP_NEAR = f"{EVIDENCE_NOT_SAVED_PREFIX}better_clip_of_the_same_time"
# Of any period; no clip at a spacing of 0.
_NEAR_IN_TIME_SQL = "category = ? AND event_time_ns > ? AND event_time_ns < ?"
# The operator's retention rules, asked before the write and again by the housekeeping.
WITHHELD_BY_RETENTION = "audio_not_kept_for_this_label"
NOT_SAVED_BY_RETENTION = f"{EVIDENCE_NOT_SAVED_PREFIX}{WITHHELD_BY_RETENTION}"
NOT_SAVED_ALERT_GONE = f"{EVIDENCE_NOT_SAVED_PREFIX}alert_deleted"

# What an alert offers to play, as served by the API.
AUDIO_SOURCE_EVIDENCE = "evidence"
AUDIO_SOURCE_PENDING = "pending"
# An alert from before evidence existed: its detection's audio, maybe of another call.
AUDIO_SOURCE_DETECTION = "detection"
AUDIO_SOURCE_NONE = "none"

# A clip is written seconds after its alert; one still pending after this was lost with its process.
PENDING_GIVE_UP_NS = 10 * 60 * 1_000_000_000


@dataclass(frozen=True, slots=True)
class EvidenceClipRow:
    id: str
    category: str
    quota_period: str
    score: float
    event_time_ns: int
    created_ns: int
    label: str
    label_confidence: float | None
    detection_id: str | None
    source_node_id: str | None
    file_name: str
    # The clip's length. Where in it the event lies is not known.
    clip_ns: int = 0
    # Free-form, for example the scores a category ranks by.
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvidenceClipInsertOutcome:
    status: str
    # Weaker clips this one replaced; their rows are gone, their files are the caller's to delete.
    replaced_file_names: tuple[str, ...] = ()


def alert_audio_view(alert: dict[str, Any], *, now_ns: int) -> dict[str, str | None]:
    """``audio_source`` and, when nothing can be played, why."""
    status = alert.get("evidence_status")
    if alert.get("evidence_clip_id"):
        return {"audio_source": AUDIO_SOURCE_EVIDENCE, "audio_unavailable_reason": None}
    if status is None:
        source = AUDIO_SOURCE_DETECTION if alert.get("detection_id") else AUDIO_SOURCE_NONE
        return {"audio_source": source, "audio_unavailable_reason": None}
    if status == EVIDENCE_PENDING and now_ns - int(alert["timestamp_ns"]) < PENDING_GIVE_UP_NS:
        return {"audio_source": AUDIO_SOURCE_PENDING, "audio_unavailable_reason": None}
    if status == EVIDENCE_PENDING:
        reason = "interrupted"
    elif status == EVIDENCE_SAVED:
        reason = "expired_or_replaced"
    else:
        reason = status.removeprefix(EVIDENCE_NOT_SAVED_PREFIX)
    return {"audio_source": AUDIO_SOURCE_NONE, "audio_unavailable_reason": reason}


class EvidenceClipStoreMixin:
    async def _ensure_evidence_clip_schema(self) -> None:
        db = self._require_db()
        await db.execute(_EVIDENCE_CLIPS_DDL)
        columns = [("alerts", *item) for item in _ALERT_COLUMNS.items()]
        columns += [("evidence_clips", *item) for item in _CLIP_COLUMNS.items()]
        for table, name, definition in columns:
            try:
                await self._ensure_columns(table, {name: definition})
            except sqlite3.OperationalError as error:
                # The other process of a split deployment migrates the same file at the same time.
                if "duplicate column name" not in str(error):
                    raise
        for statement in _INDEXES_DDL:
            await db.execute(statement)

    async def _evidence_quota_refusal(
        self, *, category: str, quota_period: str, event_time_ns: int, score: float, max_clips: int, min_spacing_ns: int
    ) -> tuple[str | None, int]:
        """(why the clip is not kept, clips past the quota if it is); call under the write guard."""
        db = self._require_db()
        near = (category, event_time_ns - min_spacing_ns, event_time_ns + min_spacing_ns)
        ((best_near,),) = await db.execute_fetchall(
            f"SELECT MAX(score) FROM evidence_clips WHERE {_NEAR_IN_TIME_SQL}", near
        )
        if best_near is not None and score <= best_near:
            return NOT_SAVED_BETTER_CLIP_NEAR, 0
        # The weaker ones near it make room for it, so they do not count.
        ((kept, lowest_score),) = await db.execute_fetchall(
            f"SELECT COUNT(*), MIN(score) FROM evidence_clips WHERE category = ? AND quota_period = ? "
            f"AND NOT ({_NEAR_IN_TIME_SQL})",
            (category, quota_period, *near),
        )
        surplus = kept + 1 - max_clips
        if surplus > 0 and (max_clips <= 0 or score <= lowest_score):
            return NOT_SAVED_QUOTA, 0
        return None, max(0, surplus)

    async def evidence_quota_refusal(self, **clip_and_limits: Any) -> str | None:
        """Why a clip would not be kept now; None: it would. ``insert_evidence_clip`` decides for good."""
        async with self._write_guard():
            return (await self._evidence_quota_refusal(**clip_and_limits))[0]

    async def insert_evidence_clip(
        self, clip: EvidenceClipRow, *, max_clips: int, min_spacing_ns: int = 0, alert_ids: Sequence[str] = ()
    ) -> EvidenceClipInsertOutcome:
        """Insert the row, link it from its alerts and drop weaker clips past the quota, in one transaction.

        With ``alert_ids`` the clip is only kept while one of those alerts exists.
        """
        db = self._require_db()
        marks = ",".join("?" * len(alert_ids))
        async with self.retention_write_batch():
            if alert_ids and not list(
                await db.execute_fetchall(f"SELECT id FROM alerts WHERE id IN ({marks}) LIMIT 1", tuple(alert_ids))
            ):
                return EvidenceClipInsertOutcome(NOT_SAVED_ALERT_GONE)
            refusal, surplus = await self._evidence_quota_refusal(
                category=clip.category,
                quota_period=clip.quota_period,
                event_time_ns=clip.event_time_ns,
                score=clip.score,
                max_clips=max_clips,
                min_spacing_ns=min_spacing_ns,
            )
            if refusal is not None:
                return EvidenceClipInsertOutcome(refusal)
            replaced: list[Any] = list(
                await db.execute_fetchall(
                    f"DELETE FROM evidence_clips WHERE {_NEAR_IN_TIME_SQL} RETURNING file_name",
                    (clip.category, clip.event_time_ns - min_spacing_ns, clip.event_time_ns + min_spacing_ns),
                )
            )
            if surplus > 0:
                # More than one only after the limit was lowered. The newest of equals goes first.
                replaced += list(
                    await db.execute_fetchall(
                        """
                        DELETE FROM evidence_clips WHERE id IN (
                            SELECT id FROM evidence_clips WHERE category = ? AND quota_period = ? AND score < ?
                            ORDER BY score, created_ns DESC LIMIT ?
                        ) RETURNING file_name
                        """,
                        (clip.category, clip.quota_period, clip.score, surplus),
                    )
                )
            values = asdict(clip)
            values["details_json"] = json.dumps(values.pop("details"), separators=(",", ":"))
            await db.execute(
                f"INSERT INTO evidence_clips ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
                tuple(values.values()),
            )
            if alert_ids:
                await db.execute(
                    f"UPDATE alerts SET evidence_clip_id = ?, evidence_status = ? WHERE id IN ({marks})",
                    (clip.id, EVIDENCE_SAVED, *alert_ids),
                )
        return EvidenceClipInsertOutcome(EVIDENCE_SAVED, tuple(str(row["file_name"]) for row in replaced))

    async def set_alert_evidence_status(self, alert_ids: Sequence[str], status: str) -> None:
        if not alert_ids:
            return
        db = self._require_db()
        async with self._write_guard():
            await db.execute(
                f"UPDATE alerts SET evidence_status = ? WHERE id IN ({','.join('?' * len(alert_ids))})",
                (status, *alert_ids),
            )
            await self._commit_if_needed(db)

    async def get_alert(self, alert_id: str) -> dict[str, Any] | None:
        """The alert's row with its clip's ``evidence_file_name`` (None without a clip)."""
        rows = await self.fetch_between_batches(
            "SELECT a.*, e.file_name AS evidence_file_name FROM alerts a "
            "LEFT JOIN evidence_clips e ON e.id = a.evidence_clip_id WHERE a.id = ?",
            (alert_id,),
        )
        return dict(rows[0]) if rows else None

    # Cleanup -----------------------------------------------------------------

    async def count_evidence_clips(self, where_sql: str, params: Sequence[Any]) -> int:
        rows = await self.fetch_between_batches(f"SELECT COUNT(*) FROM evidence_clips WHERE {where_sql}", params)
        return int(rows[0][0])

    async def delete_evidence_clip_batch(self, where_sql: str, params: Sequence[Any]) -> list[str]:
        """Delete up to one batch of matching rows; returns the file names they owned."""
        # Looking first keeps the usual "nothing expired" case free of SQLite's write lock.
        if not await self.fetch_between_batches(f"SELECT 1 FROM evidence_clips WHERE {where_sql} LIMIT 1", params):
            return []
        async with self.retention_write_batch():
            rows = await self._require_db().execute_fetchall(
                "DELETE FROM evidence_clips WHERE id IN "
                f"(SELECT id FROM evidence_clips WHERE {where_sql} LIMIT ?) RETURNING file_name",
                (*params, RETENTION_BATCHES.file_owning_rows_per_delete_batch),
            )
        return [str(row["file_name"]) for row in rows]

    async def withdraw_evidence_clips(self, clip_ids: Sequence[str], *, alert_status: str) -> list[str]:
        """Delete these clips (at most one delete batch) and tell their alerts why; returns the file names."""
        if not clip_ids:
            return []
        db = self._require_db()
        marks = ",".join("?" * len(clip_ids))
        async with self.retention_write_batch():
            await db.execute(
                f"UPDATE alerts SET evidence_status = ? WHERE evidence_clip_id IN ({marks})", (alert_status, *clip_ids)
            )
            rows = await db.execute_fetchall(
                f"DELETE FROM evidence_clips WHERE id IN ({marks}) RETURNING file_name", tuple(clip_ids)
            )
        return [str(row["file_name"]) for row in rows]

    async def evidence_clip_ids_overlapping(self, *, source_node_id: str, start_ns: int, end_ns: int) -> list[str]:
        """Clips of a node (or of no known one) that may hold sound from this span."""
        rows = await self.fetch_between_batches(
            "SELECT id FROM evidence_clips WHERE (source_node_id = ? OR source_node_id IS NULL) "
            "AND event_time_ns - clip_ns <= ? AND event_time_ns + clip_ns >= ?",
            (source_node_id, end_ns, start_ns),
        )
        return [str(row["id"]) for row in rows]

    async def evidence_policy_page(self, *, after_id: str, max_rows: int) -> list[dict[str, Any]]:
        """What the retention policy judges a clip by; the detection may have been reviewed or be gone."""
        rows = await self.fetch_between_batches(
            "SELECT e.id, e.category, e.created_ns, e.label, e.label_confidence, e.details_json, d.review_state, "
            "d.review_label "
            "FROM evidence_clips e LEFT JOIN detections d ON d.id = e.detection_id WHERE e.id > ? ORDER BY e.id LIMIT ?",
            (after_id, max_rows),
        )
        return [dict(row) for row in rows]

    async def evidence_clip_ids_without_alert(self, category: str) -> list[str]:
        """Clips of an alert-owned category whose alert is gone, found one page at a time."""
        unowned: list[str] = []
        last_id = ""
        while True:
            rows = await self.fetch_between_batches(
                "SELECT e.id AS id, EXISTS(SELECT 1 FROM alerts a WHERE a.evidence_clip_id = e.id) AS has_alert "
                "FROM evidence_clips e WHERE e.id > ? AND e.category = ? ORDER BY e.id LIMIT ?",
                (last_id, category, RETENTION_BATCHES.policy_rows_per_batch),
            )
            if not rows:
                return unowned
            unowned.extend(str(row["id"]) for row in rows if not row["has_alert"])
            last_id = str(rows[-1]["id"])

    async def iter_evidence_clip_file_name_pages(self) -> AsyncIterator[list[str]]:
        """Every file name a row references; a failed read raises out of the iteration."""
        last_name = ""
        while True:
            rows = await self.fetch_between_batches(
                "SELECT file_name FROM evidence_clips WHERE file_name > ? ORDER BY file_name LIMIT ?",
                (last_name, RETENTION_BATCHES.snippet_paths_per_page),
            )
            if not rows:
                return
            names = [str(row["file_name"]) for row in rows]
            yield names
            last_name = names[-1]

    async def evidence_file_names_referenced(self, file_names: Sequence[str]) -> set[str]:
        """``file_names``: at most one delete batch, so it fits SQLite's parameter limit."""
        rows = await self.fetch_between_batches(
            f"SELECT file_name FROM evidence_clips WHERE file_name IN ({','.join('?' * len(file_names))})",
            tuple(file_names),
        )
        return {str(row["file_name"]) for row in rows}
