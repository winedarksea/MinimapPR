"""Transcript attribution columns (C3), full-record insert, cursor query, audio retention.

Mixed into :class:`minimappr.storage.db.Storage`. ``Storage.initialize`` adds
the columns through the additive ``_ensure_columns`` migration and then calls
``_ensure_transcript_query_indexes``. The legacy ``Storage.insert_transcript``
(``core/speech_capture.py``) keeps working; new code writes whole
``TranscriptRecord``s with ``insert_transcript_record``.

Cursor ordering is ``(COALESCE(utterance_start_ns, start_ns), id)`` ascending,
so legacy rows without utterance bounds sort by their clip start.
"""

from __future__ import annotations

import base64
import json

from minimappr.core.speech_contracts import TranscriptPage, TranscriptQuery
from minimappr.models import TranscriptRecord

TRANSCRIPT_ATTRIBUTION_COLUMNS: dict[str, str] = {
    "track_id": "TEXT",
    "attribution_tier": "TEXT",
    "zone_ids_json": "TEXT NOT NULL DEFAULT '[]'",
    "conversation_id": "TEXT",
    "utterance_start_ns": "INTEGER",
    "utterance_end_ns": "INTEGER",
    "extraction_method": "TEXT",
    "stt_engine": "TEXT",
    "language": "TEXT",
    "confidence": "REAL",
    "word_timings_json": "TEXT",
}

_TRANSCRIPT_QUERY_INDEXES_DDL = """
CREATE INDEX IF NOT EXISTS idx_transcripts_audio_time
    ON transcripts(COALESCE(utterance_start_ns, start_ns), id);
CREATE INDEX IF NOT EXISTS idx_transcripts_track ON transcripts(track_id, utterance_start_ns);
CREATE INDEX IF NOT EXISTS idx_transcripts_conversation ON transcripts(conversation_id, utterance_start_ns);
"""
_TRANSCRIPT_AUDIO_TIME_SQL = "COALESCE(utterance_start_ns, start_ns)"
_MAX_TRANSCRIPT_PAGE_SIZE = 2000


def encode_transcript_cursor(audio_time_ns: int, transcript_id: str) -> str:
    return base64.urlsafe_b64encode(json.dumps([audio_time_ns, transcript_id]).encode()).decode()


def decode_transcript_cursor(cursor: str) -> tuple[int, str]:
    try:
        audio_time_ns, transcript_id = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        return int(audio_time_ns), str(transcript_id)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid transcript cursor: {cursor!r}") from exc


def _query_filters(query: TranscriptQuery) -> tuple[list[str], list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if query.start_ns is not None:
        clauses.append(f"{_TRANSCRIPT_AUDIO_TIME_SQL} >= ?")
        params.append(query.start_ns)
    if query.end_ns is not None:
        clauses.append(f"{_TRANSCRIPT_AUDIO_TIME_SQL} < ?")
        params.append(query.end_ns)
    for column, value in (
        ("track_id", query.track_id),
        ("conversation_id", query.conversation_id),
        ("node_id", query.node_id),
        ("attribution_tier", query.attribution_tier.value if query.attribution_tier is not None else None),
    ):
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    if query.zone_id is not None:
        clauses.append("EXISTS (SELECT 1 FROM json_each(transcripts.zone_ids_json) WHERE json_each.value = ?)")
        params.append(query.zone_id)
    if query.cursor is not None:
        audio_time_ns, transcript_id = decode_transcript_cursor(query.cursor)
        clauses.append(f"({_TRANSCRIPT_AUDIO_TIME_SQL} > ? OR ({_TRANSCRIPT_AUDIO_TIME_SQL} = ? AND id > ?))")
        params.extend([audio_time_ns, audio_time_ns, transcript_id])
    return clauses, params


class TranscriptStoreMixin:
    async def _ensure_transcript_query_indexes(self) -> None:
        await self._require_db().executescript(_TRANSCRIPT_QUERY_INDEXES_DDL)

    async def insert_transcript_record(self, record: TranscriptRecord) -> str:
        db = self._require_db()
        async with self._write_guard():
            await db.execute(
                "INSERT INTO transcripts ("
                "id, node_id, sensor_id, start_ns, end_ns, text, model, trigger_confidence, audio_path, "
                "detection_id, created_ns, track_id, attribution_tier, zone_ids_json, conversation_id, "
                "utterance_start_ns, utterance_end_ns, extraction_method, stt_engine, language, confidence, "
                "word_timings_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    record.id,
                    record.node_id,
                    record.sensor_id,
                    record.start_ns,
                    record.end_ns,
                    record.text,
                    record.model,
                    record.trigger_confidence,
                    record.audio_path,
                    record.detection_id,
                    record.created_ns,
                    record.track_id,
                    record.attribution_tier,
                    json.dumps(list(record.zone_ids)),
                    record.conversation_id,
                    record.utterance_start_ns,
                    record.utterance_end_ns,
                    record.extraction_method,
                    record.stt_engine,
                    record.language,
                    record.confidence,
                    json.dumps(record.word_timings) if record.word_timings is not None else None,
                ),
            )
            await self._commit_if_needed(db)
        return record.id

    async def query_transcripts(self, query: TranscriptQuery) -> TranscriptPage:
        """Zone / time / track / conversation filtered page in audio-time order."""
        limit = max(1, min(int(query.limit), _MAX_TRANSCRIPT_PAGE_SIZE))
        clauses, params = _query_filters(query)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        db = self._require_db()
        rows = await (
            await db.execute(
                f"SELECT *, {_TRANSCRIPT_AUDIO_TIME_SQL} AS audio_time_ns FROM transcripts{where_sql} "
                f"ORDER BY {_TRANSCRIPT_AUDIO_TIME_SQL} ASC, id ASC LIMIT ?",
                (*params, limit + 1),
            )
        ).fetchall()
        page_rows = [dict(row) for row in rows[:limit]]
        next_cursor = None
        if len(rows) > limit and page_rows:
            last = page_rows[-1]
            next_cursor = encode_transcript_cursor(int(last["audio_time_ns"]), str(last["id"]))
        for row in page_rows:
            row.pop("audio_time_ns", None)
        return TranscriptPage(rows=tuple(page_rows), next_cursor=next_cursor)

    async def count_transcript_audio_older_than(self, cutoff_ns: int) -> int:
        """Rows ``clear_transcript_audio_older_than`` would clear (housekeeping dry run)."""
        row = await (
            await self._require_db().execute(
                "SELECT COUNT(*) FROM transcripts WHERE created_ns < ? AND audio_path IS NOT NULL",
                (cutoff_ns,),
            )
        ).fetchone()
        return int(row[0])

    async def clear_transcript_audio_older_than(self, cutoff_ns: int) -> list[str]:
        """Null ``audio_path`` of rows created before cutoff; return the paths to unlink.

        The transcript text stays (speech audio retention, not transcript retention).
        """
        db = self._require_db()
        async with self._write_guard():
            rows = await (
                await db.execute(
                    "SELECT audio_path FROM transcripts WHERE created_ns < ? AND audio_path IS NOT NULL",
                    (cutoff_ns,),
                )
            ).fetchall()
            await db.execute(
                "UPDATE transcripts SET audio_path = NULL WHERE created_ns < ? AND audio_path IS NOT NULL",
                (cutoff_ns,),
            )
            await self._commit_if_needed(db)
        return [row["audio_path"] for row in rows]
