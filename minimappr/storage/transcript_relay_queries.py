"""Transcript queries for the split-process live relay and the speech-audio orphan sweep.

Free functions over a :class:`minimappr.storage.db.Storage` instead of a
``Storage`` mixin, so they ship without editing the hot ``storage/db.py``.
They use the same connection / write-guard / commit primitives the storage
mixins use, so they behave identically to a ``Storage`` method.

Relay cursor = SQLite ``rowid`` (``transcripts`` is a rowid table). Only one
connection writes at a time, so rowids become visible in strictly increasing
order: ``rowid > cursor`` never skips a committed row. The one exception is
rowid reuse after the newest rows are deleted (``max(rowid) + 1``), which the
relay detects with :func:`max_transcript_rowid` (see ``transcript_live_relay``).
"""

from __future__ import annotations

from collections.abc import Sequence


async def max_transcript_rowid(storage) -> int:
    """Largest rowid in ``transcripts``; 0 for an empty table."""
    db = storage._require_db()
    row = await (await db.execute("SELECT COALESCE(MAX(rowid), 0) AS max_rowid FROM transcripts")).fetchone()
    return int(row["max_rowid"])


async def list_transcripts_after_rowid(storage, *, after_rowid: int, limit: int) -> list[dict]:
    """Rows with ``rowid > after_rowid`` in rowid (commit) order; each carries ``relay_rowid``."""
    db = storage._require_db()
    rows = await (
        await db.execute(
            "SELECT rowid AS relay_rowid, * FROM transcripts WHERE rowid > ? ORDER BY rowid ASC LIMIT ?",
            (int(after_rowid), int(limit)),
        )
    ).fetchall()
    return [dict(row) for row in rows]


async def list_transcript_audio_references(storage) -> list[dict]:
    """``{id, audio_path, created_ns}`` of every row that references an audio file."""
    db = storage._require_db()
    rows = await (
        await db.execute("SELECT id, audio_path, created_ns FROM transcripts WHERE audio_path IS NOT NULL")
    ).fetchall()
    return [dict(row) for row in rows]


async def clear_transcript_audio_paths(storage, transcript_ids: Sequence[str]) -> int:
    """Null ``audio_path`` on the given rows (the text stays); returns rows changed."""
    if not transcript_ids:
        return 0
    db = storage._require_db()
    async with storage._write_guard():
        cursor = await db.executemany(
            "UPDATE transcripts SET audio_path = NULL WHERE id = ? AND audio_path IS NOT NULL",
            [(transcript_id,) for transcript_id in transcript_ids],
        )
        await storage._commit_if_needed(db)
    # sqlite3 executemany rowcount is the total over all parameter sets.
    return int(cursor.rowcount)
