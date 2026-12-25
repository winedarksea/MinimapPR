"""Outage records and daily audio-loss totals.

All tables are additive: a revision that does not know them ignores them, and
``CREATE TABLE IF NOT EXISTS`` is the migration for an existing database.

* ``audio_outages``: one row per long gap. ``server_end_ns`` NULL while the node
  is still silent, replaced when it returns.
* ``audio_loss_daily``: per node and UTC day, all lost audio including gaps too
  short for a record.
* ``audio_streams``: where each node's stream stood when last saved, so the next
  server process can measure what a restart lost.
* ``audio_server_run``: one row, when the process saving those was last alive.

Rows are timed by the server clock, because a node's own clock may not be set.
"""

from __future__ import annotations

import json
from dataclasses import astuple, dataclass, field, fields
from typing import Any

from minimappr.storage.retention_batching import RETENTION_BATCHES

NANOSECONDS_PER_DAY = 86_400 * 1_000_000_000


@dataclass(slots=True)
class AudioOutageRow:
    id: str
    node_id: str
    server_start_ns: int
    server_end_ns: int | None
    capture_start_ns: int
    capture_end_ns: int | None
    # None: unknown, because the stream restarted or its return was not seen.
    lost_seconds: float | None
    lost_frames: int | None
    node_restarted: bool
    # The server stopping began it: the node was still being heard until then.
    server_was_stopped: bool
    # When a server first stopped during it, whatever began it.
    server_stopped_ns: int | None
    # Above 0 after a server was killed: audio may have arrived for this much longer
    # than was saved, so ``lost_seconds`` may be too high by as much.
    start_uncertain_seconds: float
    # The wall clock changed while no server ran: both times are as read, but the
    # time between them is not how long the outage lasted.
    times_uncertain: bool
    # None: this process was not watching for the whole gap.
    server_longest_stall_seconds: float | None
    server_stalled_seconds: float | None
    node_state_before: dict[str, Any] | None
    node_state_after: dict[str, Any] | None
    is_open: bool


@dataclass(slots=True)
class AudioStreamRow:
    node_id: str
    last_audio_ns: int
    capture_end_ns: int
    position: dict[str, Any]
    node_state: dict[str, Any] | None
    # Set while the stream has been silent since before a server stop.
    server_stopped_ns: int | None
    start_uncertain_seconds: float
    # When the node's own row was last refreshed. Read only.
    node_last_seen_ns: int = 0


@dataclass(frozen=True, slots=True)
class AudioServerRun:
    alive_ns: int
    stopped_cleanly: bool


@dataclass(slots=True)
class AudioLossTotals:
    lost_seconds: float = 0.0
    short_gap_count: int = 0
    short_gap_lost_seconds: float = 0.0
    outage_count: int = 0
    # Outages whose lost audio could not be measured, and those over the record limit.
    outages_with_unknown_loss: int = 0
    outages_without_record: int = 0

    def add(self, other: AudioLossTotals) -> None:
        for total in fields(self):
            setattr(self, total.name, getattr(self, total.name) + getattr(other, total.name))


@dataclass(slots=True)
class AudioLossChanges:
    """Everything waiting to be saved for one node, written as one transaction."""

    # None deletes the row.
    outages: dict[str, AudioOutageRow | None] = field(default_factory=dict)
    totals_by_day: dict[int, AudioLossTotals] = field(default_factory=dict)


_OUTAGE_COLUMNS = tuple(column.name for column in fields(AudioOutageRow))
_JSON_COLUMNS = frozenset({"node_state_before", "node_state_after"})
_BOOLEAN_COLUMNS = frozenset({"node_restarted", "server_was_stopped", "times_uncertain", "is_open"})
_TOTAL_COLUMNS = tuple(column.name for column in fields(AudioLossTotals))


async def ensure_audio_outage_tables(db: Any) -> None:
    await db.execute(
        """
        CREATE TABLE IF NOT EXISTS audio_outages (
            id TEXT PRIMARY KEY,
            node_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
            server_start_ns INTEGER NOT NULL,
            server_end_ns INTEGER,
            capture_start_ns INTEGER NOT NULL,
            capture_end_ns INTEGER,
            lost_seconds REAL,
            lost_frames INTEGER,
            node_restarted INTEGER NOT NULL,
            server_was_stopped INTEGER NOT NULL,
            server_stopped_ns INTEGER,
            start_uncertain_seconds REAL NOT NULL,
            times_uncertain INTEGER NOT NULL,
            server_longest_stall_seconds REAL,
            server_stalled_seconds REAL,
            node_state_before TEXT,
            node_state_after TEXT,
            is_open INTEGER NOT NULL
        )
        """
    )
    await db.execute("CREATE INDEX IF NOT EXISTS idx_audio_outages_start ON audio_outages(server_start_ns)")
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_audio_outages_node_start ON audio_outages(node_id, server_start_ns)"
    )
    await db.execute(
        """
        CREATE TABLE IF NOT EXISTS audio_loss_daily (
            node_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
            day_start_ns INTEGER NOT NULL,
            lost_seconds REAL NOT NULL,
            short_gap_count INTEGER NOT NULL,
            short_gap_lost_seconds REAL NOT NULL,
            outage_count INTEGER NOT NULL,
            outages_with_unknown_loss INTEGER NOT NULL,
            outages_without_record INTEGER NOT NULL,
            PRIMARY KEY (node_id, day_start_ns)
        )
        """
    )
    await db.execute("CREATE INDEX IF NOT EXISTS idx_audio_loss_daily_day ON audio_loss_daily(day_start_ns)")
    await db.execute(
        """
        CREATE TABLE IF NOT EXISTS audio_streams (
            node_id TEXT PRIMARY KEY REFERENCES nodes(id) ON DELETE CASCADE,
            last_audio_ns INTEGER NOT NULL,
            capture_end_ns INTEGER NOT NULL,
            position TEXT NOT NULL,
            node_state TEXT,
            server_stopped_ns INTEGER,
            start_uncertain_seconds REAL NOT NULL
        )
        """
    )
    await db.execute("CREATE INDEX IF NOT EXISTS idx_audio_streams_last_audio ON audio_streams(last_audio_ns)")
    await db.execute(
        """
        CREATE TABLE IF NOT EXISTS audio_server_run (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            alive_ns INTEGER NOT NULL,
            stopped_cleanly INTEGER NOT NULL
        )
        """
    )


def _outage_values(row: AudioOutageRow) -> tuple[Any, ...]:
    return tuple(
        json.dumps(value, separators=(",", ":")) if name in _JSON_COLUMNS and value is not None else value
        for name, value in ((name, getattr(row, name)) for name in _OUTAGE_COLUMNS)
    )


def _outage_from_row(row: Any) -> AudioOutageRow:
    values = {name: row[name] for name in _OUTAGE_COLUMNS}
    for name in _JSON_COLUMNS:
        values[name] = json.loads(values[name]) if values[name] else None
    for name in _BOOLEAN_COLUMNS:
        values[name] = bool(values[name])
    return AudioOutageRow(**values)


class AudioOutageStoreMixin:
    async def save_audio_loss_changes(self, node_id: str, changes: AudioLossChanges) -> None:
        """All or nothing, so a caller that retries cannot count a loss twice."""
        db = self._require_db()
        # The short wait keeps ingest writes from queueing behind a record while
        # the other process holds SQLite's lock. The caller tries again.
        async with self.begin_batch(write_lock_wait_ms=RETENTION_BATCHES.write_lock_wait_ms):
            for outage_id, row in changes.outages.items():
                if row is None:
                    await db.execute("DELETE FROM audio_outages WHERE id = ?", (outage_id,))
                    continue
                updates = ", ".join(f"{name} = excluded.{name}" for name in _OUTAGE_COLUMNS if name != "id")
                await db.execute(
                    f"INSERT INTO audio_outages ({', '.join(_OUTAGE_COLUMNS)}) "
                    f"VALUES ({', '.join('?' * len(_OUTAGE_COLUMNS))}) ON CONFLICT(id) DO UPDATE SET {updates}",
                    _outage_values(row),
                )
            additions = ", ".join(f"{name} = {name} + excluded.{name}" for name in _TOTAL_COLUMNS)
            for day_start_ns, totals in changes.totals_by_day.items():
                await db.execute(
                    f"INSERT INTO audio_loss_daily (node_id, day_start_ns, {', '.join(_TOTAL_COLUMNS)}) "
                    f"VALUES (?, ?, {', '.join('?' * len(_TOTAL_COLUMNS))}) "
                    f"ON CONFLICT(node_id, day_start_ns) DO UPDATE SET {additions}",
                    (node_id, day_start_ns, *astuple(totals)),
                )

    async def save_audio_streams(
        self,
        streams: list[AudioStreamRow],
        *,
        ended_node_ids: list[str],
        server_alive_ns: int,
        stopped_cleanly: bool,
    ) -> None:
        """All or nothing: the streams are as recent as the sign of life."""
        db = self._require_db()
        async with self.begin_batch(write_lock_wait_ms=RETENTION_BATCHES.write_lock_wait_ms):
            await db.executemany("DELETE FROM audio_streams WHERE node_id = ?", [(node_id,) for node_id in ended_node_ids])
            # A node deleted meanwhile is skipped, not an error that fails the others.
            await db.executemany(
                "INSERT OR REPLACE INTO audio_streams (node_id, last_audio_ns, capture_end_ns, position, node_state, "
                "server_stopped_ns, start_uncertain_seconds) "
                "SELECT ?1, ?2, ?3, ?4, ?5, ?6, ?7 WHERE EXISTS (SELECT 1 FROM nodes WHERE id = ?1)",
                [
                    (
                        stream.node_id,
                        stream.last_audio_ns,
                        stream.capture_end_ns,
                        json.dumps(stream.position),
                        None if stream.node_state is None else json.dumps(stream.node_state),
                        stream.server_stopped_ns,
                        stream.start_uncertain_seconds,
                    )
                    for stream in streams
                ],
            )
            await db.execute(
                "INSERT OR REPLACE INTO audio_server_run (id, alive_ns, stopped_cleanly) VALUES (1, ?, ?)",
                (server_alive_ns, stopped_cleanly),
            )

    async def last_audio_server_run(self) -> AudioServerRun | None:
        rows = list(await self._require_db().execute_fetchall("SELECT * FROM audio_server_run"))
        return AudioServerRun(rows[0]["alive_ns"], bool(rows[0]["stopped_cleanly"])) if rows else None

    async def list_audio_streams(self) -> list[AudioStreamRow]:
        rows = await self._require_db().execute_fetchall(
            "SELECT s.*, n.last_seen_ns FROM audio_streams s JOIN nodes n ON n.id = s.node_id"
        )
        return [
            AudioStreamRow(
                node_id=row["node_id"],
                last_audio_ns=row["last_audio_ns"],
                capture_end_ns=row["capture_end_ns"],
                position=json.loads(row["position"]),
                node_state=json.loads(row["node_state"]) if row["node_state"] else None,
                server_stopped_ns=row["server_stopped_ns"],
                start_uncertain_seconds=row["start_uncertain_seconds"],
                node_last_seen_ns=row["last_seen_ns"],
            )
            for row in rows
        ]

    async def list_open_audio_outages(self) -> list[AudioOutageRow]:
        rows = await self._require_db().execute_fetchall("SELECT * FROM audio_outages WHERE is_open")
        return [_outage_from_row(row) for row in rows]

    async def count_audio_outages_by_day(self, *, since_ns: int) -> dict[tuple[str, int], int]:
        """Records per (node, start of the UTC day)."""
        rows = await self._require_db().execute_fetchall(
            f"SELECT node_id, server_start_ns - server_start_ns % {NANOSECONDS_PER_DAY} AS day_start_ns, "
            "COUNT(*) AS records FROM audio_outages WHERE server_start_ns >= ? GROUP BY 1, 2",
            (since_ns,),
        )
        return {(row["node_id"], row["day_start_ns"]): row["records"] for row in rows}

    async def list_audio_outages(self, *, node_id: str | None, since_ns: int, limit: int) -> list[AudioOutageRow]:
        """Newest first. An outage still open is listed however long ago it began."""
        db = self._require_db()
        rows = await db.execute_fetchall(
            "SELECT * FROM audio_outages WHERE (?1 IS NULL OR node_id = ?1) "
            "AND (is_open OR COALESCE(server_end_ns, server_start_ns) >= ?2) "
            "ORDER BY server_start_ns DESC LIMIT ?3",
            (node_id, since_ns, limit),
        )
        return [_outage_from_row(row) for row in rows]

    async def list_daily_audio_loss(
        self, *, node_id: str | None, since_ns: int
    ) -> list[tuple[str, int, AudioLossTotals]]:
        """(node, start of the UTC day, totals), newest day first."""
        db = self._require_db()
        rows = await db.execute_fetchall(
            "SELECT * FROM audio_loss_daily WHERE day_start_ns >= ?1 AND (?2 IS NULL OR node_id = ?2) "
            "ORDER BY day_start_ns DESC, node_id",
            (since_ns, node_id),
        )
        return [
            (row["node_id"], row["day_start_ns"], AudioLossTotals(**{name: row[name] for name in _TOTAL_COLUMNS}))
            for row in rows
        ]
