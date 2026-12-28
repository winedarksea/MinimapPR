"""Retention passes over detections, snippets and large artifacts.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db`` /
``_write_guard`` / ``_commit_if_needed`` and the embedding mixin). The policy
pass lives in ``policy_retention_pass``. Every pass mutates rows under the
write guard in small batches (``retention_batching``), then unlinks the files
those rows owned after releasing it: ``exists``/``unlink`` on a slow disk must
not stall every other writer (the ingest batch commits share this guard).

File deletion happens after the commit. A crash between the two leaves a file
with no row, which the snippet orphan sweep reclaims; the reverse order would
leave rows pointing at audio that no longer exists.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from minimappr.cleanup_policy import CleanupPolicy
from minimappr.cleanup_steps import FAILED_TABLES_KEY, describe_error
from minimappr.storage.alert_action_store import expired_alert_actions
from minimappr.storage.audio_outage_store import NANOSECONDS_PER_DAY
from minimappr.storage.detection_owned_files import (
    FileUnlinkOutcome,
    collect_detection_owned_file_paths,
    unlink_file_paths,
)
from minimappr.storage.expired_row_scan import ExpiredRowScanMixin, KeptRowScanProgress, RowAgeLimit
from minimappr.storage.policy_retention_pass import (
    MANAGED_FILE_TABLES,
    NANOSECONDS_PER_SECOND,
    PROTECTED_RETENTION_TIERS,
)
from minimappr.storage.retention_batching import RETENTION_BATCHES
from minimappr.storage.retention_write_batch import run_to_completion

logger = logging.getLogger(__name__)

# (summary key, table, age predicate on one ``?`` threshold)
_OPERATIONAL_TTL_PREDICATES: tuple[tuple[str, str, str], ...] = (
    ("pings", "pings", "retention_tier NOT IN ('config', 'permanent') AND timestamp_ns <= ?"),
    ("bit_reports", "bit_reports", "timestamp_ns <= ?"),
    ("track_updates", "track_updates", "timestamp_ns <= ?"),
    ("alerts", "alerts", "timestamp_ns <= ?"),
    ("environment", "environment", "timestamp_ns <= ?"),
    ("dropped_tracks", "tracks", "status = 'dropped' AND last_seen_ns <= ?"),
    # Also while still open: a node away for that long is not coming back. If it
    # does, its record is written again, complete.
    (
        "audio_outages",
        "audio_outages",
        "server_start_ns <= ?1 AND COALESCE(server_end_ns, server_start_ns) <= ?1",
    ),
    ("audio_streams", "audio_streams", "last_audio_ns <= ?"),
    ("detection_list_changes", "detection_list_changes", "changed_ns <= ?"),
    # By the end of the day, so a day is not cut short.
    ("audio_loss_daily", "audio_loss_daily", f"day_start_ns <= ? - {NANOSECONDS_PER_DAY}"),
)
# Deleting these rows also deletes files.
_TABLES_OWNING_FILES = frozenset({"detections", "large_artifacts"})
# Summary keys of rows that hold protected audio or decide about it: an alert owns its
# evidence and lengthens its detection's life, a track can name an artifact's label.
ROWS_A_POLICY_CAN_PROTECT = frozenset({"detections", "large_artifacts", "alerts", "alert_actions", "dropped_tracks"})
# Path parameters per reference lookup; four lookups per chunk stay far below
# SQLite's bound-parameter limit.
_REFERENCED_PATH_QUERY_CHUNK = 500


class RetentionCleanupStoreMixin(ExpiredRowScanMixin):
    async def iter_detection_snippet_path_pages(self) -> AsyncIterator[list[str]]:
        """Every snippet path a detection row references, one page at a time.

        A failed read raises out of the iteration. Callers deleting what is
        *not* listed must let that abort them: a partial list is not an answer.
        """
        last_path = ""
        while True:
            rows = await self.fetch_between_batches(
                "SELECT snippet_path FROM detections WHERE snippet_path > ? ORDER BY snippet_path LIMIT ?",
                (last_path, RETENTION_BATCHES.snippet_paths_per_page),
            )
            paths = [str(row["snippet_path"]) for row in rows]
            if not paths:
                return
            yield paths
            last_path = paths[-1]

    async def paths_referenced_by_rows(self, paths: list[str]) -> set[str]:
        """Which of ``paths`` a detection or training-example row references.

        Waits for an assembly batch still in flight, so its reference counts.
        """
        referenced: set[str] = set()
        unique_paths = list(dict.fromkeys(paths))
        for start in range(0, len(unique_paths), _REFERENCED_PATH_QUERY_CHUNK):
            chunk = unique_paths[start : start + _REFERENCED_PATH_QUERY_CHUNK]
            placeholders = ",".join("?" * len(chunk))
            rows = await self.fetch_between_batches(
                f"""
                SELECT snippet_path AS path FROM detections WHERE snippet_path IN ({placeholders})
                UNION SELECT audio_path FROM training_examples WHERE audio_path IN ({placeholders})
                UNION SELECT manifest_path FROM training_examples WHERE manifest_path IN ({placeholders})
                UNION SELECT embedding_path FROM training_examples WHERE embedding_path IN ({placeholders})
                """,
                (*chunk, *chunk, *chunk, *chunk),
            )
            referenced.update(str(row[0]) for row in rows)
        return referenced

    async def _unlink_released_paths(
        self, paths: list[str], *, decided_at_wall_clock_ns: int, dry_run: bool = False
    ) -> FileUnlinkOutcome:
        """Unlink files whose rows were released, after the write guard is dropped.

        Snippet paths are deterministic (``<detection id>.wav``): an assembly
        upgrade can rewrite one and point a row back at it between our commit and
        this unlink. A path a row references again is skipped, and so is a file
        modified after the decision (the upgrade wrote it before its row landed).
        """
        if not paths:
            return FileUnlinkOutcome()
        referenced = await self.paths_referenced_by_rows(paths)
        released = [path for path in paths if path not in referenced]
        return await asyncio.to_thread(
            unlink_file_paths, released, dry_run=dry_run, modified_before_ns=decided_at_wall_clock_ns
        )

    async def release_detection_snippet(self, detection_id: str) -> None:
        """Take one row's audio away: path, embedding and file."""
        db = self._require_db()
        async with self._write_guard():
            decided_at_wall_clock_ns = time.time_ns()
            row = await (
                await db.execute(
                    "SELECT snippet_path FROM detections WHERE id = ? AND snippet_path IS NOT NULL", (detection_id,)
                )
            ).fetchone()
            if row is None:
                return
            await db.execute(
                "UPDATE detections SET snippet_path = NULL, snippet_expires_ns = NULL WHERE id = ?", (detection_id,)
            )
            await self._delete_detection_embeddings_in_transaction([detection_id])
            await self._commit_if_needed(db)
        await self._unlink_released_paths(
            [str(row["snippet_path"])], decided_at_wall_clock_ns=decided_at_wall_clock_ns
        )

    async def cleanup_expired_snippets(self, now_ns: int) -> int:
        db = self._require_db()
        async with self._write_guard():
            decided_at_wall_clock_ns = time.time_ns()
            rows = await (
                await db.execute(
                    """
                    SELECT id, snippet_path
                    FROM detections
                    WHERE snippet_path IS NOT NULL
                    AND snippet_expires_ns IS NOT NULL
                    AND snippet_expires_ns <= ?
                    """,
                    (now_ns,),
                )
            ).fetchall()
            detection_ids = [str(row["id"]) for row in rows]
            await db.executemany(
                "UPDATE detections SET snippet_path = NULL, snippet_expires_ns = NULL WHERE id = ?",
                ((detection_id,) for detection_id in detection_ids),
            )
            # Embeddings expire with the audio they describe.
            await self._delete_detection_embeddings_in_transaction(detection_ids)
            await self._commit_if_needed(db)
        await self._unlink_released_paths(
            [str(row["snippet_path"]) for row in rows], decided_at_wall_clock_ns=decided_at_wall_clock_ns
        )
        return len(rows)

    async def _delete_rows_in_batches(
        self, table: str, where_sql: str, params: tuple[Any, ...], *, batch_rows: int | None = None
    ) -> int:
        """Delete every matching row, releasing the write guard between batches."""
        db = self._require_db()
        batch_rows = batch_rows or RETENTION_BATCHES.rows_per_delete_batch
        deleted_total = 0
        # Looking first keeps the usual "nothing expired" case free of SQLite's
        # write lock, which the API process shares.
        while await self._any_row_matches(table, where_sql, params):
            async with self.retention_write_batch():
                cursor = await db.execute(
                    f"DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} WHERE {where_sql} LIMIT ?)",
                    (*params, batch_rows),
                )
            await self._checkpoint_wal()
            deleted = max(0, cursor.rowcount)
            deleted_total += deleted
            if deleted < batch_rows:
                break
        return deleted_total

    async def delete_transcripts_older_than(self, cutoff_ns: int) -> list[str]:
        """Delete transcript rows older than cutoff_ns; return their audio_paths."""
        db = self._require_db()
        where_sql = "created_ns < ?"
        audio_paths: list[str] = []
        while await self._any_row_matches("transcripts", where_sql, (cutoff_ns,)):
            async with self.retention_write_batch():
                rows = await db.execute_fetchall(
                    f"DELETE FROM transcripts WHERE rowid IN (SELECT rowid FROM transcripts WHERE {where_sql} LIMIT ?) "
                    "RETURNING audio_path",
                    (cutoff_ns, RETENTION_BATCHES.rows_per_delete_batch),
                )
            await self._checkpoint_wal()
            audio_paths.extend(str(row["audio_path"]) for row in rows if row["audio_path"])
        return audio_paths

    async def _any_row_matches(self, table: str, where_sql: str, params: tuple[Any, ...]) -> bool:
        return bool(await self.fetch_between_batches(f"SELECT 1 FROM {table} WHERE {where_sql} LIMIT 1", params))

    async def _count_rows(self, table: str, where_sql: str, params: tuple[Any, ...]) -> int:
        rows = await self.fetch_between_batches(f"SELECT COUNT(*) FROM {table} WHERE {where_sql}", params)
        return int(rows[0][0])

    async def _delete_rows_and_owned_files(
        self, table: str, where_sql: str, params: tuple[Any, ...]
    ) -> tuple[int, int]:
        """Delete matching detections or artifacts with their files: (rows, file errors)."""
        rows_deleted = delete_errors = 0
        while await self._any_row_matches(table, where_sql, params):
            rows_in_batch, batch_errors = await run_to_completion(
                self._delete_batch_and_owned_files(table, where_sql, params)
            )
            rows_deleted += rows_in_batch
            delete_errors += batch_errors
            await self._checkpoint_wal()
        return rows_deleted, delete_errors

    async def _delete_batch_and_owned_files(
        self, table: str, where_sql: str, params: tuple[Any, ...]
    ) -> tuple[int, int]:
        db = self._require_db()
        async with self.retention_write_batch():
            decided_at_wall_clock_ns = time.time_ns()
            rows = await db.execute_fetchall(
                f"SELECT id FROM {table} WHERE {where_sql} LIMIT ?",
                (*params, RETENTION_BATCHES.file_owning_rows_per_delete_batch),
            )
            ids = tuple(row["id"] for row in rows)
            id_list = ",".join("?" * len(ids))
            if table == "detections":
                # Collected before the DELETE: it cascades the training_examples
                # rows away, and their files would be unreachable afterwards.
                paths = await collect_detection_owned_file_paths(db, f"d.id IN ({id_list})", ids)
            else:
                path_rows = await db.execute_fetchall(f"SELECT path FROM {table} WHERE id IN ({id_list})", ids)
                paths = [str(row["path"]) for row in path_rows if row["path"]]
            cursor = await db.execute(f"DELETE FROM {table} WHERE id IN ({id_list})", ids)
        outcome = await self._unlink_released_paths(paths, decided_at_wall_clock_ns=decided_at_wall_clock_ns)
        return max(0, cursor.rowcount), outcome.delete_errors

    async def _delete_rows_no_rule_keeps(
        self, limit: RowAgeLimit, policy: CleanupPolicy, now_ns: int, progress: KeptRowScanProgress | None, dry_run: bool
    ) -> tuple[int, int]:
        """(rows deleted, file errors); ``dry_run`` counts the rows."""
        managed = MANAGED_FILE_TABLES[limit.table]
        batch_rows = RETENTION_BATCHES.file_owning_rows_per_delete_batch
        rows_deleted = delete_errors = 0
        async for rows in self.expired_rows_not_kept(limit, policy, now_ns, None if dry_run else progress):
            if dry_run:
                rows_deleted += len(rows)
                continue
            for start in range(0, len(rows), batch_rows):
                batch = rows[start : start + batch_rows]
                # A review or an alert since the decision can mean "keep": such a row waits for its next turn.
                deleted, errors = await self._delete_rows_and_owned_files(
                    limit.table,
                    f"id IN ({managed.unchanged_ids_sql(len(batch))}) AND {limit.where_sql}",
                    (*managed.decided_parameters(batch), *limit.params),
                )
                rows_deleted += deleted
                delete_errors += errors
        return rows_deleted, delete_errors

    async def cleanup_retention(
        self,
        *,
        now_ns: int,
        tier_ttls_seconds: dict[str, int],
        operational_ttls_seconds: dict[str, int] | None = None,
        policy: CleanupPolicy | None = None,
        kept_row_progress: KeptRowScanProgress | None = None,
        held_back_rows: frozenset[str] = frozenset(),
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Age out rows per tier and per operational table.

        Rows whose file a rule in the operator's ``policy`` still keeps stay (with
        ``kept_row_progress`` only some of them are judged again per call), and so do all
        of ``held_back_rows`` (summary keys). A table that fails is named under
        ``failed_tables``; the ones after it are still cleaned.

        ``dry_run`` counts the rows (and nothing else) a real run would delete.
        """
        summary: dict[str, Any] = {
            "observations": 0,
            "detections": 0,
            "pings": 0,
            "large_artifacts": 0,
            "bit_reports": 0,
            "track_updates": 0,
            "alerts": 0,
            "alert_actions": 0,
            "environment": 0,
            "dropped_tracks": 0,
            "audio_outages": 0,
            "audio_streams": 0,
            "audio_loss_daily": 0,
            "detection_list_changes": 0,
            "file_delete_errors": 0,
        }
        operational_ttls = operational_ttls_seconds or {}

        failed_tables: dict[str, str] = {}

        @contextlib.asynccontextmanager
        async def failure_noted(key: str) -> AsyncIterator[None]:
            try:
                yield
            except Exception as error:  # noqa: BLE001 - the tables after it must still be cleaned
                logger.exception("Row retention failed for %s, the other tables go on", key)
                failed_tables[key] = describe_error(error)

        async def expire_rows(key: str, table: str, where_sql: str, params: tuple[Any, ...]) -> None:
            if key in held_back_rows:
                return
            async with failure_noted(key):
                await delete_or_count_rows(key, table, where_sql, params)

        async def expire_rows_owning_files(limits: tuple[RowAgeLimit, ...]) -> None:
            for limit in limits:
                if limit.table in held_back_rows:
                    continue
                if policy is None or not policy.operator_may_keep_files:
                    await expire_rows(limit.table, limit.table, limit.where_sql, limit.params)
                    continue
                async with failure_noted(limit.table):
                    rows_deleted, delete_errors = await self._delete_rows_no_rule_keeps(
                        limit, policy, now_ns, kept_row_progress, dry_run
                    )
                    summary[limit.table] += rows_deleted
                    summary["file_delete_errors"] += delete_errors

        async def delete_or_count_rows(key: str, table: str, where_sql: str, params: tuple[Any, ...]) -> None:
            if dry_run:
                summary[key] += await self._count_rows(table, where_sql, params)
            elif table in _TABLES_OWNING_FILES:
                rows_deleted, delete_errors = await self._delete_rows_and_owned_files(table, where_sql, params)
                summary[key] += rows_deleted
                summary["file_delete_errors"] += delete_errors
            else:
                batch_rows = RETENTION_BATCHES.tracks_per_delete_batch if table == "tracks" else None
                summary[key] += await self._delete_rows_in_batches(table, where_sql, params, batch_rows=batch_rows)

        for tier, ttl_s in tier_ttls_seconds.items():
            if tier in PROTECTED_RETENTION_TIERS or ttl_s < 0:
                continue
            threshold_ns = now_ns - int(ttl_s * NANOSECONDS_PER_SECOND)
            tier_age = (tier, threshold_ns)
            await expire_rows("observations", "observations", "retention_tier = ? AND created_ns <= ?", tier_age)
            await expire_rows_owning_files((
                RowAgeLimit("detections", "timestamp_ns", *tier_age),
                RowAgeLimit("large_artifacts", "created_ns", *tier_age),
                # Its own date of expiry, whatever the age limit of its tier.
                RowAgeLimit("large_artifacts", "expires_ns", tier, now_ns, created_after_ns=threshold_ns),
            ))
            if "pings" not in operational_ttls:
                await expire_rows("pings", "pings", "retention_tier = ? AND timestamp_ns <= ?", tier_age)

        for key, table, where_sql in _OPERATIONAL_TTL_PREDICATES:
            ttl_s = operational_ttls.get(key)
            if ttl_s is None or ttl_s < 0:
                continue
            await expire_rows(key, table, where_sql, (now_ns - int(ttl_s * NANOSECONDS_PER_SECOND),))
        # After the alerts, so the actions of those just deleted go too.
        where_sql, cutoffs_ns = expired_alert_actions(now_ns=now_ns, operational_ttls_seconds=operational_ttls)
        await expire_rows("alert_actions", "alert_actions", where_sql, cutoffs_ns)
        if failed_tables:
            summary[FAILED_TABLES_KEY] = failed_tables
        return summary
