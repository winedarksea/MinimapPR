"""The policy pass: which snippets and artifacts are past their allowed age.

Rows are read and judged without the write guard, because evaluating the
operator's rules for tens of thousands of rows takes about a second. By the
time a decision is applied the row may have changed (reclassified, reviewed,
an alert raised on it), so the statement that releases the file repeats every
input of the decision and skips rows that no longer match. A skipped row is
judged afresh on a later pass.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any

from minimappr.classifiers.birdnet_threshold_set import birdnet_model_version_for_classification_features
from minimappr.cleanup_policy import CleanupPolicy
from minimappr.storage.detection_owned_files import FileUnlinkOutcome, unlink_file_paths
from minimappr.storage.retention_batching import RETENTION_BATCHES, SCAN_START, PolicyScanProgress
from minimappr.storage.retention_write_batch import RetentionWriteBatchMixin, run_to_completion
from minimappr.storage.wal_checkpoint import checkpoint_wal_passively

NANOSECONDS_PER_SECOND = 1_000_000_000
# Operator/config-owned rows that no age-based pass may touch.
PROTECTED_RETENTION_TIERS = frozenset({"config", "permanent"})


@dataclass(frozen=True, slots=True)
class _ManagedFileTable:
    """How to read, judge and release one kind of policy-managed file.

    ``decision_inputs`` maps a name to the SQL producing it. The same
    expressions select the rows and re-check them, so the two cannot diverge.
    """

    decision_inputs: dict[str, str]
    source_table: str
    source_id: str
    joins: str
    scan_key: tuple[str, str]
    release_statement: str
    max_age_field: str

    def page_sql(self) -> str:
        columns = ", ".join(f"{sql} AS {name}" for name, sql in self.decision_inputs.items())
        key_text, key_rowid = self.scan_key
        return f"""
            SELECT {columns}, {key_text} AS scan_key_text, {key_rowid} AS scan_key_rowid
            FROM {self.source_table} {self.joins}
            WHERE ({key_text}, {key_rowid}) > (?, ?)
            ORDER BY {key_text}, {key_rowid}
            LIMIT ?
        """

    def inputs_of_rows_sql(self, row_count: int, *, id_column: str | None = None) -> str:
        columns = ", ".join(f"{sql} AS {name}" for name, sql in self.decision_inputs.items())
        marks = ",".join("?" * row_count)
        return f"SELECT {columns} FROM {self.source_table} {self.joins} WHERE {id_column or self.source_id} IN ({marks})"

    def unchanged_ids_sql(self, row_count: int) -> str:
        """Ids of the decided rows whose inputs are still the ones they were judged by."""
        names = list(self.decision_inputs)
        values = ", ".join([f"({', '.join('?' * len(names))})"] * row_count)
        # IS, not =: a NULL input that is still NULL is unchanged.
        unchanged = " AND ".join(f"{sql} IS decided.{name}" for name, sql in self.decision_inputs.items())
        # CROSS JOIN keeps SQLite looking rows up from the few decided ones.
        return f"""
            WITH decided({', '.join(names)}) AS (VALUES {values})
            SELECT {self.source_id}
            FROM decided CROSS JOIN {self.source_table} ON {self.source_id} = decided.id {self.joins}
            WHERE {unchanged}
        """

    def decided_parameters(self, rows: list[Any]) -> list[Any]:
        return [row[name] for row in rows for name in self.decision_inputs]

    def release_sql(self, row_count: int) -> str:
        return f"{self.release_statement} WHERE id IN ({self.unchanged_ids_sql(row_count)}) RETURNING id"


_HAS_ALERT_SQL = "EXISTS(SELECT 1 FROM alerts a WHERE a.detection_id = d.id)"

_SNIPPETS = _ManagedFileTable(
    decision_inputs={
        "id": "d.id",
        "path": "d.snippet_path",
        "recorded_ns": "d.timestamp_ns",
        "label": "d.label",
        "label_confidence": "d.label_confidence",
        "retention_tier": "d.retention_tier",
        "review_state": "d.review_state",
        "review_label": "d.review_label",
        "feature_summary_json": "d.feature_summary_json",
        "has_alert": _HAS_ALERT_SQL,
    },
    source_table="detections d",
    source_id="d.id",
    joins="",
    # Only rows that own audio have a key greater than the start position.
    scan_key=("d.snippet_path", "d.rowid"),
    release_statement="UPDATE detections SET snippet_path = NULL, snippet_expires_ns = NULL",
    max_age_field="snippet_max_age_seconds",
)

_ARTIFACTS = _ManagedFileTable(
    decision_inputs={
        "id": "la.id",
        "source_detection_id": "la.source_detection_id",
        "path": "la.path",
        "recorded_ns": "la.created_ns",
        "label": "COALESCE(d.label, t.label)",
        "label_confidence": "d.label_confidence",
        "retention_tier": "la.retention_tier",
        "review_state": "d.review_state",
        "review_label": "d.review_label",
        "feature_summary_json": "d.feature_summary_json",
        "has_alert": _HAS_ALERT_SQL,
    },
    source_table="large_artifacts la",
    source_id="la.id",
    joins="LEFT JOIN detections d ON d.id = la.source_detection_id LEFT JOIN tracks t ON t.id = la.source_track_id",
    scan_key=("la.id", "la.rowid"),
    release_statement="DELETE FROM large_artifacts",
    max_age_field="artifact_max_age_seconds",
)


MANAGED_FILE_TABLES = {"detections": _SNIPPETS, "large_artifacts": _ARTIFACTS}


@dataclass(slots=True)
class _ReleaseTotals:
    rows_released: int = 0
    files_deleted: int = 0
    delete_errors: int = 0


def _feature_summary(raw: str | None) -> dict[str, Any]:
    if raw is None:
        return {}
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _policy_match_context(row: Any) -> dict[str, Any]:
    features = _feature_summary(row["feature_summary_json"])
    return {
        "label": row["label"],
        "classifier": features.get("winner_member"),
        "retention_tier": row["retention_tier"],
        "trigger_source": "alert" if row["has_alert"] else None,
        # Without these, any rule carrying a confidence/label_source/review_state
        # criterion can never match (see RetentionMatchCriteria.matches).
        "confidence": row["label_confidence"],
        "label_source": features.get("label_source"),
        "review_state": row["review_state"],
        "review_label": row["review_label"],
        # W3-birdnet-cutover: judge BirdNET confidence on the scale of the model
        # that scored this row.
        "birdnet_model_version": birdnet_model_version_for_classification_features(features),
    }


def _expired_rows(rows: list[Any], table: _ManagedFileTable, policy: CleanupPolicy, now_ns: int) -> list[Any]:
    expired = []
    for row in rows:
        if row["retention_tier"] in PROTECTED_RETENTION_TIERS:
            continue
        max_age_seconds = getattr(policy.resolve_for_context(_policy_match_context(row)), table.max_age_field)
        if max_age_seconds is None:
            continue
        if int(row["recorded_ns"]) <= now_ns - int(max_age_seconds * NANOSECONDS_PER_SECOND):
            expired.append(row)
    return expired


def ids_kept_by_operator(
    rows: list[Any], table: _ManagedFileTable, policy: CleanupPolicy, now_ns: int, *, id_name: str = "id"
) -> set[str]:
    """Of rows past their own age limit, those whose file a rule of the policy file still keeps."""
    return {
        str(row[id_name])
        for row in rows
        if row["path"]
        and policy.operator_keeps_file(
            _policy_match_context(row),
            max_age_field=table.max_age_field,
            age_seconds=(now_ns - int(row["recorded_ns"])) / NANOSECONDS_PER_SECOND,
        )
    }


class PolicyRetentionPassMixin(RetentionWriteBatchMixin):
    async def cleanup_policy_managed_files(
        self,
        *,
        now_ns: int,
        policy: CleanupPolicy,
        dry_run: bool = False,
        progress: PolicyScanProgress | None = None,
    ) -> dict[str, int]:
        """Release expired snippets and artifacts and delete their files.

        Covers every row, or with ``progress`` the next ``rows_per_call`` of
        each kind. A dry run counts, and leaves ``progress`` where it is.
        """
        max_rows = progress.rows_per_call if progress is not None else None
        snippets, snippet_position = await self._release_expired_files(
            _SNIPPETS,
            start=progress.snippet_position if progress is not None else SCAN_START,
            max_rows=max_rows,
            now_ns=now_ns,
            policy=policy,
            dry_run=dry_run,
        )
        if progress is not None and not dry_run:
            progress.snippet_position = snippet_position
            progress.snippet_passes_completed += snippet_position == SCAN_START
        artifacts, artifact_position = await self._release_expired_files(
            _ARTIFACTS,
            start=progress.artifact_position if progress is not None else SCAN_START,
            max_rows=max_rows,
            now_ns=now_ns,
            policy=policy,
            dry_run=dry_run,
        )
        if progress is not None and not dry_run:
            progress.artifact_position = artifact_position
        return {
            # Files present on disk that this pass removes (or would, on a dry run).
            "snippet_files_deleted": snippets.files_deleted,
            "snippet_records_cleared": snippets.rows_released,
            "artifact_files_deleted": artifacts.files_deleted,
            "artifact_rows_deleted": artifacts.rows_released,
            "file_delete_errors": snippets.delete_errors + artifacts.delete_errors,
        }

    async def _release_expired_files(
        self,
        table: _ManagedFileTable,
        *,
        start: tuple[str, int],
        max_rows: int | None,
        now_ns: int,
        policy: CleanupPolicy,
        dry_run: bool,
    ) -> tuple[_ReleaseTotals, tuple[str, int]]:
        """Returns the totals and the next position (``SCAN_START`` at the end)."""
        totals = _ReleaseTotals()
        position = start
        rows_left = max_rows
        while rows_left is None or rows_left > 0:
            batch_rows = RETENTION_BATCHES.policy_rows_per_batch
            if rows_left is not None:
                batch_rows = min(batch_rows, rows_left)
            # Before the read: a file rewritten after it is newer than the
            # decision and the unlink below leaves it alone.
            decided_at_wall_clock_ns = time.time_ns()
            rows = await self.fetch_between_batches(table.page_sql(), (*position, batch_rows))
            expired = await asyncio.to_thread(_expired_rows, rows, table, policy, now_ns)
            if dry_run:
                # Rows stay, so every path is still referenced: count only.
                released_paths = [str(row["path"]) for row in expired if row["path"]]
                outcome = await asyncio.to_thread(unlink_file_paths, released_paths, dry_run=True)
                totals.rows_released += len(expired)
            else:
                rows_released, outcome = await run_to_completion(
                    self._release_rows_and_files(table, expired, decided_at_wall_clock_ns=decided_at_wall_clock_ns)
                )
                totals.rows_released += rows_released
                if rows_released:
                    await self._checkpoint_wal()
            totals.files_deleted += outcome.files_removed
            totals.delete_errors += outcome.delete_errors
            if len(rows) < batch_rows:
                return totals, SCAN_START
            position = (str(rows[-1]["scan_key_text"]), int(rows[-1]["scan_key_rowid"]))
            if rows_left is not None:
                rows_left -= len(rows)
        return totals, position

    async def _checkpoint_wal(self) -> None:
        # After the files: a shutdown may cancel this without leaving any behind.
        await asyncio.to_thread(checkpoint_wal_passively, self.db_path)

    async def _release_rows_and_files(
        self, table: _ManagedFileTable, expired: list[Any], *, decided_at_wall_clock_ns: int
    ) -> tuple[int, FileUnlinkOutcome]:
        released_rows = await self._release_rows_if_unchanged(table, expired)
        outcome = await self._unlink_released_paths(
            [str(row["path"]) for row in released_rows if row["path"]],
            decided_at_wall_clock_ns=decided_at_wall_clock_ns,
        )
        return len(released_rows), outcome

    async def _release_rows_if_unchanged(self, table: _ManagedFileTable, expired: list[Any]) -> list[Any]:
        """Apply the decision; returns only the rows it still held for."""
        if not expired:
            return []
        db = self._require_db()
        parameters = table.decided_parameters(expired)
        async with self.retention_write_batch():
            released = await db.execute_fetchall(table.release_sql(len(expired)), parameters)
            released_ids = {str(row["id"]) for row in released}
            if table is _SNIPPETS:
                # Embeddings expire with the audio they describe.
                await self._delete_detection_embeddings_in_transaction(released_ids)
        return [row for row in expired if str(row["id"]) in released_ids]
