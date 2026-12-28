"""Finds rows past their own age limit that no rule of the operator's policy file keeps.

Kept rows stay expired for good, so judging all of them in every cycle would grow with the
archive. Each age scan therefore has two parts. Rows that expired since the last cycle are
judged at once: an ordinary one must not wait behind kept ones. All older ones are judged
again bit by bit, newest first, because a rule or a review can change. Rows to delete cost
no budget, each is paid for once; only kept rows do.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from minimappr.cleanup_policy import CleanupPolicy
from minimappr.storage.policy_retention_pass import (
    MANAGED_FILE_TABLES,
    PolicyRetentionPassMixin,
    ids_kept_by_operator,
)
from minimappr.storage.retention_batching import RETENTION_BATCHES

_AFTER_EVERY_ROWID = 2**63 - 1


@dataclass(frozen=True, slots=True)
class RowAgeLimit:
    """Rows of ``tier`` in ``table`` expire once ``time_column`` is at or before ``cutoff_ns``."""

    table: str
    time_column: str
    tier: str
    cutoff_ns: int
    # For a second limit on the same rows: leave out those that the first one covers.
    created_after_ns: int | None = None

    @property
    def scan_key(self) -> tuple[str, str, str]:
        return self.table, self.time_column, self.tier

    @property
    def where_sql(self) -> str:
        first_limit_sql = "" if self.created_after_ns is None else " AND created_ns > ?"
        return f"retention_tier = ? AND {self.time_column} <= ?{first_limit_sql}"

    @property
    def params(self) -> tuple[Any, ...]:
        first_limit = () if self.created_after_ns is None else (self.created_after_ns,)
        return (self.tier, self.cutoff_ns, *first_limit)


@dataclass(slots=True)
class _ScanPosition:
    # Both are (time, rowid). Rows after this one are new.
    judged_up_to: tuple[int, int]
    # Where the round over the older rows goes on, downwards.
    round_position: tuple[int, int] | None = None


@dataclass(slots=True)
class KeptRowScanProgress:
    """Owned by the periodic caller. In memory only: a restart begins a round with the newest rows."""

    positions: dict[tuple[str, str, str], _ScanPosition] = field(default_factory=dict)


class ExpiredRowScanMixin(PolicyRetentionPassMixin):
    async def expired_rows_not_kept(
        self, limit: RowAgeLimit, policy: CleanupPolicy, now_ns: int, progress: KeptRowScanProgress | None
    ) -> AsyncIterator[list[Any]]:
        """Pages of rows (their decision inputs) to delete. Without ``progress`` every expired row is judged."""
        if progress is None:
            async for rows, _, _ in self._judged_pages(limit, policy, now_ns, start=None, newest_first=True):
                yield rows
            return
        newest = (limit.cutoff_ns, _AFTER_EVERY_ROWID)
        position = progress.positions.setdefault(limit.scan_key, _ScanPosition(newest))
        # A longer age limit moves the cutoff back; the rows it passes again must count as new.
        position.judged_up_to = min(position.judged_up_to, newest)

        budget = RETENTION_BATCHES.kept_rows_judged_per_cycle
        new_pages = self._judged_pages(limit, policy, now_ns, start=position.judged_up_to, newest_first=False)
        async with contextlib.aclosing(new_pages):
            async for rows, kept_count, last_row in new_pages:
                yield rows
                position.judged_up_to = last_row
                budget -= kept_count
                if budget <= 0:
                    break
            else:
                position.judged_up_to = newest

        budget = RETENTION_BATCHES.kept_rows_judged_per_cycle
        older_pages = self._judged_pages(limit, policy, now_ns, start=position.round_position, newest_first=True)
        async with contextlib.aclosing(older_pages):
            async for rows, kept_count, last_row in older_pages:
                yield rows
                position.round_position = last_row
                budget -= kept_count
                if budget <= 0:
                    return
        position.round_position = None

    async def _judged_pages(
        self,
        limit: RowAgeLimit,
        policy: CleanupPolicy,
        now_ns: int,
        *,
        start: tuple[int, int] | None,
        newest_first: bool,
    ) -> AsyncIterator[tuple[list[Any], int, tuple[int, int]]]:
        """(rows to delete, number of kept rows, (time, rowid) of the last row) per page."""
        comparison, direction = ("<", "DESC") if newest_first else (">", "ASC")
        page_rows = RETENTION_BATCHES.policy_rows_per_batch
        position = start
        while True:
            after_position = "" if position is None else f" AND ({limit.time_column}, rowid) {comparison} (?, ?)"
            page = await self.fetch_between_batches(
                f"SELECT id, {limit.time_column} AS row_time_ns, rowid AS row_number FROM {limit.table} "
                f"WHERE {limit.where_sql}{after_position} "
                f"ORDER BY {limit.time_column} {direction}, rowid {direction} LIMIT ?",
                (*limit.params, *(position or ()), page_rows),
            )
            if not page:
                return
            position = (int(page[-1]["row_time_ns"]), int(page[-1]["row_number"]))
            ids = tuple(str(row["id"]) for row in page)
            rows, kept_ids = await self._judge(limit.table, ids, policy, now_ns)
            yield [row for row in rows if str(row["id"]) not in kept_ids], len(kept_ids), position
            if len(page) < page_rows:
                return

    async def _judge(
        self, table: str, ids: tuple[str, ...], policy: CleanupPolicy, now_ns: int
    ) -> tuple[list[Any], set[str]]:
        managed = MANAGED_FILE_TABLES[table]
        rows = await self.fetch_between_batches(managed.inputs_of_rows_sql(len(ids)), ids)
        kept_ids = await asyncio.to_thread(ids_kept_by_operator, rows, managed, policy, now_ns)
        if table == "detections":
            # A kept artifact takes its label from its detection; without it no rule would match any more.
            artifacts = MANAGED_FILE_TABLES["large_artifacts"]
            artifact_rows = await self.fetch_between_batches(
                artifacts.inputs_of_rows_sql(len(ids), id_column="la.source_detection_id"), ids
            )
            kept_ids |= await asyncio.to_thread(
                ids_kept_by_operator, artifact_rows, artifacts, policy, now_ns, id_name="source_detection_id"
            )
        return rows, kept_ids
