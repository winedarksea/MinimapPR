"""Housekeeping for evidence clips (called from ``CleanupService``).

Every cycle: clips past their category's age limit go, and clips with speech in them also
once speech audio may not be kept (any more), as utterance audio does. The operator's
retention policy is asked again for the next ``rows_per_cycle`` clips, as for detection
audio; clips it now excludes go. On the slower
orphan-sweep interval: clips whose alert is gone, and files no row references.

A detection's own retention does not touch evidence: the clip belongs to the alert.
Rows go first, in small batches; their files are deleted off the event loop after the
write guard is released.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from minimappr.core.evidence_clip_config import (
    ALERT_EVIDENCE_CATEGORY,
    NANOSECONDS_PER_SECOND,
    EvidenceClipConfig,
)
from minimappr.core.evidence_clip_policy import EvidenceRetentionPolicy
from minimappr.core.evidence_clip_store import (
    EVIDENCE_CLIP_ID_PREFIX,
    EVIDENCE_CLIP_SUFFIX,
    PARTIAL_FILE_SUFFIX,
    remove_evidence_clips,
)
from minimappr.core.snippet_orphan_sweep import SnippetOrphanSweepConfig, sweep_unreferenced_files
from minimappr.storage.detection_owned_files import unlink_file_paths
from minimappr.storage.evidence_clip_queries import NOT_SAVED_BY_RETENTION
from minimappr.storage.retention_batching import RETENTION_BATCHES
from minimappr.storage.retention_write_batch import run_to_completion

EVIDENCE_ORPHAN_SWEEP_CONFIG = SnippetOrphanSweepConfig(
    snippet_file_name_prefixes=(EVIDENCE_CLIP_ID_PREFIX,),
    snippet_file_suffixes=(EVIDENCE_CLIP_SUFFIX, PARTIAL_FILE_SUFFIX),
)


@dataclass(slots=True)
class EvidencePolicyScan:
    """Where the policy pass goes on next time. In memory only: a restart starts over."""

    rows_per_cycle: int
    last_clip_id: str = ""


def _expiry_conditions(settings, config: EvidenceClipConfig, now_ns: int) -> list[tuple[str, tuple[Any, ...]]]:
    def cutoff_ns(max_age_seconds: float) -> int:
        # Clamped: a huge limit must not leave SQLite's integer range.
        return max(0, now_ns - int(max_age_seconds * NANOSECONDS_PER_SECOND))

    conditions: list[tuple[str, tuple[Any, ...]]] = [
        ("category = ? AND created_ns <= ?", (policy.category, cutoff_ns(policy.max_age_seconds)))
        for policy in config.categories.values()
    ]
    # Rows of a category this revision does not know (after a rollback) must still age out.
    marks = ",".join("?" * len(config.categories))
    default_cutoff_ns = cutoff_ns(config.policy_for(ALERT_EVIDENCE_CATEGORY).max_age_seconds)
    conditions.append((f"category NOT IN ({marks}) AND created_ns <= ?", (*config.categories, default_cutoff_ns)))
    speech = settings.speech_config()
    speech_may_be_kept = speech.enabled and speech.audio_retention_enabled
    speech_cutoff_ns = cutoff_ns(speech.audio_retention_seconds) if speech_may_be_kept else now_ns
    conditions.append(("contains_speech = 1 AND created_ns <= ?", (speech_cutoff_ns,)))
    return conditions


async def _delete_batch_and_files(
    storage, config: EvidenceClipConfig, where_sql: str, params: Sequence[Any]
) -> tuple[int, int]:
    file_names = await storage.delete_evidence_clip_batch(where_sql, params)
    if not file_names:
        return 0, 0
    # Clip ids are random and never reused, so no later write can own one of these files.
    outcome = await asyncio.to_thread(unlink_file_paths, [str(config.clip_dir / name) for name in file_names])
    return len(file_names), outcome.delete_errors


async def _apply_retention_policy(
    *, settings, storage, config: EvidenceClipConfig, now_ns: int, dry_run: bool, scan: EvidencePolicyScan | None
) -> tuple[int, int]:
    """Judged off the event loop and without the write guard, one page at a time."""
    policy = await asyncio.to_thread(EvidenceRetentionPolicy.load, settings)
    clips_deleted = delete_errors = 0
    last_clip_id = scan.last_clip_id if scan is not None else ""
    rows_left = scan.rows_per_cycle if scan is not None else None
    while rows_left is None or rows_left > 0:
        page_rows = RETENTION_BATCHES.policy_rows_per_batch
        if rows_left is not None:
            page_rows = min(page_rows, rows_left)
        rows = await storage.evidence_policy_page(after_id=last_clip_id, max_rows=page_rows)
        expired_ids = await asyncio.to_thread(policy.expired_clip_ids, rows, now_ns)
        if dry_run:
            clips_deleted += len(expired_ids)
        else:
            deleted, errors = await remove_evidence_clips(
                storage, config, expired_ids, alert_status=NOT_SAVED_BY_RETENTION
            )
            clips_deleted += deleted
            delete_errors += errors
        last_clip_id = str(rows[-1]["id"]) if len(rows) == page_rows else ""
        if not last_clip_id:
            break
        if rows_left is not None:
            rows_left -= len(rows)
    if scan is not None:
        scan.last_clip_id = last_clip_id
    return clips_deleted, delete_errors


async def run_evidence_clip_retention(
    *, settings, storage, now_ns: int, dry_run: bool, policy_scan: EvidencePolicyScan | None = None
) -> dict[str, int]:
    """Without ``policy_scan`` the policy is asked for every clip."""
    config = settings.evidence_clip_config()
    clips_deleted = delete_errors = 0
    for where_sql, params in _expiry_conditions(settings, config, now_ns):
        if dry_run:
            clips_deleted += await storage.count_evidence_clips(where_sql, params)
            continue
        while True:
            deleted, errors = await run_to_completion(_delete_batch_and_files(storage, config, where_sql, params))
            clips_deleted += deleted
            delete_errors += errors
            if not deleted:
                break
    policy_deleted, policy_errors = await _apply_retention_policy(
        settings=settings, storage=storage, config=config, now_ns=now_ns, dry_run=dry_run, scan=policy_scan
    )
    clips_deleted += policy_deleted
    delete_errors += policy_errors
    return {"clips_deleted": clips_deleted, "file_delete_errors": delete_errors}


async def run_evidence_orphan_sweep(*, settings, storage, now_ns: int, dry_run: bool) -> dict[str, Any]:
    """Clips without an alert, then files without a row; ``dry_run`` only counts."""
    config = settings.evidence_clip_config()
    clips_without_alert = 0
    for policy in config.categories.values():
        if not policy.owned_by_alerts:
            continue
        # No grace needed: a clip's row and its link from the alert are one transaction.
        clip_ids = await storage.evidence_clip_ids_without_alert(policy.category)
        clips_without_alert += len(clip_ids)
        batch_rows = RETENTION_BATCHES.file_owning_rows_per_delete_batch
        for start in range(0, 0 if dry_run else len(clip_ids), batch_rows):
            batch = clip_ids[start : start + batch_rows]
            await run_to_completion(
                _delete_batch_and_files(storage, config, f"id IN ({','.join('?' * len(batch))})", batch)
            )

    async def paths_still_referenced(paths: list[str]) -> set[str]:
        referenced = await storage.evidence_file_names_referenced([os.path.basename(path) for path in paths])
        return {path for path in paths if os.path.basename(path) in referenced}

    files = await sweep_unreferenced_files(
        directory=config.clip_dir,
        reference_pages=storage.iter_evidence_clip_file_name_pages(),
        paths_still_referenced=paths_still_referenced,
        now_ns=now_ns,
        dry_run=dry_run,
        config=EVIDENCE_ORPHAN_SWEEP_CONFIG,
    )
    return {"clips_without_alert": clips_without_alert, **files.as_summary()}
