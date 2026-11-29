"""Housekeeping for recording-objects data (called from ``CleanupService``).

Recording sessions (C1): a finished ``recording`` session older than
``object_recording_rendered_retention_days`` loses its row, work dir, artifacts
and raw store; a younger one older than ``object_recording_raw_retention_days``
loses only its raw write-through store. Calibration captures are training data
with their own lifecycle and are left alone.

Source trajectories (C2): points and activity intervals older than
``trajectory_retention_seconds`` are deleted.
"""

from __future__ import annotations

import asyncio
from typing import Any

from minimappr.core.capture_session_rows import (
    delete_capture_session_raw_store,
    delete_capture_session_rendered_files,
)

NANOSECONDS_PER_SECOND = 1_000_000_000
RECORDING_CAPTURE_KIND = "recording"


def _is_recording_session(row: dict) -> bool:
    return (row.get("capture_kind") or RECORDING_CAPTURE_KIND) == RECORDING_CAPTURE_KIND


async def _expire_rendered_recording_sessions(storage, cutoff_ns: int, *, dry_run: bool) -> int:
    expired = [row for row in await storage.list_capture_sessions_ended_before(cutoff_ns) if _is_recording_session(row)]
    if dry_run:
        return len(expired)
    for row in expired:
        await asyncio.to_thread(delete_capture_session_rendered_files, row)
        await asyncio.to_thread(delete_capture_session_raw_store, row)
        await storage.delete_large_artifacts_for_session(row["session_id"])
        await storage.delete_capture_session(row["session_id"])
    return len(expired)


async def _expire_raw_recording_stores(storage, cutoff_ns: int, *, dry_run: bool) -> int:
    candidates = [
        row
        for row in await storage.list_capture_sessions_ended_before(cutoff_ns)
        if _is_recording_session(row) and row.get("raw_store_path")
    ]
    if dry_run:
        return len(candidates)
    for row in candidates:
        await asyncio.to_thread(delete_capture_session_raw_store, row)
        await storage.clear_capture_session_raw_store_path(row["session_id"])
    return len(candidates)


async def run_recording_objects_retention(*, settings, storage, now_ns: int, dry_run: bool) -> dict[str, Any]:
    recording_config = settings.object_recording_config()
    rendered_cutoff_ns = now_ns - int(recording_config.rendered_retention_seconds * NANOSECONDS_PER_SECOND)
    raw_cutoff_ns = now_ns - int(recording_config.raw_retention_seconds * NANOSECONDS_PER_SECOND)
    sessions_deleted = await _expire_rendered_recording_sessions(storage, rendered_cutoff_ns, dry_run=dry_run)
    raw_stores_deleted = await _expire_raw_recording_stores(storage, raw_cutoff_ns, dry_run=dry_run)
    trajectory_cutoff_ns = now_ns - int(settings.source_trajectory_config().retention_seconds * NANOSECONDS_PER_SECOND)
    trajectory_summary = (
        {"source_trajectory_points_deleted": 0, "track_activity_intervals_deleted": 0}
        if dry_run
        else await storage.delete_source_trajectories_older_than(trajectory_cutoff_ns)
    )
    return {
        "recording_sessions_deleted": sessions_deleted,
        "recording_raw_stores_deleted": raw_stores_deleted,
        **trajectory_summary,
    }
