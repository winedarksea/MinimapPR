"""Housekeeping for recording-objects data (called from ``CleanupService``).

Recording sessions (C1): a finished ``recording`` session older than
``object_recording_rendered_retention_days`` loses its row, work dir, artifacts
and raw store; a younger one older than ``object_recording_raw_retention_days``
loses only its raw write-through store. Calibration captures are training data:
kept forever by default, or expired whole (bundle dir, raw store, artifact row,
session row and its ground truth) once older than
``calibration_bundle_retention_days`` when that is > 0. After that pass, the raw-root
orphan sweep (``core/raw_store_orphan_sweep``) fails sessions stuck
non-terminal and deletes raw stores no row owns.

Source trajectories (C2): points and activity intervals older than
``trajectory_retention_seconds`` are deleted.

Speech audio (C3): with ``speech_audio_retention_enabled`` off (text only) any
stored utterance audio is deleted on the next cycle; with it on, audio older
than ``speech_audio_retention_seconds`` is. The transcript text stays (its own
``transcript_retention_seconds`` pass lives in ``CleanupService``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from minimappr.core.capture_session_rows import (
    delete_capture_session_raw_store,
    delete_capture_session_rendered_files,
)
from minimappr.core.raw_store_orphan_sweep import run_raw_store_orphan_sweep
from minimappr.core.speech_audio_orphan_sweep import run_speech_audio_orphan_sweep

logger = logging.getLogger(__name__)

NANOSECONDS_PER_SECOND = 1_000_000_000
RECORDING_CAPTURE_KIND = "recording"
CALIBRATION_CAPTURE_KIND = "calibration"


@dataclass(slots=True)
class _SessionExpiryOutcome:
    expired: int = 0
    errors: int = 0


async def _delete_capture_session_and_files(storage, row: dict) -> None:
    await asyncio.to_thread(delete_capture_session_rendered_files, row)
    await asyncio.to_thread(delete_capture_session_raw_store, row)
    await storage.delete_large_artifacts_for_session(row["session_id"])
    await storage.delete_capture_session(row["session_id"])


async def _expire_capture_sessions(storage, cutoff_ns: int, *, capture_kind: str, dry_run: bool) -> _SessionExpiryOutcome:
    expired = await storage.list_capture_sessions_ended_before(cutoff_ns, capture_kind=capture_kind)
    if dry_run:
        return _SessionExpiryOutcome(expired=len(expired))
    outcome = _SessionExpiryOutcome()
    for row in expired:
        # Per row: one unremovable file used to abort the whole pass, leaving
        # every later session in the page (and SQLite maintenance) undone.
        try:
            await _delete_capture_session_and_files(storage, row)
        except Exception:  # noqa: BLE001 - counted and reported in the summary
            outcome.errors += 1
            logger.exception("%s retention: cannot expire session %s", capture_kind, row["session_id"])
            continue
        outcome.expired += 1
    return outcome


async def _expire_raw_recording_stores(storage, cutoff_ns: int, *, dry_run: bool) -> _SessionExpiryOutcome:
    candidates = await storage.list_capture_sessions_ended_before(
        cutoff_ns, capture_kind=RECORDING_CAPTURE_KIND, with_raw_store_only=True
    )
    if dry_run:
        return _SessionExpiryOutcome(expired=len(candidates))
    outcome = _SessionExpiryOutcome()
    for row in candidates:
        try:
            deleted = await asyncio.to_thread(delete_capture_session_raw_store, row)
            raw_store_path = Path(row["raw_store_path"])
            # A relative path (pre-absolute rows) that does not resolve from this cwd may still
            # exist elsewhere: keep the column so the orphan sweep / a later run can find it.
            if deleted or (raw_store_path.is_absolute() and not raw_store_path.exists()):
                await storage.clear_capture_session_raw_store_path(row["session_id"])
                outcome.expired += int(deleted)
            else:
                logger.warning("raw store retention: %s not found from %s; path kept", raw_store_path, Path.cwd())
        except Exception:  # noqa: BLE001 - counted and reported in the summary
            outcome.errors += 1
            logger.exception("raw store retention: cannot expire session %s", row["session_id"])
    return outcome


async def _expire_calibration_bundles(settings, storage, now_ns: int, *, dry_run: bool) -> _SessionExpiryOutcome:
    """Calibration bundles are training data: kept forever unless a TTL is set."""
    retention_seconds = settings.object_recording_config().calibration_bundle_retention_seconds
    if retention_seconds <= 0:
        return _SessionExpiryOutcome()
    cutoff_ns = now_ns - int(retention_seconds * NANOSECONDS_PER_SECOND)
    return await _expire_capture_sessions(storage, cutoff_ns, capture_kind=CALIBRATION_CAPTURE_KIND, dry_run=dry_run)


def _unlink_files(paths: list[str]) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            Path(path).unlink(missing_ok=True)


async def _expire_speech_audio(settings, storage, now_ns: int, *, dry_run: bool) -> int:
    speech_config = settings.speech_config()
    retention_ns = int(speech_config.audio_retention_seconds * NANOSECONDS_PER_SECOND)
    cutoff_ns = now_ns - retention_ns if speech_config.audio_retention_enabled else now_ns + 1
    expired = await storage.count_transcript_audio_older_than(cutoff_ns)
    if dry_run or not expired:
        # Nothing to clear is the usual case; do not take the write lock for it.
        return expired
    audio_paths = await storage.clear_transcript_audio_older_than(cutoff_ns)
    await asyncio.to_thread(_unlink_files, audio_paths)
    return len(audio_paths)


async def run_recording_objects_retention(*, settings, storage, now_ns: int, dry_run: bool) -> dict[str, Any]:
    recording_config = settings.object_recording_config()
    rendered_cutoff_ns = now_ns - int(recording_config.rendered_retention_seconds * NANOSECONDS_PER_SECOND)
    raw_cutoff_ns = now_ns - int(recording_config.raw_retention_seconds * NANOSECONDS_PER_SECOND)
    sessions = await _expire_capture_sessions(
        storage, rendered_cutoff_ns, capture_kind=RECORDING_CAPTURE_KIND, dry_run=dry_run
    )
    raw_stores = await _expire_raw_recording_stores(storage, raw_cutoff_ns, dry_run=dry_run)
    calibration_bundles = await _expire_calibration_bundles(settings, storage, now_ns, dry_run=dry_run)
    # After retention, so a store it just expired is not double-counted as orphaned.
    raw_store_orphans = await run_raw_store_orphan_sweep(
        settings=settings, storage=storage, now_ns=now_ns, dry_run=dry_run
    )
    trajectory_cutoff_ns = now_ns - int(settings.source_trajectory_config().retention_seconds * NANOSECONDS_PER_SECOND)
    trajectory_summary = (
        {"source_trajectory_points_deleted": 0, "track_activity_intervals_deleted": 0}
        if dry_run
        else await storage.delete_source_trajectories_older_than(trajectory_cutoff_ns)
    )
    speech_audio_files_deleted = await _expire_speech_audio(settings, storage, now_ns, dry_run=dry_run)
    # After the retention pass, so audio it just expired is not double-counted as orphaned.
    speech_audio_orphans = await run_speech_audio_orphan_sweep(
        settings=settings, storage=storage, now_ns=now_ns, dry_run=dry_run
    )
    return {
        "recording_sessions_deleted": sessions.expired,
        "recording_session_delete_errors": sessions.errors,
        "recording_raw_stores_deleted": raw_stores.expired,
        "recording_raw_store_delete_errors": raw_stores.errors,
        "calibration_bundles_deleted": calibration_bundles.expired,
        "calibration_bundle_delete_errors": calibration_bundles.errors,
        "recording_raw_store_orphan_sweep": raw_store_orphans.as_summary(),
        **trajectory_summary,
        "speech_audio_files_deleted": speech_audio_files_deleted,
        "speech_audio_orphan_sweep": speech_audio_orphans.as_summary(),
    }
