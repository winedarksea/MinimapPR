"""Raw-root orphan sweep: keep ``object_recording_raw_root_dir`` consistent with ``capture_sessions``.

Recording retention only reaches raw stores a finished session row points at.
Two leaks remain, both handled here every housekeeping cycle:

1. Stale sessions: a row stuck in a non-terminal state (process crashed or was
   restarted mid-recording/render) never becomes eligible for retention. Once
   older than its cap plus ``stale_session_grace_seconds`` it is marked FAILED
   (``stop_reason=error`` with a ``stale`` error) and keeps its raw store, so
   it can be re-rendered and is then expired by normal raw retention.
2. Orphan directories: a raw store no row owns (start failed before the row
   was written, row deleted without its store, a finished row whose
   ``raw_store_path`` was cleared or points elsewhere). Deleted once older
   than ``orphan_directory_min_age_seconds``.

Deletion safety: only directories whose ``manifest.json`` declares the raw
store kind are ever removed, and only under a root this database owns. The
root records its owning database in ``ROOT_OWNER_MARKER_FILE_NAME``; an
unmarked root is claimed only once some raw store in it has a row in this
database. A relative default root shared with another database (a test run
from the repo root, a second instance) is therefore never swept.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from minimappr.core.capture_session import TERMINAL_CAPTURE_STATES, CaptureState
from minimappr.core.capture_session_rows import capture_session_record_from_row
from minimappr.object_render.types import CaptureStopReason
from minimappr.recording_store.raw_store_layout import SESSION_MANIFEST_FILE_NAME
from minimappr.recording_store.raw_store_status import RAW_STORE_MANIFEST_KIND

logger = logging.getLogger(__name__)

NANOSECONDS_PER_SECOND = 1_000_000_000
ROOT_OWNER_MARKER_FILE_NAME = ".raw_store_root_owner.json"
ROOT_OWNER_MARKER_KIND = "minimappr_raw_store_root_owner"
STALE_SESSION_ERROR_PREFIX = "stale"


@dataclass(frozen=True, slots=True)
class RawStoreOrphanSweepConfig:
    # A store dir with no row is left alone this long: the start route writes
    # the row right after the writer creates the dir, so an hour is generous.
    orphan_directory_min_age_seconds: float = 3_600.0
    # Past its cap, a session may still legitimately be settling final tracks
    # and rendering (minutes for a long session); 6 h means it is wedged.
    stale_session_grace_seconds: float = 21_600.0


@dataclass(frozen=True, slots=True)
class RawStoreOrphanSweepResult:
    raw_root_present: bool
    # owned | claimed | unclaimed | foreign_database
    root_ownership: str
    store_directories_scanned: int
    unrecognized_directories_skipped: int
    stale_sessions_found: int
    stale_sessions_marked_failed: int
    orphan_directories_found: int
    orphan_directories_deleted: int

    def as_summary(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _RootScan:
    present: bool
    marker_database_path: str | None
    # dir name -> mtime ns, raw store manifests only
    store_directories_mtime_ns: dict[str, int]
    unrecognized_directories: int


def _is_raw_store_directory(directory: Path) -> bool:
    try:
        manifest = json.loads((directory / SESSION_MANIFEST_FILE_NAME).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(manifest, dict) and manifest.get("kind") == RAW_STORE_MANIFEST_KIND


def _read_marker_database_path(raw_root: Path) -> str | None:
    try:
        marker = json.loads((raw_root / ROOT_OWNER_MARKER_FILE_NAME).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict) or marker.get("kind") != ROOT_OWNER_MARKER_KIND:
        return None
    return marker.get("database_path")


def _scan_raw_root(raw_root: Path) -> _RootScan:
    if not raw_root.is_dir():
        return _RootScan(False, None, {}, 0)
    store_directories: dict[str, int] = {}
    unrecognized = 0
    for entry in raw_root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        if _is_raw_store_directory(entry):
            store_directories[entry.name] = entry.stat().st_mtime_ns
        else:
            unrecognized += 1
    return _RootScan(True, _read_marker_database_path(raw_root), store_directories, unrecognized)


def _write_marker(raw_root: Path, database_path: str) -> None:
    marker_path = raw_root / ROOT_OWNER_MARKER_FILE_NAME
    marker_path.write_text(json.dumps({"kind": ROOT_OWNER_MARKER_KIND, "database_path": database_path}))


def _database_identity(storage) -> str:
    return str(Path(storage.db_path).expanduser().resolve())


def _session_is_stale(row: dict, *, now_ns: int, max_duration_seconds: float, grace_seconds: float) -> bool:
    started_ns = row.get("start_time_ns") or row.get("created_ns") or 0
    allowed_ns = int((max_duration_seconds + grace_seconds) * NANOSECONDS_PER_SECOND)
    return started_ns + allowed_ns < now_ns


def _row_owns_directory(row: dict | None, directory: Path) -> bool:
    if row is None:
        return False
    if CaptureState(row["state"]) not in TERMINAL_CAPTURE_STATES:
        return True
    raw_store_path = row.get("raw_store_path")
    return bool(raw_store_path) and Path(raw_store_path).resolve() == directory.resolve()


async def _mark_session_stale(storage, row: dict, *, now_ns: int) -> None:
    record = capture_session_record_from_row(row)
    stale_error = (
        f"{STALE_SESSION_ERROR_PREFIX}: session stuck in '{record.state.value}' with no live capture manager; "
        "raw store kept for re-render"
    )
    record.error = stale_error
    record.render_errors["pipeline"] = stale_error
    record.state = CaptureState.FAILED
    # A session stopped before it got stuck (e.g. operator, then a dead render) keeps its real reason.
    record.stop_reason = record.stop_reason or CaptureStopReason.STALE.value
    record.end_time_ns = record.end_time_ns or now_ns
    await storage.upsert_capture_session(record)


async def run_raw_store_orphan_sweep(
    *,
    settings,
    storage,
    now_ns: int,
    dry_run: bool,
    config: RawStoreOrphanSweepConfig | None = None,
) -> RawStoreOrphanSweepResult:
    sweep_config = config or RawStoreOrphanSweepConfig()
    recording_config = settings.object_recording_config()
    raw_root = Path(recording_config.raw_root_dir)
    scan = await asyncio.to_thread(_scan_raw_root, raw_root)

    rows_by_directory: dict[str, dict | None] = {
        name: await storage.get_capture_session(name) for name in scan.store_directories_mtime_ns
    }
    # Every non-terminal row, not only raw-store owners: a session whose raw store never
    # started (write-through off, or start failed) can crash mid-flight too, and is
    # never retained (nor its work dir freed) until it is terminal.
    candidate_rows = {row["session_id"]: row for row in await storage.list_nonterminal_capture_sessions()}
    candidate_rows.update({row["session_id"]: row for row in rows_by_directory.values() if row is not None})
    stale_rows = [
        row
        for row in candidate_rows.values()
        if CaptureState(row["state"]) not in TERMINAL_CAPTURE_STATES
        and _session_is_stale(
            row,
            now_ns=now_ns,
            max_duration_seconds=recording_config.max_duration_seconds,
            grace_seconds=sweep_config.stale_session_grace_seconds,
        )
    ]
    if not dry_run:
        for row in stale_rows:
            await _mark_session_stale(storage, row, now_ns=now_ns)
            logger.warning("raw store sweep: marked stale session %s failed", row["session_id"])

    database_identity = _database_identity(storage)
    if scan.marker_database_path is not None:
        root_ownership = "owned" if scan.marker_database_path == database_identity else "foreign_database"
    elif any(row is not None for row in rows_by_directory.values()):
        root_ownership = "claimed"
        if not dry_run:
            await asyncio.to_thread(_write_marker, raw_root, database_identity)
    else:
        root_ownership = "unclaimed"

    orphan_min_age_ns = int(sweep_config.orphan_directory_min_age_seconds * NANOSECONDS_PER_SECOND)
    orphan_directories = [
        name
        for name, mtime_ns in scan.store_directories_mtime_ns.items()
        if not _row_owns_directory(rows_by_directory[name], raw_root / name) and mtime_ns + orphan_min_age_ns < now_ns
    ]
    orphans_deleted = 0
    if root_ownership in {"owned", "claimed"} and not dry_run:
        for name in orphan_directories:
            await asyncio.to_thread(shutil.rmtree, raw_root / name, True)
            orphans_deleted += 1
            logger.info("raw store sweep: deleted orphan raw store %s", raw_root / name)

    return RawStoreOrphanSweepResult(
        raw_root_present=scan.present,
        root_ownership=root_ownership,
        store_directories_scanned=len(scan.store_directories_mtime_ns),
        unrecognized_directories_skipped=scan.unrecognized_directories,
        stale_sessions_found=len(stale_rows),
        stale_sessions_marked_failed=0 if dry_run else len(stale_rows),
        orphan_directories_found=len(orphan_directories),
        orphan_directories_deleted=orphans_deleted,
    )
