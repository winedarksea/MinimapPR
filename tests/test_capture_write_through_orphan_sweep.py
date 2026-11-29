"""R10: raw-root orphan sweep (stale non-terminal sessions, raw stores no row owns, root ownership)."""

from __future__ import annotations

import json
import os

import pytest

from minimappr.config import Settings
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.core.raw_store_orphan_sweep import (
    ROOT_OWNER_MARKER_FILE_NAME,
    RawStoreOrphanSweepConfig,
    run_raw_store_orphan_sweep,
)
from minimappr.recording_objects_retention import run_recording_objects_retention
from minimappr.recording_store.raw_store_status import RAW_STORE_MANIFEST_KIND
from minimappr.storage.db import Storage

NANOSECONDS_PER_SECOND = 1_000_000_000
NOW_NS = 1_800_000_000 * NANOSECONDS_PER_SECOND
HOUR_NS = 3_600 * NANOSECONDS_PER_SECOND


def _make_raw_store(raw_root, session_id: str, *, age_ns: int) -> object:
    store = raw_root / session_id
    (store / "audio").mkdir(parents=True)
    (store / "audio" / "node-a.wav").write_bytes(b"RIFF")
    (store / "manifest.json").write_text(json.dumps({"kind": RAW_STORE_MANIFEST_KIND, "session_id": session_id}))
    mtime_seconds = (NOW_NS - age_ns) / NANOSECONDS_PER_SECOND
    os.utime(store, (mtime_seconds, mtime_seconds))
    return store


def _session(tmp_path, session_id: str, state: CaptureState, *, started_ns: int, raw_store_path) -> CaptureSessionRecord:
    return CaptureSessionRecord(
        session_id=session_id,
        state=state,
        stream_key="node-a",
        range_lease_id=None,
        start_time_ns=started_ns,
        end_time_ns=None if state not in {CaptureState.COMPLETED, CaptureState.FAILED} else started_ns + 1,
        first_frame_pts_ns=None,
        work_dir=tmp_path / "captures" / session_id,
        video_path=None,
        ambix_path=None,
        iamf_path=None,
        youtube_path=None,
        error=None,
        created_ns=started_ns,
        raw_store_path=raw_store_path,
    )


def _settings(raw_root) -> Settings:
    return Settings(object_recording_raw_root_dir=raw_root, object_recording_max_duration_seconds=300.0)


@pytest.fixture
async def storage(tmp_path):
    database = Storage(tmp_path / "db.sqlite")
    await database.initialize()
    yield database
    await database.close()


async def test_stale_session_failed_orphans_deleted_owned_stores_kept(tmp_path, storage):
    raw_root = tmp_path / "recordings_raw"
    config = RawStoreOrphanSweepConfig(orphan_directory_min_age_seconds=3_600.0, stale_session_grace_seconds=21_600.0)
    stuck = _make_raw_store(raw_root, "stuck", age_ns=30 * HOUR_NS)
    active = _make_raw_store(raw_root, "active", age_ns=0)
    finished = _make_raw_store(raw_root, "finished", age_ns=48 * HOUR_NS)
    old_orphan = _make_raw_store(raw_root, "old-orphan", age_ns=2 * HOUR_NS)
    young_orphan = _make_raw_store(raw_root, "young-orphan", age_ns=10 * 60 * NANOSECONDS_PER_SECOND)
    cleared_path = _make_raw_store(raw_root, "cleared-path", age_ns=48 * HOUR_NS)
    unrecognized = raw_root / "not-a-store"
    unrecognized.mkdir()
    (unrecognized / "keep.txt").write_text("x")

    await storage.upsert_capture_session(
        _session(tmp_path, "stuck", CaptureState.PROCESSING, started_ns=NOW_NS - 30 * HOUR_NS, raw_store_path=stuck)
    )
    await storage.upsert_capture_session(
        _session(tmp_path, "active", CaptureState.RECORDING, started_ns=NOW_NS - HOUR_NS, raw_store_path=active)
    )
    await storage.upsert_capture_session(
        _session(tmp_path, "finished", CaptureState.COMPLETED, started_ns=NOW_NS - 48 * HOUR_NS, raw_store_path=finished)
    )
    await storage.upsert_capture_session(
        _session(tmp_path, "cleared-path", CaptureState.FAILED, started_ns=NOW_NS - 48 * HOUR_NS, raw_store_path=None)
    )

    dry = await run_raw_store_orphan_sweep(
        settings=_settings(raw_root), storage=storage, now_ns=NOW_NS, dry_run=True, config=config
    )
    assert (dry.stale_sessions_found, dry.stale_sessions_marked_failed) == (1, 0)
    assert (dry.orphan_directories_found, dry.orphan_directories_deleted) == (2, 0)
    assert old_orphan.exists() and not (raw_root / ROOT_OWNER_MARKER_FILE_NAME).exists()

    result = await run_raw_store_orphan_sweep(
        settings=_settings(raw_root), storage=storage, now_ns=NOW_NS, dry_run=False, config=config
    )
    assert result.root_ownership == "claimed"
    assert result.store_directories_scanned == 6
    assert result.unrecognized_directories_skipped == 1
    assert result.stale_sessions_marked_failed == 1
    assert result.orphan_directories_deleted == 2
    assert not old_orphan.exists() and not cleared_path.exists()
    assert young_orphan.exists() and stuck.exists() and active.exists() and finished.exists()
    assert unrecognized.exists()

    stuck_row = await storage.get_capture_session("stuck")
    assert stuck_row["state"] == "failed"
    assert stuck_row["error"].startswith("stale")
    assert stuck_row["stop_reason"] == "stale"
    assert stuck_row["raw_store_path"] == str(stuck)
    assert (await storage.get_capture_session("active"))["state"] == "recording"

    again = await run_raw_store_orphan_sweep(
        settings=_settings(raw_root), storage=storage, now_ns=NOW_NS, dry_run=False, config=config
    )
    assert again.root_ownership == "owned"
    assert again.stale_sessions_found == 0


async def test_root_without_any_known_session_or_owned_by_another_database_is_never_swept(tmp_path, storage):
    raw_root = tmp_path / "shared_raw"
    foreign_store = _make_raw_store(raw_root, "someone-elses", age_ns=72 * HOUR_NS)

    unclaimed = await run_raw_store_orphan_sweep(
        settings=_settings(raw_root), storage=storage, now_ns=NOW_NS, dry_run=False
    )
    assert unclaimed.root_ownership == "unclaimed"
    assert unclaimed.orphan_directories_found == 1 and unclaimed.orphan_directories_deleted == 0
    assert foreign_store.exists()

    (raw_root / ROOT_OWNER_MARKER_FILE_NAME).write_text(
        json.dumps({"kind": "minimappr_raw_store_root_owner", "database_path": "/elsewhere/minimappr.db"})
    )
    mine = _make_raw_store(raw_root, "mine", age_ns=72 * HOUR_NS)
    await storage.upsert_capture_session(
        _session(tmp_path, "mine", CaptureState.COMPLETED, started_ns=NOW_NS - 72 * HOUR_NS, raw_store_path=mine)
    )
    foreign = await run_raw_store_orphan_sweep(
        settings=_settings(raw_root), storage=storage, now_ns=NOW_NS, dry_run=False
    )
    assert foreign.root_ownership == "foreign_database"
    assert foreign.orphan_directories_deleted == 0
    assert foreign_store.exists()


async def test_sweep_runs_inside_recording_retention(tmp_path, storage):
    raw_root = tmp_path / "recordings_raw"
    kept = _make_raw_store(raw_root, "kept", age_ns=HOUR_NS)
    orphan = _make_raw_store(raw_root, "orphan", age_ns=5 * HOUR_NS)
    await storage.upsert_capture_session(
        _session(tmp_path, "kept", CaptureState.COMPLETED, started_ns=NOW_NS - HOUR_NS, raw_store_path=kept)
    )
    summary = await run_recording_objects_retention(
        settings=_settings(raw_root), storage=storage, now_ns=NOW_NS, dry_run=False
    )
    sweep_summary = summary["recording_raw_store_orphan_sweep"]
    assert sweep_summary["orphan_directories_deleted"] == 1
    assert not orphan.exists() and kept.exists()


async def test_stuck_session_without_a_raw_store_is_recovered_too(tmp_path, storage):
    raw_root = tmp_path / "recordings_raw"  # never created: write-through was off
    config = RawStoreOrphanSweepConfig(stale_session_grace_seconds=21_600.0)
    await storage.upsert_capture_session(
        _session(tmp_path, "stuck-no-raw", CaptureState.PROCESSING, started_ns=NOW_NS - 30 * HOUR_NS, raw_store_path=None)
    )
    await storage.upsert_capture_session(
        _session(tmp_path, "live-no-raw", CaptureState.RECORDING, started_ns=NOW_NS - HOUR_NS, raw_store_path=None)
    )

    result = await run_raw_store_orphan_sweep(
        settings=_settings(raw_root), storage=storage, now_ns=NOW_NS, dry_run=False, config=config
    )

    assert result.stale_sessions_marked_failed == 1
    assert (await storage.get_capture_session("stuck-no-raw"))["state"] == "failed"
    assert (await storage.get_capture_session("live-no-raw"))["state"] == "recording"
