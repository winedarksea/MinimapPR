"""Recording raw/rendered retention (C1) and the configurable duration cap."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from minimappr.api.recording_routes import resolve_recording_max_duration_seconds
from minimappr.config import Settings
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.recording_objects_retention import run_recording_objects_retention
from minimappr.storage.db import Storage

NANOSECONDS_PER_DAY = 86_400 * 1_000_000_000
NOW_NS = 400 * NANOSECONDS_PER_DAY


def _record(tmp_path, session_id: str, *, ended_days_ago: float, capture_kind: str = "recording") -> CaptureSessionRecord:
    work_dir = tmp_path / "captures" / session_id
    raw_dir = tmp_path / "raw" / session_id
    work_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    (work_dir / "ambix.wav").write_bytes(b"x")
    (raw_dir / "node-a.rf64").write_bytes(b"x")
    end_ns = NOW_NS - int(ended_days_ago * NANOSECONDS_PER_DAY)
    return CaptureSessionRecord(
        session_id=session_id,
        state=CaptureState.COMPLETED,
        stream_key="node-a",
        range_lease_id=None,
        start_time_ns=end_ns - 1,
        end_time_ns=end_ns,
        first_frame_pts_ns=None,
        work_dir=work_dir,
        video_path=None,
        ambix_path=work_dir / "ambix.wav",
        iamf_path=None,
        youtube_path=None,
        error=None,
        capture_kind=capture_kind,
        raw_store_path=raw_dir,
    )


def test_raw_and_rendered_retention(tmp_path) -> None:
    settings = Settings(
        object_recording_raw_retention_days=14.0,
        object_recording_rendered_retention_days=90.0,
        object_recording_raw_root_dir=tmp_path / "raw",
    )
    fresh = _record(tmp_path, "fresh", ended_days_ago=1)
    raw_expired = _record(tmp_path, "raw-expired", ended_days_ago=30)
    fully_expired = _record(tmp_path, "fully-expired", ended_days_ago=120)
    calibration = _record(tmp_path, "calibration", ended_days_ago=120, capture_kind="calibration")

    async def _run() -> tuple[dict, dict]:
        storage = Storage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            for record in (fresh, raw_expired, fully_expired, calibration):
                await storage.upsert_capture_session(record)
            summary = await run_recording_objects_retention(
                settings=settings, storage=storage, now_ns=NOW_NS, dry_run=False
            )
            rows = {row["session_id"]: row for row in await storage.list_capture_sessions(limit=10)}
            return summary, rows
        finally:
            await storage.close()

    summary, rows = asyncio.run(_run())
    assert summary["recording_sessions_deleted"] == 1
    assert summary["recording_raw_stores_deleted"] == 1
    assert set(rows) == {"fresh", "raw-expired", "calibration"}
    assert rows["raw-expired"]["raw_store_path"] is None
    assert not raw_expired.raw_store_path.exists() and raw_expired.work_dir.exists()
    assert not fully_expired.work_dir.exists() and not fully_expired.raw_store_path.exists()
    assert fresh.raw_store_path.exists()
    assert calibration.raw_store_path.exists()
    # Fake stores carry no raw-store manifest: the orphan sweep never touches them.
    assert summary["recording_raw_store_orphan_sweep"]["orphan_directories_deleted"] == 0


def test_recording_duration_cap_from_config() -> None:
    settings = Settings(object_recording_max_duration_seconds=600.0)
    assert resolve_recording_max_duration_seconds(settings, None) == 600.0
    assert resolve_recording_max_duration_seconds(settings, 30.0) == 30.0
    assert resolve_recording_max_duration_seconds(settings, 3600.0) == 600.0
    with pytest.raises(HTTPException):
        resolve_recording_max_duration_seconds(settings, 0.0)


def test_retention_is_not_starved_by_rows_it_never_touches(tmp_path) -> None:
    """A full page of old rows retention skips (raw store already gone, calibration)
    used to fill the query LIMIT and block every newer candidate forever."""
    from minimappr.recording_objects_retention import (
        RECORDING_CAPTURE_KIND,
        _expire_capture_sessions,
        _expire_raw_recording_stores,
    )

    page_size = 3
    already_expired = [_record(tmp_path, f"raw-gone-{index}", ended_days_ago=40 + index) for index in range(page_size)]
    calibrations = [
        _record(tmp_path, f"calibration-{index}", ended_days_ago=200 + index, capture_kind="calibration")
        for index in range(page_size)
    ]
    for record in already_expired:
        record.raw_store_path = None
    raw_candidate = _record(tmp_path, "raw-candidate", ended_days_ago=15)
    rendered_candidate = _record(tmp_path, "rendered-candidate", ended_days_ago=100)

    class _SmallPageStorage(Storage):
        async def list_capture_sessions_ended_before(self, cutoff_ns, **kwargs):
            return await super().list_capture_sessions_ended_before(cutoff_ns, **{**kwargs, "limit": page_size})

    async def _run() -> tuple[int, int]:
        storage = _SmallPageStorage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            for record in (*already_expired, *calibrations, raw_candidate, rendered_candidate):
                await storage.upsert_capture_session(record)
            raw = await _expire_raw_recording_stores(storage, NOW_NS - 14 * NANOSECONDS_PER_DAY, dry_run=False)
            rendered = await _expire_capture_sessions(
                storage, NOW_NS - 90 * NANOSECONDS_PER_DAY, capture_kind=RECORDING_CAPTURE_KIND, dry_run=False
            )
            return raw.expired, rendered.expired
        finally:
            await storage.close()

    raw_deleted, rendered_deleted = asyncio.run(_run())
    assert not raw_candidate.raw_store_path.exists()
    assert not rendered_candidate.work_dir.exists()
    assert rendered_deleted == 1 and raw_deleted >= 1
    assert all(record.raw_store_path.exists() for record in calibrations)


def _run_retention(tmp_path, settings, records, *, storage_class=Storage) -> tuple[dict, dict]:
    async def _run() -> tuple[dict, dict]:
        storage = storage_class(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            for record in records:
                await storage.upsert_capture_session(record)
            summary = await run_recording_objects_retention(
                settings=settings, storage=storage, now_ns=NOW_NS, dry_run=False
            )
            rows = {row["session_id"]: row for row in await storage.list_capture_sessions(limit=50)}
            return summary, rows
        finally:
            await storage.close()

    return asyncio.run(_run())


def test_one_failing_session_does_not_stall_the_rest(tmp_path) -> None:
    settings = Settings(object_recording_raw_root_dir=tmp_path / "raw")
    stuck = _record(tmp_path, "stuck", ended_days_ago=300)
    expirable = _record(tmp_path, "expirable", ended_days_ago=200)

    class _StuckSessionStorage(Storage):
        async def delete_large_artifacts_for_session(self, session_id: str) -> None:
            if session_id == "stuck":
                raise OSError("permission denied")
            await super().delete_large_artifacts_for_session(session_id)

    summary, rows = _run_retention(tmp_path, settings, (stuck, expirable), storage_class=_StuckSessionStorage)
    assert summary["recording_sessions_deleted"] == 1
    assert summary["recording_session_delete_errors"] == 1
    assert set(rows) == {"stuck"}
    assert not expirable.work_dir.exists()


def test_calibration_bundles_are_kept_by_default_and_expire_when_configured(tmp_path) -> None:
    old_calibration = _record(tmp_path, "cal-old", ended_days_ago=120, capture_kind="calibration")
    young_calibration = _record(tmp_path, "cal-young", ended_days_ago=5, capture_kind="calibration")

    kept_summary, kept_rows = _run_retention(
        tmp_path, Settings(object_recording_raw_root_dir=tmp_path / "raw"), (old_calibration, young_calibration)
    )
    assert kept_summary["calibration_bundles_deleted"] == 0
    assert {"cal-old", "cal-young"} <= set(kept_rows)

    expiring = Settings(object_recording_raw_root_dir=tmp_path / "raw", calibration_bundle_retention_days=30.0)
    summary, rows = _run_retention(tmp_path, expiring, ())
    assert summary["calibration_bundles_deleted"] == 1
    assert summary["calibration_bundle_delete_errors"] == 0
    assert "cal-old" not in rows and "cal-young" in rows
    assert not old_calibration.work_dir.exists() and not old_calibration.raw_store_path.exists()
    assert young_calibration.work_dir.exists()


def test_negative_calibration_bundle_retention_is_rejected() -> None:
    with pytest.raises(ValueError, match="calibration_bundle_retention_days"):
        Settings(calibration_bundle_retention_days=-1.0)


def test_full_cleanup_removes_calibration_bundles(tmp_path, monkeypatch) -> None:
    from minimappr.cleanup_service import CleanupService

    # Full cleanup also removes cwd-relative runtime caches; keep it inside tmp.
    monkeypatch.chdir(tmp_path)
    artifact_dir = tmp_path / "artifacts"
    bundle_dir = artifact_dir / "cal-1_calibration"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "manifest.json").write_text("{}")
    settings = Settings(
        db_path=tmp_path / "full.db",
        snippet_dir=tmp_path / "snippets",
        large_artifact_dir=artifact_dir,
        training_dataset_dir=tmp_path / "training",
        ingest_spool_dir=tmp_path / "spool",
        object_recording_raw_root_dir=tmp_path / "raw",
        effector_snapshot_dir=tmp_path / "effector",
        speech_audio_dir=tmp_path / "speech",
        retention_policy_path=tmp_path / "missing-policy.json",
    )
    summary = asyncio.run(CleanupService(settings=settings).run_full_cleanup())
    assert summary["artifact_dir"]["removed"] is True
    assert not bundle_dir.exists()


def test_unremovable_session_files_are_counted_and_the_row_kept(tmp_path, monkeypatch) -> None:
    from minimappr.core import capture_session_rows

    settings = Settings(object_recording_raw_root_dir=tmp_path / "raw", calibration_bundle_retention_days=30.0)
    rendered_stuck = _record(tmp_path, "rendered-stuck", ended_days_ago=200)
    raw_stuck = _record(tmp_path, "raw-stuck", ended_days_ago=30)
    calibration_stuck = _record(tmp_path, "cal-stuck", ended_days_ago=200, capture_kind="calibration")
    stuck_paths = {rendered_stuck.work_dir, raw_stuck.raw_store_path, calibration_stuck.raw_store_path}
    real_remove_tree = capture_session_rows._remove_tree

    def remove_tree_failing_on_stuck(path):
        if path in stuck_paths:
            raise PermissionError(f"cannot remove {path}")
        real_remove_tree(path)

    monkeypatch.setattr(capture_session_rows, "_remove_tree", remove_tree_failing_on_stuck)
    summary, rows = _run_retention(tmp_path, settings, (rendered_stuck, raw_stuck, calibration_stuck))
    assert summary["recording_session_delete_errors"] == 1
    assert summary["recording_raw_store_delete_errors"] == 1
    assert summary["calibration_bundle_delete_errors"] == 1
    # Rows (and raw-store paths) survive so a later pass can retry.
    assert {"rendered-stuck", "raw-stuck", "cal-stuck"} <= set(rows)
    assert rows["raw-stuck"]["raw_store_path"] is not None
