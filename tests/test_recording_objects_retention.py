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
        _expire_raw_recording_stores,
        _expire_rendered_recording_sessions,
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
            raw_deleted = await _expire_raw_recording_stores(storage, NOW_NS - 14 * NANOSECONDS_PER_DAY, dry_run=False)
            rendered_deleted = await _expire_rendered_recording_sessions(
                storage, NOW_NS - 90 * NANOSECONDS_PER_DAY, dry_run=False
            )
            return raw_deleted, rendered_deleted
        finally:
            await storage.close()

    raw_deleted, rendered_deleted = asyncio.run(_run())
    assert not raw_candidate.raw_store_path.exists()
    assert not rendered_candidate.work_dir.exists()
    assert rendered_deleted == 1 and raw_deleted >= 1
    assert all(record.raw_store_path.exists() for record in calibrations)
