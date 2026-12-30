"""Effector snapshot (``node_artifacts``) retention, node-delete file cleanup,
full-cleanup coverage and the legacy backup-table drop."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.effector_snapshot_retention import delete_node_with_snapshot_files
from minimappr.models import NodeSpec, NodeType
from minimappr.storage.db import Storage

NANOSECONDS_PER_SECOND = 1_000_000_000
SNAPSHOT_RETENTION_SECONDS = 3_600


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "snap.db",
        snippet_dir=tmp_path / "snippets",
        large_artifact_dir=tmp_path / "artifacts",
        retention_policy_path=tmp_path / "cleanup-policy.json",
        effector_snapshot_dir=tmp_path / "effector_snapshots",
        retention_effector_snapshot_seconds=SNAPSHOT_RETENTION_SECONDS,
    )


async def _storage_with_camera(settings: Settings, node_id: str = "cam-1") -> Storage:
    storage = Storage(settings.db_path)
    await storage.initialize()
    await storage.upsert_node(
        NodeSpec(id=node_id, node_type=NodeType.POINT, position_m=(0.0, 0.0, 0.0), capabilities=["ptz_camera"]),
        last_seen_ns=time.time_ns(),
    )
    return storage


async def _write_snapshot(storage: Storage, settings: Settings, node_id: str, created_ns: int) -> Path:
    settings.effector_snapshot_dir.mkdir(parents=True, exist_ok=True)
    path = settings.effector_snapshot_dir / f"{node_id}-{created_ns}.jpg"
    path.write_bytes(b"\xff\xd8jpeg")
    await storage.insert_node_artifact(
        node_id=node_id, track_id=None, detection_id=None, path=str(path), created_ns=created_ns
    )
    return path


@pytest.mark.asyncio
async def test_housekeeping_expires_old_snapshot_rows_and_files(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    storage = await _storage_with_camera(settings)
    now_ns = time.time_ns()
    old_path = await _write_snapshot(
        storage, settings, "cam-1", now_ns - 2 * SNAPSHOT_RETENTION_SECONDS * NANOSECONDS_PER_SECOND
    )
    fresh_path = await _write_snapshot(storage, settings, "cam-1", now_ns - NANOSECONDS_PER_SECOND)

    summary = await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(now_ns=now_ns)

    assert summary["effector_snapshots"]["rows_deleted"] == 1
    assert summary["effector_snapshots"]["files_removed"] == 1
    assert not old_path.exists()
    assert fresh_path.exists()
    remaining = await storage.list_node_artifacts(node_id="cam-1")
    assert [row["path"] for row in remaining] == [str(fresh_path)]
    await storage.close()


@pytest.mark.asyncio
async def test_retention_continues_past_a_file_that_cannot_be_unlinked(tmp_path: Path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    storage = await _storage_with_camera(settings)
    now_ns = time.time_ns()
    old_ns = now_ns - 2 * SNAPSHOT_RETENTION_SECONDS * NANOSECONDS_PER_SECOND
    locked_path = await _write_snapshot(storage, settings, "cam-1", old_ns)
    old_path = await _write_snapshot(storage, settings, "cam-1", old_ns + 1)
    real_unlink = Path.unlink

    def unlink_refusing_locked(self: Path, *args, **kwargs) -> None:
        if self.name == locked_path.name:
            raise PermissionError("locked")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink_refusing_locked)

    summary = await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(now_ns=now_ns)

    assert summary["effector_snapshots"]["rows_deleted"] == 2
    assert summary["effector_snapshots"]["files_removed"] == 1
    assert locked_path.exists()
    assert not old_path.exists()
    await storage.close()


@pytest.mark.asyncio
async def test_retention_leaves_files_outside_the_snapshot_root(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    storage = await _storage_with_camera(settings)
    now_ns = time.time_ns()
    outside_path = tmp_path / "outside.jpg"
    outside_path.write_bytes(b"keep")
    await storage.insert_node_artifact(
        node_id="cam-1",
        track_id=None,
        detection_id=None,
        path=str(outside_path),
        created_ns=now_ns - 2 * SNAPSHOT_RETENTION_SECONDS * NANOSECONDS_PER_SECOND,
    )

    summary = await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(now_ns=now_ns)

    assert summary["effector_snapshots"]["rows_deleted"] == 1
    assert summary["effector_snapshots"]["files_removed"] == 0
    assert outside_path.exists()
    await storage.close()


@pytest.mark.asyncio
async def test_huge_retention_setting_does_not_overflow(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.retention_effector_snapshot_seconds = 10**12
    storage = await _storage_with_camera(settings)
    snapshot_path = await _write_snapshot(storage, settings, "cam-1", 1)

    summary = await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle()

    assert summary["effector_snapshots"] == {"cutoff_ns": 0, "rows_deleted": 0, "files_removed": 0}
    assert snapshot_path.exists()
    await storage.close()


@pytest.mark.asyncio
async def test_delete_node_unlinks_its_snapshot_files(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    storage = await _storage_with_camera(settings, "cam-del")
    await storage.upsert_node(
        NodeSpec(id="cam-keep", node_type=NodeType.POINT, position_m=(1.0, 0.0, 0.0), capabilities=["ptz_camera"]),
        last_seen_ns=time.time_ns(),
    )
    now_ns = time.time_ns()
    deleted_node_path = await _write_snapshot(storage, settings, "cam-del", now_ns)
    kept_node_path = await _write_snapshot(storage, settings, "cam-keep", now_ns)

    assert await delete_node_with_snapshot_files(storage, "cam-del", settings.effector_snapshot_dir) is True

    assert not deleted_node_path.exists()
    assert kept_node_path.exists()
    assert await storage.list_node_artifacts(node_id="cam-del") == []
    assert await delete_node_with_snapshot_files(storage, "cam-del", settings.effector_snapshot_dir) is False
    await storage.close()


@pytest.mark.asyncio
async def test_full_cleanup_removes_effector_snapshot_dir(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    storage = await _storage_with_camera(settings)
    snapshot_path = await _write_snapshot(storage, settings, "cam-1", time.time_ns())

    summary = await CleanupService(settings=settings, storage=storage).run_full_cleanup()

    assert summary["effector_snapshot_dir"]["removed"] is True
    assert not snapshot_path.exists()
    assert not settings.effector_snapshot_dir.exists()


@pytest.mark.asyncio
async def test_initialize_drops_legacy_effector_artifacts_backup(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    storage = Storage(db_path)
    await storage.initialize()
    await storage._require_db().execute(
        "CREATE TABLE effector_artifacts_backup_v1 (id TEXT PRIMARY KEY, path TEXT NOT NULL)"
    )
    await storage._require_db().commit()
    await storage.close()

    reopened = Storage(db_path)
    await reopened.initialize()
    assert not await reopened._table_exists("effector_artifacts_backup_v1")
    await reopened.close()


@pytest.mark.asyncio
async def test_delete_node_unlinks_the_live_view_picture_an_earlier_release_left(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    storage = await _storage_with_camera(settings, "cam-live")
    settings.effector_snapshot_dir.mkdir(parents=True, exist_ok=True)
    own_picture = settings.effector_snapshot_dir / "cam-live-live.jpg"
    other_picture = settings.effector_snapshot_dir / "cam-other-live.jpg"
    own_picture.write_bytes(b"jpeg")
    other_picture.write_bytes(b"jpeg")
    try:
        assert await delete_node_with_snapshot_files(storage, "cam-live", settings.effector_snapshot_dir) is True
    finally:
        await storage.close()
    assert not own_picture.exists()
    assert other_picture.exists()


@pytest.mark.asyncio
async def test_a_live_view_file_of_an_earlier_release_expires(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    storage = await _storage_with_camera(settings)
    settings.effector_snapshot_dir.mkdir(parents=True)
    now_ns = time.time_ns()
    ages_s = {"cam-1-live.jpg": 2 * SNAPSHOT_RETENTION_SECONDS, "cam-2-live.jpg": 1, "other.jpg": 2 * SNAPSHOT_RETENTION_SECONDS}
    for name, age_s in ages_s.items():
        path = settings.effector_snapshot_dir / name
        path.write_bytes(b"x")
        modified_ns = now_ns - age_s * NANOSECONDS_PER_SECOND
        os.utime(path, ns=(modified_ns, modified_ns))

    summary = await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(now_ns=now_ns)

    assert summary["effector_snapshots"]["files_removed"] == 1
    assert {path.name for path in settings.effector_snapshot_dir.iterdir()} == {"cam-2-live.jpg", "other.jpg"}
    await storage.close()
