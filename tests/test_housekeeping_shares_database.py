"""Cleanup batches against a second process writing, and against a shutdown.

In a split deployment the API process commits to the same database file, and a
stop request can cancel housekeeping at any await.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from minimappr.cleanup_policy import CleanupPolicy
from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.effector_snapshot_retention import run_effector_snapshot_retention
from minimappr.storage import policy_retention_pass
from minimappr.storage.db import Storage
from minimappr.storage.retention_write_batch import run_to_completion
from tests.test_storage_file_ownership import NOW_NS, _insert_detection_with_snippet

# Far above one bounded wait for the lock, far below the node's 0.9 s buffer.
MAX_GUARD_HOLD_SECONDS = 0.3


@pytest.fixture
async def storage(tmp_path: Path):
    instance = Storage(tmp_path / "shared.db")
    await instance.initialize()
    try:
        yield instance
    finally:
        await instance.close()


async def _insert_expired_artifact(storage: Storage, tmp_path: Path) -> Path:
    path = tmp_path / "old.bin"
    path.write_bytes(b"x")
    await storage.insert_large_artifact(
        artifact_type="clip", path=str(path), retention_tier="short", source_detection_id=None,
        source_track_id=None, created_ns=1, expires_ns=None,
    )
    return path


async def _insert_snapshot(storage: Storage, tmp_path: Path) -> Path:
    path = tmp_path / "effector" / "shot.jpg"
    path.parent.mkdir()
    path.write_bytes(b"x")
    db = storage._require_db()
    await db.execute("PRAGMA foreign_keys=OFF")
    await db.execute("INSERT INTO node_artifacts (id, node_id, path, created_ns) VALUES ('a', 'n', ?, 1)", (str(path),))
    await db.commit()
    return path


async def _expire_rows(storage: Storage) -> None:
    await storage.cleanup_retention(now_ns=NOW_NS, tier_ttls_seconds={"short": 1})


async def _expire_by_policy(storage: Storage) -> None:
    policy = CleanupPolicy.from_file(
        Path("missing"), default_snippet_max_age_seconds=1, default_artifact_max_age_seconds=1
    )
    await storage.cleanup_policy_managed_files(now_ns=NOW_NS, policy=policy)


async def _expire_snapshots(storage: Storage) -> None:
    settings = Settings(db_path=storage.db_path, effector_snapshot_dir=storage.db_path.parent / "effector")
    await run_effector_snapshot_retention(settings=settings, storage=storage, now_ns=NOW_NS, dry_run=False)


async def _insert_detection(storage: Storage, tmp_path: Path) -> Path:
    return await _insert_detection_with_snippet(storage, tmp_path, "det-old", timestamp_ns=1)


PASSES = pytest.mark.parametrize(
    ("insert_expired", "expire"),
    [
        (_insert_detection, _expire_rows),
        (_insert_expired_artifact, _expire_rows),
        (_insert_detection, _expire_by_policy),
        (_insert_expired_artifact, _expire_by_policy),
        (_insert_snapshot, _expire_snapshots),
    ],
)


@pytest.mark.asyncio
@PASSES
async def test_another_process_committing_after_every_read_does_not_abort_cleanup(
    storage: Storage, tmp_path: Path, monkeypatch, insert_expired, expire
) -> None:
    expired = await insert_expired(storage, tmp_path)
    db = storage._require_db()
    fetchall = db.execute_fetchall

    async def fetch_then_other_process_commits(sql, parameters=None):
        rows = await fetchall(sql, parameters)
        # Refused while a batch holds the write lock, which is just as good.
        with contextlib.suppress(sqlite3.OperationalError), contextlib.closing(
            sqlite3.connect(storage.db_path, timeout=0)
        ) as other_process, other_process:
            other_process.execute("INSERT INTO labels (id, name, category, source, created_ns)"
                                  " VALUES (hex(randomblob(8)), hex(randomblob(8)), 'c', 's', 1)")
        return rows

    monkeypatch.setattr(db, "execute_fetchall", fetch_then_other_process_commits)
    await expire(storage)
    assert not expired.exists()


@pytest.mark.asyncio
@PASSES
async def test_waiting_for_the_other_process_does_not_hold_the_write_guard(
    storage: Storage, tmp_path: Path, insert_expired, expire
) -> None:
    expired = await insert_expired(storage, tmp_path)
    locked = threading.Event()

    def hold_database_lock() -> None:
        with contextlib.closing(sqlite3.connect(storage.db_path)) as other_process:
            other_process.execute("BEGIN IMMEDIATE")
            locked.set()
            time.sleep(1.0)
            other_process.rollback()

    guard, holds = storage._write_guard, []

    @contextlib.asynccontextmanager
    async def timed_guard():
        async with guard():
            started = time.perf_counter()
            try:
                yield
            finally:
                holds.append(time.perf_counter() - started)

    storage._write_guard = timed_guard
    other = asyncio.create_task(asyncio.to_thread(hold_database_lock))
    await asyncio.to_thread(locked.wait)
    await expire(storage)
    await other
    assert not expired.exists()
    assert max(holds) < MAX_GUARD_HOLD_SECONDS
    # Ordinary writers still get the connection's normal patience.
    assert (await (await storage._require_db().execute("PRAGMA busy_timeout")).fetchone())[0] >= 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_at", ["_unlink_released_paths", "checkpoint"])
@pytest.mark.parametrize("expire", [_expire_rows, _expire_by_policy])
async def test_a_shutdown_after_the_commit_still_deletes_the_files(
    storage: Storage, tmp_path: Path, monkeypatch, expire, cancel_at: str
) -> None:
    artifact = await _insert_expired_artifact(storage, tmp_path)
    reached = asyncio.Event()
    loop = asyncio.get_running_loop()
    if cancel_at == "checkpoint":
        def slow_checkpoint(_db_path: Path) -> None:
            loop.call_soon_threadsafe(reached.set)
            time.sleep(0.1)

        monkeypatch.setattr(policy_retention_pass, "checkpoint_wal_passively", slow_checkpoint)
    else:
        unlink = storage._unlink_released_paths

        async def slow_unlink(paths, **kwargs):
            if paths:
                reached.set()
                await asyncio.sleep(0.1)
            return await unlink(paths, **kwargs)

        monkeypatch.setattr(storage, "_unlink_released_paths", slow_unlink)
    cleanup = asyncio.create_task(expire(storage))
    await reached.wait()
    cleanup.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cleanup
    assert await storage._require_db().execute_fetchall("SELECT 1 FROM large_artifacts") == []
    assert not artifact.exists()


@pytest.mark.asyncio
async def test_a_batch_failing_during_shutdown_does_not_hide_the_cancellation() -> None:
    async def fail_later() -> None:
        await asyncio.sleep(0.05)
        raise RuntimeError("planned failure")

    waiting = asyncio.create_task(run_to_completion(fail_later()))
    await asyncio.sleep(0.01)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting


@pytest.mark.asyncio
async def test_housekeeping_reads_never_land_inside_a_frames_transaction(storage: Storage, tmp_path: Path) -> None:
    """A read there pins the transaction's snapshot; once the other process
    commits, the frame's own write fails with "database is locked"."""
    for index in range(3):
        await _insert_detection_with_snippet(storage, tmp_path, f"det-{index}", timestamp_ns=1)
    settings = Settings(
        db_path=storage.db_path, snippet_dir=tmp_path / "snippets", large_artifact_dir=tmp_path / "artifacts",
        retention_policy_path=tmp_path / "missing.json", effector_snapshot_dir=tmp_path / "effector",
        object_recording_raw_root_dir=tmp_path / "raw", speech_audio_dir=tmp_path / "speech",
    )
    service = CleanupService(settings=settings, storage=storage)
    cycle = asyncio.create_task(service.run_housekeeping_cycle(now_ns=NOW_NS))
    frames = 0
    with contextlib.closing(sqlite3.connect(storage.db_path)) as other_process:
        while not cycle.done():
            async with storage.begin_batch():
                await asyncio.sleep(0.003)  # time for housekeeping to slip a read in
                other_process.execute(
                    "INSERT INTO labels (id, name, category, source, created_ns)"
                    " VALUES (hex(randomblob(8)), hex(randomblob(8)), 'c', 's', 1)"
                )
                other_process.commit()
                await storage._require_db().execute("UPDATE labels SET created_ns = 2 WHERE id = 'frame'")
            frames += 1
            await asyncio.sleep(0)
    await cycle
    assert frames > 10
