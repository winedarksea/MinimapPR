"""The log of stored and moved calls that paging reads: bounded, and added to existing databases."""

from __future__ import annotations

import asyncio
import time

import aiosqlite
import pytest

from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.db import Storage
from minimappr.storage.detection_list_changes import ensure_detection_list_changes
from minimappr.storage.detection_paging import UnusablePageCursor
from minimappr.storage.storage_limits import StorageLimits
from tests.analytics_route_test_helpers import NOW_NS, store_call


@pytest.fixture
async def open_storage(tmp_path):
    """Opens the test's database, again after a close. An open one would keep a failed run from ending."""
    opened = []

    async def open_one(limits: StorageLimits = StorageLimits()) -> Storage:
        opened.append(Storage(tmp_path / "log.db", limits=limits))
        await opened[-1].initialize()
        return opened[-1]

    yield open_one
    for storage in opened:
        await storage.close()


async def _logged(storage: Storage) -> list[tuple]:
    rows = await (
        await storage._require_db().execute("SELECT sequence, detection_id, timestamp_ns_before FROM detection_list_changes ORDER BY sequence")
    ).fetchall()
    return [tuple(row) for row in rows]


async def _trigger_sql(db) -> dict[str, str]:
    rows = await db.execute_fetchall("SELECT name, sql FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'detection_list%'")
    return {row[0]: row[1] for row in rows}


async def test_servers_that_start_together_all_get_the_triggers(open_storage) -> None:
    storage = await open_storage()
    db = storage._require_db()
    servers = [await aiosqlite.connect(storage.db_path) for _ in range(8)]
    try:
        for server in servers:
            server.row_factory = aiosqlite.Row
        for entries_kept in range(10, 30):  # Another number each time, so there is something to do.
            await asyncio.gather(*(ensure_detection_list_changes(server, entries_kept=entries_kept) for server in servers))
            triggers = await _trigger_sql(db)
            assert len(triggers) == 2 and all(f"- {entries_kept};" in sql for sql in triggers.values())
    finally:
        for server in servers:
            await server.close()


async def test_a_start_that_finds_the_triggers_as_they_should_be_writes_nothing(open_storage) -> None:
    storage = await open_storage()
    async with aiosqlite.connect(storage.db_path) as server:
        server.row_factory = aiosqlite.Row
        await server.execute("PRAGMA query_only=ON")
        await ensure_detection_list_changes(server, entries_kept=StorageLimits().detection_list_changes_kept)


async def test_only_new_calls_and_changed_times_are_logged(open_storage) -> None:
    storage = await open_storage()
    call = await store_call(storage, minutes_ago=0)
    db = storage._require_db()
    await db.execute("UPDATE detections SET timestamp_ns = timestamp_ns, label = 'Crow'")
    await db.execute("UPDATE detections SET timestamp_ns = timestamp_ns - 5")
    await db.commit()
    assert await _logged(storage) == [(1, call, None), (2, call, NOW_NS)]


async def test_the_log_keeps_a_bounded_number_of_changes(open_storage) -> None:
    storage = await open_storage(StorageLimits(detection_list_changes_kept=5))
    stored = [await store_call(storage) for _ in range(12)]
    assert [row[1] for row in await _logged(storage)] == stored[-5:]


async def test_an_existing_database_gets_the_log_and_another_limit_replaces_the_old_one(open_storage) -> None:
    storage = await open_storage()
    db = storage._require_db()
    for name in ("detection_list_change_stored", "detection_list_change_moved"):
        await db.execute(f"DROP TRIGGER {name}")
    await db.execute("DROP TABLE detection_list_changes")
    await store_call(storage)
    await storage.close()
    storage = await open_storage(StorageLimits(detection_list_changes_kept=2))
    stored = [await store_call(storage) for _ in range(4)]
    assert [row[1] for row in await _logged(storage)] == stored[-2:]


async def test_a_table_of_a_development_revision_is_replaced(open_storage) -> None:
    storage = await open_storage()
    db = storage._require_db()
    await db.execute("DROP TABLE detection_list_changes")
    await db.execute(
        "CREATE TABLE detection_list_changes"
        " (sequence INTEGER PRIMARY KEY, detection_id TEXT NOT NULL, timestamp_ns_before INTEGER)"
    )
    await db.commit()
    await storage.close()
    await storage.initialize()
    call = await store_call(storage)
    assert [row[1:] for row in await _logged(storage)] == [(call, None)]


async def test_the_cleanup_drops_old_entries_and_counting_goes_on(open_storage, tmp_path) -> None:
    storage = await open_storage()
    settings = Settings(
        db_path=tmp_path / "log.db", snippet_dir=tmp_path / "snippets", large_artifact_dir=tmp_path / "artifacts",
        retention_policy_path=tmp_path / "cleanup-policy.json", retention_detection_list_changes_seconds=3600,
    )
    cleanup = CleanupService(settings=settings, storage=storage)
    await store_call(storage)
    newest_before = (await _logged(storage))[-1][0]
    now_ns = time.time_ns()
    early = await cleanup.run_housekeeping_cycle(now_ns=now_ns)
    assert early["retention_cleanup"]["detection_list_changes"] == 0
    late = await cleanup.run_housekeeping_cycle(now_ns=now_ns + 3601 * 1_000_000_000)
    assert late["retention_cleanup"]["detection_list_changes"] == 1
    assert await _logged(storage) == []
    await store_call(storage)
    assert (await _logged(storage))[0][0] == newest_before + 1


async def test_a_page_after_the_cleanup_is_right_or_refused(open_storage) -> None:
    storage = await open_storage()
    for minutes_ago in range(1, 5):
        await store_call(storage, minutes_ago=minutes_ago)
    every_call = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS + 1)
    _, _, cursor = await storage.analytics_detection_page(every_call, limit=2)
    drop_all = {"tier_ttls_seconds": {}, "operational_ttls_seconds": {"detection_list_changes": 0}}
    await storage.cleanup_retention(now_ns=time.time_ns(), **drop_all)
    # Nothing was stored since the first page, so nothing is missing.
    rows, total, _ = await storage.analytics_detection_page(every_call, limit=5, cursor=cursor)
    assert (len(rows), total) == (2, 4)
    await store_call(storage)
    await storage.cleanup_retention(now_ns=time.time_ns(), **drop_all)
    with pytest.raises(UnusablePageCursor):
        await storage.analytics_detection_page(every_call, limit=5, cursor=cursor)


async def test_the_log_file_of_the_database_shrinks_again(open_storage, tmp_path) -> None:
    limit = 1_000_000
    storage = await open_storage(StorageLimits(sqlite_journal_size_limit_bytes=limit))
    wal = tmp_path / "log.db-wal"
    async with storage._analytics_snapshot() as reader:
        # An open snapshot keeps the log from being used again, so it grows.
        await reader.execute_fetchall("SELECT COUNT(*) FROM detections")
        for _ in range(8):
            async with storage.begin_batch():
                for _ in range(100):
                    await store_call(storage, note="x" * 4000)
        assert wal.stat().st_size > 3 * limit
    await storage._checkpoint_wal()
    await store_call(storage)
    assert wal.stat().st_size <= limit
