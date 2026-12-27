"""No database thread outlives ``Storage.close()``: one left behind keeps the server process from ending.

``conftest`` lets such threads die with the test run, so nothing else would show it.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time

import aiosqlite
import pytest

from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.db import Storage
from minimappr.storage.storage_limits import StorageLimits
from tests.analytics_route_test_helpers import NOW_NS, store_call

THREAD_END_DEADLINE_S = 5.0
ENDLESS_SQL = "(WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n)"


class EndlessFilter(AnalyticsDetectionFilter):
    def where(self) -> tuple[str, tuple[object, ...]]:
        return f"timestamp_ns >= 0 AND {ENDLESS_SQL} > 0", ()


class DatabaseThreads:
    """Those begun since. Told by what they are not, because aiosqlite 0.21 and 0.22 make them differently."""

    def __init__(self) -> None:
        self._before = set(threading.enumerate())

    def running(self) -> list[threading.Thread]:
        # asyncio keeps its worker threads for the next call.
        return [t for t in threading.enumerate() if t not in self._before and not t.name.startswith("asyncio_")]

    async def all_ended(self) -> bool:
        give_up_at = time.monotonic() + THREAD_END_DEADLINE_S
        while self.running() and time.monotonic() < give_up_at:
            await asyncio.sleep(0.01)
        return not self.running()


@pytest.fixture
async def database_threads() -> DatabaseThreads:
    return DatabaseThreads()


async def test_a_closed_storage_leaves_no_thread(tmp_path, database_threads) -> None:
    storage = Storage(tmp_path / "used.db")
    await storage.initialize()
    # The one that writes and those of the pool: proof that they are seen.
    assert len(database_threads.running()) == 1 + StorageLimits().analytics_read_connections
    await store_call(storage)
    await storage.list_classifiers()
    await storage.close()
    assert await database_threads.all_ended(), database_threads.running()


async def test_a_storage_closed_while_requests_run_and_wait_leaves_no_thread(tmp_path, database_threads) -> None:
    storage = Storage(tmp_path / "busy.db", limits=StorageLimits(analytics_light_request_calls=0))
    await storage.initialize()
    await store_call(storage)
    endless = EndlessFilter(start_ns=0, end_ns=NOW_NS + 1)
    requests = [asyncio.create_task(storage.heatmap_bins(endless, bin_deg=0.1, max_bins=9)) for _ in range(6)]
    await asyncio.sleep(0.2)
    requests[0].cancel()  # Its statement still runs when the storage closes.
    await asyncio.sleep(0)
    await asyncio.wait_for(storage.close(), THREAD_END_DEADLINE_S)
    ends = await asyncio.gather(*requests, return_exceptions=True)
    assert all(isinstance(end, BaseException) for end in ends)
    assert await database_threads.all_ended(), database_threads.running()


def _schema_fails(monkeypatch, _path) -> None:
    async def fail(_storage) -> None:
        raise sqlite3.IntegrityError("a migration failed")

    monkeypatch.setattr(Storage, "_initialize_schema_and_migrations", fail)


def _lock_that_is_recovered_from_and_comes_back(monkeypatch, _path) -> None:
    async def fail(_storage) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(Storage, "_initialize_schema_and_migrations", fail)


def _second_reader_fails(monkeypatch, _path) -> None:
    connect = aiosqlite.connect
    readers = []

    def connect_first_reader_only(database, *args, **options):
        if options.get("uri"):
            readers.append(database)
            if len(readers) == 2:
                return connect("file:/nowhere/at/all.db?mode=ro", uri=True)
        return connect(database, *args, **options)

    monkeypatch.setattr(aiosqlite, "connect", connect_first_reader_only)


def _not_a_database(_monkeypatch, path) -> None:
    path.write_bytes(b"this is no database file " * 100)


def _not_a_file(_monkeypatch, path) -> None:
    path.mkdir()


@pytest.mark.parametrize(
    "break_start",
    [_schema_fails, _lock_that_is_recovered_from_and_comes_back, _second_reader_fails, _not_a_database, _not_a_file],
)
async def test_a_storage_closed_after_a_failed_start_leaves_no_thread(
    tmp_path, monkeypatch, database_threads, break_start
) -> None:
    path = tmp_path / "broken.db"
    break_start(monkeypatch, path)
    storage = Storage(path)
    with pytest.raises(sqlite3.Error):
        await storage.initialize()
    await storage.close()
    assert await database_threads.all_ended(), database_threads.running()
