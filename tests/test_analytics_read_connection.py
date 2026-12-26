"""Analytics reads have a connection of their own, so a long one never delays a write."""

from __future__ import annotations

import asyncio
import sqlite3

import pytest

from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.db import Storage
from tests.analytics_route_test_helpers import NOW_NS, store_call

EVERY_CALL = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS + 1)
# Never ends by itself; stopped by closing the storage or by `interrupt`.
ENDLESS_READ_SQL = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
WRITE_DEADLINE_S = 5.0


@pytest.fixture
async def storage(tmp_path):
    opened = Storage(tmp_path / "Ridge 100% #1?.db")  # Characters that mean something in a file: URI.
    await opened.initialize()
    yield opened
    await opened.close()


async def _start_endless_read(storage: Storage) -> asyncio.Task:
    async def read_for_ever() -> None:
        async with storage._analytics_snapshot() as connection:
            await connection.execute_fetchall(ENDLESS_READ_SQL)

    read = asyncio.create_task(read_for_ever())
    # A second request waits for the first: proof that it runs.
    waiting = asyncio.create_task(storage.list_classifiers())
    await asyncio.wait({waiting}, timeout=0.2)
    assert not read.done() and not waiting.done()
    waiting.cancel()
    return read


async def test_a_write_finishes_while_a_long_analytics_read_runs(storage) -> None:
    read = await _start_endless_read(storage)
    write = asyncio.create_task(store_call(storage))
    finished_beside_the_read, _ = await asyncio.wait({write}, timeout=WRITE_DEADLINE_S)
    read_still_ran = not read.done()
    # Before the assertions: a write that waits for the read would hold up the whole run.
    await storage._analytics_reads._connection.interrupt()
    await write
    assert finished_beside_the_read and read_still_ran
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        await read
    assert len(await storage.label_summaries(EVERY_CALL)) == 1


@pytest.mark.parametrize(
    "count_calls",
    [
        lambda storage: _count(storage.label_summaries(EVERY_CALL), lambda rows: sum(row["count"] for row in rows)),
        lambda storage: _count(storage.list_classifiers(), lambda rows: sum(row["count"] for row in rows)),
        lambda storage: _count(storage.heatmap_bins(EVERY_CALL, bin_deg=0.1, max_bins=9), lambda heat: heat["located_calls"]),
        lambda storage: _count(
            storage.detection_matrix(EVERY_CALL, bucket_edges_ns=[0, NOW_NS + 1], max_labels=9), lambda m: m.bucket_totals[0]
        ),
        lambda storage: _count(storage.analytics_detection_page(EVERY_CALL, limit=1), lambda page: page[1]),
    ],
)
async def test_a_stored_call_is_counted_at_once(storage, count_calls) -> None:
    for expected in range(1, 6):
        await store_call(storage)
        assert await count_calls(storage) == expected


async def _count(query, calls_of) -> int:
    return calls_of(await query)


async def test_analytics_queries_never_use_the_connection_that_writes(storage, monkeypatch) -> None:
    await store_call(storage)
    writer = storage._require_db()
    statements = []
    execute = writer.execute
    monkeypatch.setattr(writer, "execute", lambda sql, *rest: statements.append(sql) or execute(sql, *rest))
    await storage.label_summaries(EVERY_CALL)
    await storage.list_classifiers()
    await storage.heatmap_bins(EVERY_CALL, bin_deg=0.1, max_bins=9)
    await storage.detection_matrix(EVERY_CALL, bucket_edges_ns=[0, NOW_NS + 1], max_labels=9)
    await storage.analytics_detection_page(EVERY_CALL, limit=1)
    assert not [sql for sql in statements if "FROM detections" in sql]


async def test_the_analytics_connection_cannot_write(storage) -> None:
    async with storage._analytics_snapshot() as connection:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            await connection.execute_fetchall("DELETE FROM detections")


async def test_a_cancelled_or_failed_request_leaves_the_connection_usable(storage) -> None:
    read = await _start_endless_read(storage)
    read.cancel()
    await asyncio.sleep(0.05)
    await storage._analytics_reads._connection.interrupt()
    with pytest.raises(asyncio.CancelledError):
        await read
    with pytest.raises(sqlite3.OperationalError):
        async with storage._analytics_snapshot() as connection:
            await connection.execute_fetchall("SELECT nothing FROM nowhere")
    await store_call(storage)
    assert len(await storage.label_summaries(EVERY_CALL)) == 1


async def test_closing_ends_a_running_read_and_a_later_start_reads_again(storage) -> None:
    await store_call(storage)
    read = await _start_endless_read(storage)
    waiting = asyncio.create_task(storage.label_summaries(EVERY_CALL))
    await asyncio.sleep(0)
    await asyncio.wait_for(storage.close(), WRITE_DEADLINE_S)
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        await read
    with pytest.raises(RuntimeError, match="not initialized"):
        await waiting
    await storage.initialize()
    assert len(await storage.label_summaries(EVERY_CALL)) == 1
