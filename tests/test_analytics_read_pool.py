"""Analytics reads that take long hold up neither the writes nor the requests that are quickly answered."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import time
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest

from minimappr.storage import label_summary_queries
from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.db import Storage
from minimappr.storage.review_queue_scope import ReviewQueueScope
from minimappr.storage.storage_limits import StorageLimits
from tests.analytics_route_test_helpers import MINUTE_NS, NOW_NS, store_call

# Every period counts as one with many calls.
MANY_CALLS_FROM_THE_FIRST = {"analytics_light_request_calls": 0}
EVERY_CALL = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS + 1)
KILLDEER = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS + 1, label="Killdeer")
ENDLESS_SQL = "(WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n)"
MORE_REQUESTS_THAN_CONNECTIONS = 6
ANSWER_DEADLINE_S = 5.0


class EndlessFilter(AnalyticsDetectionFilter):
    """Any query with it reads until it is stopped."""

    def where(self) -> tuple[str, tuple[object, ...]]:
        return f"timestamp_ns >= 0 AND {ENDLESS_SQL} > 0", ()


ENDLESS = EndlessFilter(start_ns=0, end_ns=NOW_NS + 1)
HEAVY_QUERIES = {
    "classifiers": lambda storage: storage.list_classifiers(),
    "label summaries": lambda storage: storage.label_summaries(ENDLESS),
    "heatmap": lambda storage: storage.heatmap_bins(ENDLESS, bin_deg=0.1, max_bins=9),
    "matrix": lambda storage: storage.detection_matrix(ENDLESS, bucket_edges_ns=[0, NOW_NS + 1], max_labels=9),
    "list of all calls": lambda storage: storage.analytics_detection_page(ENDLESS, limit=1),
}


@pytest.fixture
async def storage(tmp_path) -> AsyncIterator[Storage]:
    opened = Storage(tmp_path / "pool.db", limits=StorageLimits(**MANY_CALLS_FROM_THE_FIRST))
    await opened.initialize()
    await store_call(opened, "Killdeer")
    yield opened
    await opened.close()


@contextlib.asynccontextmanager
async def _running(storage: Storage, query: Callable[[Storage], Awaitable], requests: int) -> AsyncIterator[list]:
    tasks = [asyncio.create_task(query(storage)) for _ in range(requests)]
    try:
        await asyncio.sleep(0.2)
        assert not any(task.done() for task in tasks)
        yield tasks
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.wait(tasks, timeout=ANSWER_DEADLINE_S)


async def _killdeer_calls(storage: Storage) -> int:
    _, total, _ = await asyncio.wait_for(storage.analytics_detection_page(KILLDEER, limit=1), ANSWER_DEADLINE_S)
    return total


@pytest.mark.parametrize("connections", [2, 3])
@pytest.mark.parametrize("heavy_query", HEAVY_QUERIES.values(), ids=HEAVY_QUERIES)
async def test_a_light_request_is_answered_beside_any_number_of_heavy_ones(
    tmp_path, monkeypatch, heavy_query, connections
) -> None:
    monkeypatch.setattr(label_summary_queries, "CLASSIFIER_SQL", ENDLESS_SQL)
    storage = Storage(tmp_path / "heavy.db", limits=StorageLimits(analytics_read_connections=connections, **MANY_CALLS_FROM_THE_FIRST))
    await storage.initialize()
    try:
        await store_call(storage, "Killdeer")
        async with _running(storage, heavy_query, MORE_REQUESTS_THAN_CONNECTIONS) as heavy_requests:
            for expected in (2, 3):
                await store_call(storage, "Killdeer")
                assert await _killdeer_calls(storage) == expected
            assert not any(request.done() for request in heavy_requests)
    finally:
        await storage.close()


@pytest.mark.parametrize(
    "query",
    [
        lambda storage, calls: storage.analytics_detection_page(calls, limit=1),
        lambda storage, calls: storage.label_summaries(calls),
        lambda storage, calls: storage.heatmap_bins(calls, bin_deg=0.1, max_bins=9),
        lambda storage, calls: storage.detection_matrix(calls, bucket_edges_ns=[calls.start_ns, calls.end_ns], max_labels=9),
        lambda storage, calls: storage.review_queue_page(ReviewQueueScope(calls.start_ns, calls.end_ns, 0.1), limit=1),
    ],
)
async def test_a_period_with_few_calls_does_not_wait_behind_heavy_requests(tmp_path, monkeypatch, query) -> None:
    monkeypatch.setattr(label_summary_queries, "CLASSIFIER_SQL", ENDLESS_SQL)
    storage = Storage(tmp_path / "periods.db", limits=StorageLimits(analytics_light_request_calls=2))
    await storage.initialize()
    try:
        for minutes_ago in (1, 2, 60):
            await store_call(storage, minutes_ago=minutes_ago)
        two_calls = AnalyticsDetectionFilter(start_ns=NOW_NS - 10 * MINUTE_NS, end_ns=NOW_NS)
        async with _running(storage, HEAVY_QUERIES["classifiers"], MORE_REQUESTS_THAN_CONNECTIONS):
            await asyncio.wait_for(query(storage, two_calls), ANSWER_DEADLINE_S)
            three_calls = asyncio.create_task(query(storage, EVERY_CALL))
            await asyncio.sleep(0.3)
            assert not three_calls.done()
        await asyncio.wait_for(three_calls, ANSWER_DEADLINE_S)
    finally:
        await storage.close()


async def test_a_write_finishes_while_long_analytics_reads_run(storage) -> None:
    async with _running(storage, HEAVY_QUERIES["heatmap"], MORE_REQUESTS_THAN_CONNECTIONS) as requests:
        await asyncio.wait_for(store_call(storage), ANSWER_DEADLINE_S)
        assert not any(request.done() for request in requests)


async def test_every_connection_serves_light_requests_and_no_more_run_at_once(storage) -> None:
    connections = StorageLimits().analytics_read_connections
    leave = asyncio.Event()
    in_use = []

    async def stay() -> None:
        async with storage._analytics_snapshot() as connection:
            in_use.append(connection)
            await leave.wait()

    requests = [asyncio.create_task(stay()) for _ in range(connections + 2)]
    await asyncio.sleep(0.2)
    assert len(in_use) == len(set(in_use)) == connections
    leave.set()
    await asyncio.gather(*requests)
    assert len(set(in_use)) == connections


async def test_a_cancelled_request_stops_reading_and_gives_its_connection_back_clean(storage) -> None:
    async with _running(storage, HEAVY_QUERIES["heatmap"], MORE_REQUESTS_THAN_CONNECTIONS):
        pass
    await store_call(storage, "Killdeer")
    # As many at once as there are connections, so each of them is asked.
    snapshots = [storage._analytics_snapshot() for _ in range(StorageLimits().analytics_read_connections)]
    async with asyncio.timeout(ANSWER_DEADLINE_S):
        for snapshot in snapshots:
            connection = await snapshot.__aenter__()
            ((calls,),) = await connection.execute_fetchall("SELECT COUNT(*) FROM detections")
            assert calls == 2
        for snapshot in snapshots:
            await snapshot.__aexit__(None, None, None)


async def test_a_request_cancelled_twice_leaves_nothing_to_the_next_one(storage) -> None:
    for _ in range(5):
        for _ in range(StorageLimits().analytics_read_connections):
            request = asyncio.create_task(storage.analytics_detection_page(ENDLESS, limit=1))
            await asyncio.sleep(0.01)
            request.cancel()
            await asyncio.sleep(0)
            request.cancel()
            await asyncio.wait({request})
        started = time.monotonic()
        assert await _killdeer_calls(storage) == 1
        assert time.monotonic() - started < ANSWER_DEADLINE_S


async def test_a_failed_request_leaves_the_connections_usable(storage) -> None:
    for _ in range(MORE_REQUESTS_THAN_CONNECTIONS):
        with pytest.raises(sqlite3.OperationalError, match="nowhere"):
            async with storage._analytics_snapshot() as connection:
                await connection.execute_fetchall("SELECT 1 FROM nowhere")
    assert await _killdeer_calls(storage) == 1


async def test_closing_ends_running_and_waiting_requests_and_a_later_start_reads_again(storage) -> None:
    async with _running(storage, HEAVY_QUERIES["heatmap"], MORE_REQUESTS_THAN_CONNECTIONS) as requests:
        await asyncio.wait_for(storage.close(), ANSWER_DEADLINE_S)
        ends = await asyncio.wait_for(asyncio.gather(*requests, return_exceptions=True), ANSWER_DEADLINE_S)
    running = [end for end in ends if isinstance(end, sqlite3.OperationalError) and "interrupted" in str(end)]
    waiting = [end for end in ends if isinstance(end, RuntimeError) and "not initialized" in str(end)]
    assert len(running) == StorageLimits().analytics_read_connections - 1
    assert len(running) + len(waiting) == len(ends), ends
    with pytest.raises(RuntimeError, match="not initialized"):
        await storage.label_summaries(EVERY_CALL)
    await storage.initialize()
    assert await _killdeer_calls(storage) == 1


async def test_checkpoints_get_as_far_as_the_oldest_open_snapshot_and_the_log_starts_over_after_a_pause(storage) -> None:
    writer = storage._require_db()

    async def checkpoint_after_more_calls() -> tuple[int, int]:
        """(pages in the log, those copied into the database)"""
        async with storage.begin_batch():
            for _ in range(20):
                await store_call(storage)
        ((_, in_log, copied),) = await writer.execute_fetchall("PRAGMA wal_checkpoint(PASSIVE)")
        return in_log, copied

    async def start_reading():
        snapshot = storage._analytics_snapshot()
        connection = await snapshot.__aenter__()
        await connection.execute_fetchall("SELECT COUNT(*) FROM detections")
        return snapshot

    reads = [await start_reading()]
    copied_so_far = []
    # At every moment one request reads, and none reads throughout.
    for _ in range(4):
        in_log, copied = await checkpoint_after_more_calls()
        assert copied < in_log
        copied_so_far.append(copied)
        reads.append(await start_reading())
        await reads.pop(0).__aexit__(None, None, None)
    assert copied_so_far == sorted(set(copied_so_far))
    await reads.pop().__aexit__(None, None, None)
    in_log_after_the_pause, copied = await checkpoint_after_more_calls()
    assert in_log_after_the_pause == copied
    in_log, copied = await checkpoint_after_more_calls()
    assert in_log == copied < in_log_after_the_pause
