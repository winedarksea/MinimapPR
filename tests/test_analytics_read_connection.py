"""Analytics reads have connections of their own, which cannot write, and miss no stored call."""

from __future__ import annotations

import sqlite3

import pytest

from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.db import Storage
from tests.analytics_route_test_helpers import NOW_NS, store_call

EVERY_CALL = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS + 1)


@pytest.fixture
async def storage(tmp_path):
    opened = Storage(tmp_path / "Ridge 100% #1?.db")  # Characters that mean something in a file: URI.
    await opened.initialize()
    yield opened
    await opened.close()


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
