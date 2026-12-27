"""The label counts and lists read an index, and existing databases get it once."""

from __future__ import annotations

import asyncio
from pathlib import Path
from zoneinfo import ZoneInfo

import aiosqlite
import pytest

from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter, CountBasis
from minimappr.storage.analytics_detection_indexes import (
    ANALYTICS_DETECTION_INDEXES,
    ensure_analytics_detection_indexes,
)
from minimappr.storage.db import Storage
from tests.analytics_route_test_helpers import NOW_NS, store_call

INDEX_NAMES = {name for name, _ in ANALYTICS_DETECTION_INDEXES}
LABEL_INDEX = {
    CountBasis.MODEL: "idx_detections_model_label_heard (label=? AND timestamp_ns>? AND timestamp_ns<?)",
    CountBasis.CORRECTED: "idx_detections_corrected_label_heard (<expr>=? AND timestamp_ns>? AND timestamp_ns<?)",
    CountBasis.CONFIRMED: "idx_detections_corrected_label_heard (<expr>=? AND timestamp_ns>? AND timestamp_ns<?)",
}


async def _index_names(storage: Storage) -> set[str]:
    rows = await (await storage._require_db().execute("SELECT name FROM sqlite_master WHERE type = 'index'")).fetchall()
    return {row["name"] for row in rows}


async def _plans_of(storage: Storage, monkeypatch, query) -> list[str]:
    """The table access of every statement on ``detections`` that `query` runs."""
    statements = []
    execute = aiosqlite.Connection.execute_fetchall
    monkeypatch.setattr(
        aiosqlite.Connection,
        "execute_fetchall",
        lambda db, sql, parameters=(): statements.append((sql, parameters)) or execute(db, sql, parameters),
    )
    await query()
    monkeypatch.undo()
    plans = []
    for sql, parameters in statements:
        if "FROM detections" not in sql and "JOIN detections" not in sql:
            continue
        assert "COALESCE(label" not in sql.replace(" ", "")
        plan = await (await storage._require_db().execute(f"EXPLAIN QUERY PLAN {sql}", parameters)).fetchall()
        plans += [row["detail"] for row in plan if "detections USING" in row["detail"] or row["detail"] == "SCAN detections"]
    return plans


@pytest.mark.parametrize("basis", list(CountBasis))
@pytest.mark.parametrize("has_statistics", [False, True])
async def test_label_queries_use_an_index_on_label_and_time(tmp_path, monkeypatch, basis, has_statistics) -> None:
    storage = Storage(tmp_path / "plans.db")
    await storage.initialize()
    # Enough rows that the planner does not prefer to scan a tiny table.
    async with storage.begin_batch():
        for index in range(600):
            review = ("confirmed", None) if index % 7 == 0 else None
            await store_call(storage, f"Species {index % 20}", minutes_ago=index, review=review)
    if has_statistics:
        await storage._require_db().execute("ANALYZE")
    of_label = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS, basis=basis, label="Species 1")
    for query in (
        lambda: storage.label_detail(of_label, time_zone=ZoneInfo("America/Chicago")),
        lambda: storage.analytics_detection_page(of_label, limit=2),
    ):
        plans = await _plans_of(storage, monkeypatch, query)
        assert len(plans) == 2
        assert all(plan.endswith(LABEL_INDEX[basis]) for plan in plans), plans
    of_all_labels = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS, basis=basis)
    queries = [lambda: storage.label_summaries(of_all_labels)]
    if not has_statistics:  # With them the planner rightly scans a table this small for a list of everything.
        queries.append(lambda: storage.analytics_detection_page(of_all_labels, limit=2))
    for query in queries:
        plans = await _plans_of(storage, monkeypatch, query)
        assert plans and all(plan.startswith("SEARCH") and "timestamp_ns>?" in plan for plan in plans), plans
    await storage.close()


@pytest.mark.parametrize("has_statistics", [False, True])
async def test_the_classifier_queries_read_no_feature_summary(tmp_path, monkeypatch, has_statistics) -> None:
    storage = Storage(tmp_path / "classifiers.db")
    await storage.initialize()
    async with storage.begin_batch():
        for index in range(600):
            await store_call(storage, f"Species {index % 20}", minutes_ago=index)
    if has_statistics:
        await storage._require_db().execute("ANALYZE")
    (plan,) = await _plans_of(storage, monkeypatch, storage.list_classifiers)
    assert "USING" in plan and "idx_detections_classifier_heard" in plan
    # The label leaves fewer calls to read than the classifier does.
    of_both = AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS, label="Species 1", classifier="yamnet")
    plans = await _plans_of(storage, monkeypatch, lambda: storage.analytics_detection_page(of_both, limit=2))
    assert plans and all(plan.endswith(LABEL_INDEX[CountBasis.CORRECTED]) for plan in plans), plans
    await storage.close()


async def test_an_index_on_an_outdated_expression_is_built_again(tmp_path: Path) -> None:
    """Which JSON check is indexed depends on the SQLite version; another one's index would never be read."""
    storage = Storage(tmp_path / "other_sqlite.db")
    await storage.initialize()
    schema_sql = "SELECT name, rootpage, sql FROM sqlite_master WHERE type = 'index' ORDER BY name"
    db = storage._require_db()
    current = [tuple(row) for row in await db.execute_fetchall(schema_sql)]
    await storage.close()
    await storage.initialize()
    db = storage._require_db()
    assert [tuple(row) for row in await db.execute_fetchall(schema_sql)] == current  # Not built at every start.
    await db.execute("DROP INDEX idx_detections_classifier_heard")
    await db.execute("CREATE INDEX idx_detections_classifier_heard ON detections(json_valid(feature_summary_json))")
    await db.commit()
    await storage.close()
    await storage.initialize()
    rebuilt = await storage._require_db().execute_fetchall(schema_sql)
    assert {row["name"]: row["sql"] for row in rebuilt} == {name: sql for name, _, sql in current}
    await storage.close()


async def test_servers_that_start_together_build_the_indexes_once(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "shared.db")
    await storage.initialize()
    async with storage.begin_batch():
        for index in range(2000):
            await store_call(storage, minutes_ago=index)
    servers = [await aiosqlite.connect(storage.db_path) for _ in range(8)]
    try:
        for _ in range(3):
            for name in INDEX_NAMES:
                await storage._require_db().execute(f"DROP INDEX {name}")
            await storage._require_db().commit()
            await asyncio.gather(*(ensure_analytics_detection_indexes(server) for server in servers))
            assert INDEX_NAMES <= await _index_names(storage)
    finally:
        for server in servers:
            await server.close()
        await storage.close()


async def test_a_start_waits_for_another_server_that_builds_longer_than_a_lock_is_waited_for(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "slow.db")
    await storage.initialize()
    await storage._require_db().execute("DROP INDEX idx_detections_classifier_heard")
    await storage._require_db().commit()
    async with aiosqlite.connect(storage.db_path) as second:
        await second.execute("PRAGMA busy_timeout=50")
        await storage._require_db().execute("BEGIN IMMEDIATE")
        start = asyncio.create_task(ensure_analytics_detection_indexes(second))
        await asyncio.sleep(0.6)
        assert not start.done()
        await storage._require_db().rollback()
        await asyncio.wait_for(start, 10)
    assert INDEX_NAMES <= await _index_names(storage)
    await storage.close()


async def test_an_existing_database_gets_the_indexes_and_a_second_start_changes_nothing(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "old.db")
    await storage.initialize()
    for name in INDEX_NAMES:
        await storage._require_db().execute(f"DROP INDEX {name}")
    await store_call(storage, "American Robin", review=("confirmed", "Song Sparrow"))
    await storage.close()
    for _ in range(2):
        await storage.initialize()
        assert INDEX_NAMES <= await _index_names(storage)
        summaries = await storage.label_summaries(AnalyticsDetectionFilter(start_ns=0, end_ns=NOW_NS))
        assert [row["label"] for row in summaries] == ["Song Sparrow"]
        await storage.close()
