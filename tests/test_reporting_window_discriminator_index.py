"""Canonical-row unique index with the 1F report-window discriminator (storage/reporting_window_index.py)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import aiosqlite
import pytest

from minimappr.models import DetectionEvent
from minimappr.storage.db import Storage
from minimappr.storage.reporting_window_index import (
    REPORT_WINDOW_DISCRIMINATOR_JSON_PATH,
    REPORTING_WINDOW_UNIQUE_INDEX_NAME,
)

WINDOW_START_NS = 1_764_000_000_000_000_000
WINDOW_END_NS = WINDOW_START_NS + 30_000_000_000
OLD_INDEX_SQL = f"""
    CREATE UNIQUE INDEX {REPORTING_WINDOW_UNIQUE_INDEX_NAME}
        ON detections(COALESCE(source_node_id, '__none__'), lower(label), report_window_start_ns, report_window_end_ns)
    WHERE report_window_start_ns IS NOT NULL AND report_window_end_ns IS NOT NULL
"""


def _detection(detection_id: str, *, discriminator: str | None) -> DetectionEvent:
    feature_summary = {} if discriminator is None else {"report_window_discriminator": discriminator}
    return DetectionEvent(
        id=detection_id,
        timestamp_ns=WINDOW_START_NS + 1,
        position_m=(0.0, 0.0, 0.0),
        confidence=0.8,
        gdop=1.2,
        reference_sensor="node-a:ch0",
        label="American Robin",
        label_category="bird",
        label_confidence=0.8,
        report_window_start_ns=WINDOW_START_NS,
        report_window_end_ns=WINDOW_END_NS,
        feature_summary=feature_summary,
    )


async def _index_sql(db_path: Path) -> str:
    async with aiosqlite.connect(db_path) as db:
        row = await (
            await db.execute("SELECT sql FROM sqlite_master WHERE name = ?", (REPORTING_WINDOW_UNIQUE_INDEX_NAME,))
        ).fetchone()
    return str(row[0])


async def test_rows_without_a_discriminator_keep_one_canonical_row_per_window(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "idx.db")
    await storage.initialize()
    try:
        await storage.insert_detection(_detection("det-1", discriminator=None), None, None)
        with pytest.raises(aiosqlite.IntegrityError, match=REPORTING_WINDOW_UNIQUE_INDEX_NAME):
            await storage.insert_detection(_detection("det-2", discriminator=None), None, None)
    finally:
        await storage.close()


async def test_distinct_discriminators_store_one_row_each_and_a_repeat_collides(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "idx.db")
    await storage.initialize()
    try:
        await storage.insert_detection(_detection("det-1", discriminator=None), None, None)
        await storage.insert_detection(_detection("det-a", discriminator="window#0"), None, None)
        await storage.insert_detection(_detection("det-b", discriminator="window#1"), None, None)
        with pytest.raises(aiosqlite.IntegrityError, match=REPORTING_WINDOW_UNIQUE_INDEX_NAME):
            await storage.insert_detection(_detection("det-c", discriminator="window#1"), None, None)
        assert len(await storage.list_detections(limit=10)) == 3
    finally:
        await storage.close()


async def test_old_index_shape_is_rebuilt_once_and_reinitialising_is_a_no_op(tmp_path: Path) -> None:
    db_path = tmp_path / "idx.db"
    storage = Storage(db_path)
    await storage.initialize()
    await storage.close()
    with sqlite3.connect(db_path) as connection:
        connection.execute(f"DROP INDEX {REPORTING_WINDOW_UNIQUE_INDEX_NAME}")
        connection.execute(OLD_INDEX_SQL)
    assert REPORT_WINDOW_DISCRIMINATOR_JSON_PATH not in await _index_sql(db_path)

    for _ in range(2):
        storage = Storage(db_path)
        await storage.initialize()
        await storage.close()
        assert REPORT_WINDOW_DISCRIMINATOR_JSON_PATH in await _index_sql(db_path)
