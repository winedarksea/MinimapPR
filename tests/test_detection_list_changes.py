"""The log of stored and moved calls that paging reads: bounded, and added to existing databases."""

from __future__ import annotations

from minimappr.storage import detection_list_changes
from minimappr.storage.db import Storage
from tests.analytics_route_test_helpers import NOW_NS, store_call


async def _logged(storage: Storage) -> list[tuple]:
    rows = await (
        await storage._require_db().execute("SELECT * FROM detection_list_changes ORDER BY sequence")
    ).fetchall()
    return [tuple(row) for row in rows]


async def test_only_new_calls_and_changed_times_are_logged(tmp_path) -> None:
    storage = Storage(tmp_path / "log.db")
    await storage.initialize()
    call = await store_call(storage, minutes_ago=0)
    db = storage._require_db()
    await db.execute("UPDATE detections SET timestamp_ns = timestamp_ns, label = 'Crow'")
    await db.execute("UPDATE detections SET timestamp_ns = timestamp_ns - 5")
    await db.commit()
    assert await _logged(storage) == [(1, call, None), (2, call, NOW_NS)]
    await storage.close()


async def test_the_log_keeps_a_bounded_number_of_changes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(detection_list_changes, "KEPT_CHANGES", 5)
    storage = Storage(tmp_path / "log.db")
    await storage.initialize()
    stored = [await store_call(storage) for _ in range(12)]
    assert [row[1] for row in await _logged(storage)] == stored[-5:]
    await storage.close()


async def test_an_existing_database_gets_the_log_and_another_limit_replaces_the_old_one(tmp_path, monkeypatch) -> None:
    storage = Storage(tmp_path / "log.db")
    await storage.initialize()
    db = storage._require_db()
    for name in ("detection_list_change_stored", "detection_list_change_moved"):
        await db.execute(f"DROP TRIGGER {name}")
    await db.execute("DROP TABLE detection_list_changes")
    await store_call(storage)
    await storage.close()
    monkeypatch.setattr(detection_list_changes, "KEPT_CHANGES", 2)
    await storage.initialize()
    stored = [await store_call(storage) for _ in range(4)]
    assert [row[1] for row in await _logged(storage)] == stored[-2:]
    await storage.close()
