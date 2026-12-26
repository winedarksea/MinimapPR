"""``GET /api/v1/analytics/detections``: periods, pages and totals while calls arrive."""

from __future__ import annotations

import base64
import json
import random
import time
from dataclasses import replace

import pytest

from minimappr.storage.detection_paging import DetectionPageCursor, UnusablePageCursor
from minimappr.storage.storage_limits import StorageLimits
from tests.analytics_route_test_helpers import (
    MINUTE_NS,
    NOW_NS,
    all_pages,
    analysis_client,
    answer_of,
    ids_of,
    review_call,
    store_call,
)


@pytest.fixture
async def served(monkeypatch, tmp_path):
    async with analysis_client(monkeypatch, tmp_path) as client_and_storage:
        yield client_and_storage


async def test_pages_hold_each_call_once_newest_first_also_at_one_instant(served) -> None:
    client, storage = served
    stored = [await store_call(storage, minutes_ago=1 + index // 4) for index in range(23)]
    pages = await all_pages(client, limit=5)
    assert [len(page["detections"]) for page in pages] == [5, 5, 5, 5, 3]
    assert {page["total"] for page in pages} == {23}
    listed = [(-call["timestamp_ns"], call["id"]) for page in pages for call in page["detections"]]
    assert sorted(ids_of(pages)) == sorted(stored)
    assert [heard for heard, _ in listed] == sorted(heard for heard, _ in listed)
    exact = await all_pages(client, limit=23)
    assert (len(exact), exact[0]["total"]) == (1, 23)
    empty = await answer_of(client, "detections", label="Nobody")
    assert (empty["total"], empty["detections"], empty["next_cursor"]) == (0, [], None)


async def test_calls_that_arrive_during_paging_change_neither_pages_nor_total(served, monkeypatch) -> None:
    client, storage = served
    stored = {await store_call(storage, minutes_ago=index) for index in range(1, 11)}
    # Heard just inside the period that ended at the first page's "now".
    oldest = await store_call(storage, minutes_ago=30 * 24 * 60)
    pages = [await answer_of(client, "detections", limit=3)]
    while pages[-1]["next_cursor"]:
        await store_call(storage, minutes_ago=0.5)
        await store_call(storage, minutes_ago=8.5)  # A late report of an older sound.
        later = NOW_NS + len(pages) * 60 * MINUTE_NS
        monkeypatch.setattr(time, "time_ns", lambda later=later: later)
        pages.append(await answer_of(client, "detections", limit=3, cursor=pages[-1]["next_cursor"]))
    assert {page["total"] for page in pages} == {11}
    assert len(ids_of(pages)) == 11
    assert set(ids_of(pages)) == stored | {oldest}


async def test_the_total_follows_calls_deleted_moved_or_rejected_during_paging(served) -> None:
    client, storage = served
    stored = [await store_call(storage, minutes_ago=index) for index in range(1, 11)]
    first = await answer_of(client, "detections", limit=4)
    db = storage._require_db()
    await db.execute("DELETE FROM detections WHERE id = ?", (stored[5],))
    await db.execute("UPDATE detections SET timestamp_ns = ? WHERE id = ?", (NOW_NS - 1, stored[6]))
    await db.commit()
    await review_call(storage, stored[7], "rejected")
    await review_call(storage, stored[0], "rejected")  # Already sent; it stays counted.
    second = await answer_of(client, "detections", limit=4, cursor=first["next_cursor"])
    assert (first["total"], second["total"], second["next_cursor"]) == (10, 7, None)
    assert len(set(ids_of([first, second]))) == 7


async def _move_call(storage, detection_id: str, *, minutes_ago: float) -> None:
    """As a later report of the same call does, which corrects the time it was heard."""
    db = storage._require_db()
    heard_ns = NOW_NS - round(minutes_ago * MINUTE_NS)
    await db.execute("UPDATE detections SET timestamp_ns = ? WHERE id = ?", (heard_ns, detection_id))
    await db.commit()


async def test_a_listed_call_whose_time_changes_is_not_listed_or_counted_again(served) -> None:
    client, storage = served
    stored = [await store_call(storage, minutes_ago=index) for index in range(1, 11)]
    pages = [await answer_of(client, "detections", limit=4)]
    await _move_call(storage, stored[1], minutes_ago=7.5)  # Listed on the first page.
    await _move_call(storage, stored[5], minutes_ago=6.5)  # Not listed yet: still to come, once.
    while pages[-1]["next_cursor"]:
        pages.append(await answer_of(client, "detections", limit=4, cursor=pages[-1]["next_cursor"]))
    assert sorted(ids_of(pages)) == sorted(stored)
    assert {page["total"] for page in pages} == {10}


async def test_an_unsent_call_that_becomes_older_is_still_to_come(served) -> None:
    client, storage = served
    stored = [await store_call(storage, minutes_ago=index) for index in range(1, 9)]
    pages = [await answer_of(client, "detections", limit=2)]
    await _move_call(storage, stored[2], minutes_ago=10)  # The next one, now the last.
    while pages[-1]["next_cursor"]:
        pages.append(await answer_of(client, "detections", limit=2, cursor=pages[-1]["next_cursor"]))
    assert ids_of(pages) == [*stored[:2], *stored[3:], stored[2]]
    assert {page["total"] for page in pages} == {8}


@pytest.mark.parametrize("seed", range(12))
async def test_pages_equal_a_model_while_calls_move_arrive_and_go(served, seed) -> None:
    client, storage = served
    chance = random.Random(seed)
    db = storage._require_db()
    age = {}
    for _ in range(14):
        minutes_ago = chance.randint(1, 12)  # Several at one instant.
        age[await store_call(storage, minutes_ago=minutes_ago)] = minutes_ago
    sent: list[str] = []
    cursor = {}
    place = lambda call: (-age[call], call)  # noqa: E731
    last_place = None
    while True:
        page = await answer_of(client, "detections", limit=2, **cursor)
        below = [call for call in age if call not in sent and (last_place is None or place(call) < last_place)]
        expected = sorted(below, key=place, reverse=True)
        assert [call["id"] for call in page["detections"]] == expected[:2]
        assert page["total"] == len(sent) + len(expected)
        sent += expected[:2]
        if page["next_cursor"] is None:
            break
        last_place = place(expected[1])
        cursor = {"cursor": page["next_cursor"]}
        for _ in range(chance.randint(0, 6)):
            call = chance.choice(sorted(age))
            action = chance.random()
            if action < 0.8:
                age[call] = chance.randint(1, 12)
                await _move_call(storage, call, minutes_ago=age[call])
            elif action < 0.9:
                await store_call(storage, minutes_ago=chance.randint(1, 12))  # In no page.
            else:
                await db.execute("DELETE FROM detections WHERE id = ?", (call,))
                await db.commit()
                del age[call]


async def test_a_call_stored_after_the_first_page_in_a_freed_row_is_left_out(served) -> None:
    client, storage = served
    stored = [await store_call(storage, minutes_ago=index) for index in range(1, 11)]
    first = await answer_of(client, "detections", limit=4)
    db = storage._require_db()
    # SQLite gives the row number of the newest row again once that row is deleted.
    await db.execute("DELETE FROM detections WHERE id = ?", (stored[-1],))
    await db.commit()
    await store_call(storage, minutes_ago=8.5)
    second = await answer_of(client, "detections", limit=20, cursor=first["next_cursor"])
    assert ids_of([first, second]) == stored[:-1]
    assert second["total"] == 9


async def test_a_cursor_older_than_the_kept_changes_is_refused_not_answered_wrongly(served) -> None:
    client, storage = served
    for index in range(1, 7):
        await store_call(storage, minutes_ago=index)
    cursor = (await answer_of(client, "detections", limit=2))["next_cursor"]
    db = storage._require_db()
    await db.execute("DELETE FROM detection_list_changes")
    await db.execute("INSERT INTO detection_list_changes (sequence, detection_id) VALUES (900, 'much later')")
    await db.commit()
    answer = await client.get("/api/v1/analytics/detections", params={"limit": 2, "cursor": cursor})
    assert answer.status_code == 400, answer.text
    assert "start again" in answer.json()["detail"]


async def test_a_list_that_too_many_calls_crossed_is_begun_again(served, monkeypatch) -> None:
    client, storage = served
    monkeypatch.setattr(storage, "_limits", StorageLimits(calls_named_in_a_page_cursor=1))
    stored = [await store_call(storage, minutes_ago=index) for index in range(1, 7)]
    cursor = (await answer_of(client, "detections", limit=2))["next_cursor"]
    await _move_call(storage, stored[0], minutes_ago=9)
    second = await answer_of(client, "detections", limit=2, cursor=cursor)
    assert ids_of([second]) == stored[2:4]
    await _move_call(storage, stored[1], minutes_ago=9)
    answer = await client.get("/api/v1/analytics/detections", params={"limit": 2, "cursor": second["next_cursor"]})
    assert answer.status_code == 400 and "start again" in answer.json()["detail"]


async def test_a_cursor_forgets_a_moved_call_once_the_list_has_passed_it(served, monkeypatch) -> None:
    client, storage = served
    monkeypatch.setattr(storage, "_limits", StorageLimits(calls_named_in_a_page_cursor=1))
    stored = [await store_call(storage, minutes_ago=index) for index in range(1, 13)]
    pages = [await answer_of(client, "detections", limit=2)]
    # Each page a call already sent moves just past the place of the list: twelve in all, one named at a time.
    while pages[-1]["next_cursor"] is not None:
        sent = pages[-1]["detections"][0]["id"]
        last_heard_minutes_ago = (NOW_NS - pages[-1]["detections"][-1]["timestamp_ns"]) / MINUTE_NS
        await _move_call(storage, sent, minutes_ago=last_heard_minutes_ago + 0.5)
        pages.append(await answer_of(client, "detections", limit=2, cursor=pages[-1]["next_cursor"]))
    assert ids_of(pages) == stored
    assert {page["total"] for page in pages} == {12}


async def test_a_cursor_that_names_more_calls_than_allowed_is_refused(served) -> None:
    client, storage = served
    for minutes_ago in (1, 2):
        await store_call(storage, minutes_ago=minutes_ago)
    cursor = DetectionPageCursor.decode((await answer_of(client, "detections", limit=1))["next_cursor"])
    forged = replace(cursor, sent_but_now_older=tuple(map(str, range(StorageLimits().calls_named_in_a_page_cursor + 1))))
    answer = await client.get("/api/v1/analytics/detections", params={"limit": 1, "cursor": forged.encode()})
    assert answer.status_code == 400 and "start again" in answer.json()["detail"]


async def test_a_period_takes_its_start_and_leaves_its_end_out(served) -> None:
    client, storage = served
    on_start = await store_call(storage, minutes_ago=90)  # 17:00 UTC, 11:00 in Chicago
    await store_call(storage, minutes_ago=30)  # 18:00 UTC
    for start, end in (
        ("2026-12-20T17:00:00Z", "2026-12-20T18:00:00+00:00"),
        ("2026-12-20T11:00:00-06:00", "2026-12-20T12:00:00-06:00"),
        ("2026-12-20T11:00", "2026-12-20T12:00"),
    ):
        listed = await answer_of(client, "detections", start=start, end=end, tz="America/Chicago")
        assert [call["id"] for call in listed["detections"]] == [on_start], start
        assert (listed["start_ns"], listed["end_ns"]) == (NOW_NS - 90 * MINUTE_NS, NOW_NS - 30 * MINUTE_NS)
    assert (await answer_of(client, "detections", start="2026-12-20T17:00:00Z"))["total"] == 2


async def test_a_listed_call_has_the_shape_of_the_live_list(served) -> None:
    client, storage = served
    await store_call(storage)
    (listed,) = (await answer_of(client, "detections"))["detections"]
    (live,) = (await client.get("/api/v1/detections")).json()
    assert listed == live


@pytest.mark.parametrize(
    "params",
    [
        {"end": "2026-12-20T18:00:00Z"}, {"start": "x"}, {"start": "2026-12-20T18:00:00 06:00"}, {"window": ""},
        {"start": "2026-12-20T18:00:00Z", "window": "7d"}, {"start": "2026-12-20T18:00:00Z", "end": "2026-12-20T18:00:00Z"},
        {"start": "1900-01-01"}, {"start": "0001-01-01T00:00:00+14:00"}, {"start": "2026-01-01", "end": "9999-12-31T23:59:59-14:00"},
        {"tz": "Mars/Olympus"}, {"cursor": ""}, {"cursor": "nonsense"}, {"cursor": "é"}, {"cursor": "W10"},
    ],
)
async def test_an_unusable_period_zone_or_cursor_is_refused(served, params) -> None:
    client, _ = served
    answer = await client.get("/api/v1/analytics/detections", params=params)
    assert answer.status_code == 400, answer.text
    assert answer.json()["detail"]


@pytest.mark.parametrize(
    "changed",
    [{"label": "Song Sparrow"}, {"basis": "model"}, {"classifier": "birdnet"}, {"window": "7d"}, {"start": "2026-12-20T00:00:00Z"}],
)
async def test_a_cursor_works_only_with_its_own_filters(served, changed) -> None:
    client, storage = served
    for minutes_ago in (1, 2, 3):
        await store_call(storage, minutes_ago=minutes_ago)
    cursor = (await answer_of(client, "detections", limit=1))["next_cursor"]
    answer = await client.get("/api/v1/analytics/detections", params={"cursor": cursor, **changed})
    assert answer.status_code == 400, answer.text
    assert "start again" in answer.json()["detail"]


@pytest.mark.parametrize("limit", ["0", "-1", "100000"])
async def test_the_page_size_is_bounded(served, limit) -> None:
    client, _ = served
    assert (await client.get("/api/v1/analytics/detections", params={"limit": limit})).status_code == 422


def test_a_cursor_survives_its_address_and_a_forged_one_is_refused() -> None:
    cursor = DetectionPageCursor(1, 2, 3, 4, 5, 6, "id/é?&", "abc", ("x",), ("y", "z"))
    assert DetectionPageCursor.decode(cursor.encode()) == cursor
    good = [1, 2, 3, 4, 5, 6, "a", "b", [], []]
    forged = [
        good[:-1], [True, *good[1:]], [-1, *good[1:]], [2**63, *good[1:]], [*good[:-1], [7]], {}, 7,
    ]
    for values in forged:
        with pytest.raises(UnusablePageCursor):
            DetectionPageCursor.decode(base64.urlsafe_b64encode(json.dumps(values).encode()).decode())
