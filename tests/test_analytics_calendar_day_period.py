"""A calendar day chosen on the Daily page, on the other counting routes: all count the same calls."""

from __future__ import annotations

from datetime import datetime

import pytest

from tests.analytics_route_test_helpers import MINUTE_NS, NOW_NS, all_pages, analysis_client, answer_of, ids_of, store_call

ROBIN = "American Robin"
ROUTES = ("labels", f"labels/{ROBIN}", "heatmap", "detections")


@pytest.fixture
async def served(monkeypatch, tmp_path):
    async with analysis_client(monkeypatch, tmp_path) as client_and_storage:
        yield client_and_storage


def _minutes_ago(instant: str) -> float:
    return (NOW_NS / 1e9 - datetime.fromisoformat(instant).timestamp()) * 1e9 / MINUTE_NS


@pytest.mark.parametrize(
    ("zone", "day", "next_day", "inside", "outside"),
    [
        (
            "America/Chicago", "2026-11-01", "2026-11-02",
            ["2026-11-01T00:00:00-05:00", "2026-11-01T01:30:00-05:00", "2026-11-01T01:30:00-06:00", "2026-11-01T23:59:00-06:00"],
            ["2026-10-31T23:59:00-05:00", "2026-11-02T00:00:00-06:00"],
        ),
        (
            "Asia/Kolkata", "2026-12-02", "2026-12-03",
            ["2026-12-02T00:00:00+05:30", "2026-12-02T23:59:00+05:30"],
            ["2026-12-01T23:59:00+05:30", "2026-12-03T00:00:00+05:30"],
        ),
    ],
)
async def test_every_route_counts_the_same_calls_of_a_day(served, zone, day, next_day, inside, outside) -> None:
    client, storage = served
    heard_that_day = [await store_call(storage, ROBIN, minutes_ago=_minutes_ago(instant)) for instant in inside]
    for instant in outside:
        await store_call(storage, ROBIN, minutes_ago=_minutes_ago(instant))
    period = {"start": day, "end": next_day, "tz": zone}

    daily = await answer_of(client, "daily", date=day, tz=zone)
    labels = await answer_of(client, "labels", **period)
    detail = await answer_of(client, f"labels/{ROBIN}", **period)
    heatmap = await answer_of(client, "heatmap", label=ROBIN, **period)
    pages = await all_pages(client, label=ROBIN, **period)

    assert daily["total"] == len(inside)
    assert (labels["total"], detail["total"], heatmap["located_calls"], pages[0]["total"]) == (len(inside),) * 4
    assert sorted(ids_of(pages)) == sorted(heard_that_day)
    # Each cell opens its own calls, also the two at 01:00.
    edges = [*daily["bucket_starts"], daily["end"]]
    for index, count in enumerate(daily["counts"][0]):
        listed = await answer_of(client, "detections", label=ROBIN, start=edges[index], end=edges[index + 1], tz=zone)
        assert listed["total"] == count, edges[index]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "params",
    [
        {"end": "2026-12-02"}, {"start": "x"}, {"start": "2026-12-02", "window": "7d"},
        {"start": "2026-12-02", "end": "2026-12-02"}, {"tz": "Mars/Olympus"},
    ],
)
async def test_every_route_refuses_an_unusable_period(served, route, params) -> None:
    client, _ = served
    answer = await client.get(f"/api/v1/analytics/{route}", params=params)
    assert answer.status_code == 400, answer.text


async def test_the_answer_names_the_window_only_when_it_used_one(served) -> None:
    client, _ = served
    for route, default in (("labels", "30d"), (f"labels/{ROBIN}", "30d"), ("heatmap", "24h")):
        assert (await answer_of(client, route))["window"] == default
        assert (await answer_of(client, route, window="7d"))["window"] == "7d"
        assert (await answer_of(client, route, start="2026-12-02"))["window"] is None
