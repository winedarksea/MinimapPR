"""Hours, days and time zones of the Analysis routes, asked over HTTP."""

from __future__ import annotations

import time
import zoneinfo
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from minimappr.config import Settings
from minimappr.main import app
from minimappr.models import DetectionEvent
from minimappr.storage.db import Storage

NOW_NS = int(datetime(2026, 12, 20, 18, 30, tzinfo=timezone.utc).timestamp()) * 1_000_000_000
CHICAGO = "America/Chicago"


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[Storage]:
    opened = Storage(tmp_path / "hours.db")
    await opened.initialize()
    yield opened
    await opened.close()


@pytest.fixture
async def client(storage: Storage, monkeypatch, tmp_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "hours.db"))
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", "combined")
    monkeypatch.setattr(app.state, "storage", storage, raising=False)
    monkeypatch.setattr(app.state, "settings", Settings.from_env(), raising=False)
    monkeypatch.setattr(time, "time_ns", lambda: NOW_NS)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as opened:
        yield opened


def nanoseconds(iso: str) -> int:
    return round(datetime.fromisoformat(iso).timestamp()) * 1_000_000_000


async def hear(
    storage: Storage, heard: str, *, label: str = "American Robin", reported: str | None = None,
    winner: str | None = "birdnet",
) -> str:
    heard_ns = nanoseconds(heard)
    detection_id = f"{label}-{heard}-{winner}"
    await storage.insert_detection(
        DetectionEvent(
            id=detection_id, timestamp_ns=heard_ns, toa_ns=heard_ns, tor_ns=nanoseconds(reported or heard),
            position_m=(0.0, 0.0, 0.0), confidence=0.9, gdop=1.0, label=label, label_confidence=0.9,
            reference_sensor="mic-1:ch0", feature_summary={"winner_member": winner} if winner else {},
        ),
        snippet_path=None,
        snippet_expires_ns=None,
    )
    return detection_id


async def daily(client: httpx.AsyncClient, **params: Any) -> dict[str, Any]:
    answer = await client.get("/api/v1/analytics/daily", params=params)
    assert answer.status_code == 200, answer.text
    body = answer.json()
    for row in body["counts"]:
        assert len(row) == len(body["bucket_starts"])
    assert len(body["bucket_totals"]) == len(body["bucket_starts"]) == body["hours"]
    return body


async def label_detail(client: httpx.AsyncClient, label: str = "American%20Robin", **params: Any) -> dict[str, Any]:
    answer = await client.get(f"/api/v1/analytics/labels/{label}", params=params)
    assert answer.status_code == 200, answer.text
    return answer.json()


def counted_headings(body: dict[str, Any]) -> dict[str, int]:
    """Heading -> count, for the nonzero hours of all labels."""
    return {start: total for start, total in zip(body["bucket_starts"], body["bucket_totals"], strict=True) if total}


def utc_instants(body: dict[str, Any]) -> list[datetime]:
    return [datetime.fromisoformat(start).astimezone(timezone.utc) for start in body["bucket_starts"]]


@pytest.mark.parametrize(
    ("date", "bucket_count", "heading"),
    [
        ("2026-03-08", 23, "2026-03-08T09:00:00-05:00"),
        ("2026-11-01", 25, "2026-11-01T08:00:00-06:00"),
        ("2026-12-02", 24, "2026-12-02T08:00:00-06:00"),
    ],
)
async def test_a_call_is_under_its_local_hour_on_days_of_every_length(client, storage, date, bucket_count, heading):
    await hear(storage, f"{date}T14:17:00+00:00")
    body = await daily(client, date=date, tz=CHICAGO)
    assert body["hours"] == bucket_count
    assert counted_headings(body) == {heading: 1}
    assert body["tz"] == CHICAGO


async def test_the_repeated_hour_is_two_hours_told_apart_by_offset(client, storage):
    await hear(storage, "2026-11-01T01:20:00-05:00")
    await hear(storage, "2026-11-01T01:20:00-06:00")
    body = await daily(client, date="2026-11-01", tz=CHICAGO)
    assert counted_headings(body) == {"2026-11-01T01:00:00-05:00": 1, "2026-11-01T01:00:00-06:00": 1}
    assert body["label_totals"] == [2]


@pytest.mark.parametrize("end", ["2026-03-08T18:00:00+00:00", "2026-11-01T18:00:00+00:00", "2026-12-02T18:00:00+00:00"])
async def test_a_rolling_day_is_24_real_hours_headed_by_their_own_start(client, storage, end):
    last_hour = datetime.fromisoformat(end)
    for hours_ago in range(24):
        await hear(storage, (last_hour - timedelta(hours=hours_ago) + timedelta(minutes=17)).isoformat())
    body = await daily(client, end=end, hours=24, tz=CHICAGO)
    instants = utc_instants(body)
    assert instants == [last_hour - timedelta(hours=23 - index) for index in range(24)]
    assert body["bucket_totals"] == [1] * 24
    assert datetime.fromisoformat(body["end"]) == last_hour + timedelta(hours=1)
    for start in body["bucket_starts"]:
        own_offset = datetime.fromisoformat(start).astimezone(zoneinfo.ZoneInfo(CHICAGO)).isoformat()
        assert start == own_offset


@pytest.mark.parametrize(
    ("zone", "date", "bucket_count", "first_heading"),
    [
        # Midnight does not exist: the clock goes from 23:59 to 01:00.
        ("Asia/Beirut", "2026-03-29", 23, "2026-03-29T01:00:00+03:00"),
        ("America/Santiago", "2026-09-06", 23, "2026-09-06T01:00:00-03:00"),
        # 23:00 is repeated at the end of the day before the change.
        ("America/Santiago", "2026-04-04", 25, "2026-04-04T00:00:00-03:00"),
        ("America/Santiago", "2026-04-05", 24, "2026-04-05T00:00:00-04:00"),
        # Midnight is repeated.
        ("America/Havana", "2024-11-03", 25, "2024-11-03T00:00:00-04:00"),
        ("Asia/Kolkata", "2026-12-02", 24, "2026-12-02T00:00:00+05:30"),
    ],
)
async def test_days_begin_at_their_first_instant_in_any_zone(client, zone, date, bucket_count, first_heading):
    body = await daily(client, date=date, tz=zone)
    assert (body["hours"], body["bucket_starts"][0]) == (bucket_count, first_heading)
    gaps = {later - earlier for earlier, later in zip(utc_instants(body), utc_instants(body)[1:])}
    assert gaps == {timedelta(hours=1)}
    following = datetime.fromisoformat(date) + timedelta(days=1)
    next_day = await daily(client, date=following.date().isoformat(), tz=zone)
    assert body["end"] == next_day["bucket_starts"][0]


async def test_a_half_hour_change_keeps_every_heading_on_the_local_clock(client, storage):
    zone = "Australia/Lord_Howe"
    # 02:00 (+11:00) becomes 01:30 (+10:30), so 01:30 to 02:00 happens twice.
    await hear(storage, "2026-04-05T01:45:00+11:00")
    await hear(storage, "2026-04-05T01:45:00+10:30")
    await hear(storage, "2026-04-05T02:10:00+10:30")
    autumn = await daily(client, date="2026-04-05", tz=zone)
    assert counted_headings(autumn) == {
        "2026-04-05T01:00:00+11:00": 1, "2026-04-05T01:30:00+10:30": 1, "2026-04-05T02:00:00+10:30": 1,
    }
    # 02:00 (+10:30) becomes 02:30 (+11:00).
    await hear(storage, "2026-10-04T02:40:00+11:00")
    await hear(storage, "2026-10-04T03:05:00+11:00")
    spring = await daily(client, date="2026-10-04", tz=zone)
    assert counted_headings(spring) == {"2026-10-04T02:30:00+11:00": 1, "2026-10-04T03:00:00+11:00": 1}
    assert spring["bucket_starts"][-1] == "2026-10-04T23:00:00+11:00"
    rolling = await daily(client, end="2026-04-05T10:00:00+10:30", tz=zone)
    assert rolling["hours"] == 24


async def test_an_empty_day_still_has_its_own_number_of_hours(client):
    body = await daily(client, date="2026-11-01", tz=CHICAGO)
    assert (body["labels"], body["bucket_totals"]) == ([], [0] * 25)


async def test_a_call_counts_in_the_day_it_was_heard(client, storage):
    await hear(storage, "2026-12-02T23:59:00-06:00", reported="2026-12-03T00:01:00-06:00")
    heard_day = await daily(client, date="2026-12-02", tz=CHICAGO)
    assert counted_headings(heard_day) == {"2026-12-02T23:00:00-06:00": 1}
    assert (await daily(client, date="2026-12-03", tz=CHICAGO))["labels"] == []


async def test_label_histograms_use_the_requested_zone_on_both_sides_of_a_change(client, storage):
    await hear(storage, "2026-12-02T14:17:00+00:00")
    await hear(storage, "2026-07-01T03:30:00+00:00")  # Tuesday 30 June, 22:30 in Chicago.
    detail = await label_detail(client, window="365d", tz=CHICAGO)
    assert {hour: count for hour, count in enumerate(detail["hour_histogram"]) if count} == {8: 1, 22: 1}
    assert detail["dow_histogram"] == [0, 0, 1, 1, 0, 0, 0]
    assert {month + 1: count for month, count in enumerate(detail["month_histogram"]) if count} == {6: 1, 12: 1}
    assert (detail["tz"], detail["window"], detail["total"]) == (CHICAGO, "365d", 2)
    in_utc = await label_detail(client, window="365d")
    assert in_utc["tz"] == "UTC"
    assert in_utc["hour_histogram"][14] == in_utc["hour_histogram"][3] == 1


async def test_label_detail_counts_one_classifier_everywhere(client, storage):
    await hear(storage, "2026-12-18T14:17:00+00:00", winner="birdnet")
    await hear(storage, "2026-12-19T15:17:00+00:00", winner="birdnet")
    await hear(storage, "2026-12-19T16:17:00+00:00", winner="perch")
    await hear(storage, "2026-12-19T17:17:00+00:00", winner=None)  # An older row names no classifier.
    await hear(storage, "2026-12-01T14:17:00+00:00", winner="birdnet")
    for classifier, expected in {"birdnet": 2, "perch": 1, "yamnet": 1, "nobody": 0, None: 4}.items():
        params = {"window": "7d", "tz": CHICAGO, **({"classifier": classifier} if classifier else {})}
        detail = await label_detail(client, **params)
        histograms = [detail[f"{name}_histogram"] for name in ("hour", "dow", "month")]
        assert [detail["total"], len(detail["recent"]), *map(sum, histograms)] == [expected] * 5, classifier
        assert detail["classifier"] == classifier
    detail = await label_detail(client, window="7d", classifier="birdnet")
    assert (detail["first_seen_ns"], detail["last_seen_ns"]) == (
        nanoseconds("2026-12-18T14:17:00+00:00"), nanoseconds("2026-12-19T15:17:00+00:00"),
    )


@pytest.mark.parametrize("route", ["daily", "labels", "labels/Coyote", "heatmap", "detections"])
@pytest.mark.parametrize("zone", ["Mars/Olympus", "", "../../etc/passwd", "/etc/localtime", "America", "x" * 300, "A\0"])
async def test_an_unknown_zone_is_refused(client, route, zone):
    answer = await client.get(f"/api/v1/analytics/{route}", params={"tz": zone})
    assert answer.status_code == 400, answer.text
    assert "time zone" in answer.json()["detail"]


@pytest.mark.parametrize("route", ["labels", "labels/Coyote", "heatmap"])
@pytest.mark.parametrize("window", ["99999999y", "9" * 40, "0d", "-5d", "1_0d", "d"])
async def test_a_window_that_is_no_past_period_is_refused(client, route, window):
    assert (await client.get(f"/api/v1/analytics/{route}", params={"window": window})).status_code == 400


@pytest.mark.parametrize(
    "params",
    [
        {"date": "2026-02-30"}, {"date": "9999-12-31"}, {"date": "0001-01-01"}, {"date": "2500-01-01"}, {"date": "x"},
        {"date": "2011-12-30", "tz": "Pacific/Apia"},  # Samoa skipped this day.
        {"end": "9999-12-31T23:59:00Z"}, {"end": "0001-01-01T00:00:00Z"}, {"end": "2500-01-01T00:00:00Z"}, {"end": "x"},
    ],
)
async def test_a_time_that_cannot_be_asked_for_is_refused(client, params):
    assert (await client.get("/api/v1/analytics/daily", params=params)).status_code == 400


@pytest.mark.parametrize("label", ["A/B", "a/b/c", "St. Vincent Amazon", "100% sure", "%41", "what?", "Pájaro #1"])
async def test_a_label_with_any_character_has_a_history(client, storage, label):
    from urllib.parse import quote

    await hear(storage, "2026-12-19T15:17:00+00:00", label=label)
    detail = await label_detail(client, quote(label, safe=""), window="7d")
    assert (detail["label"], detail["total"]) == (label, 1)


@pytest.mark.parametrize("stored", ["null", "[1]", "{broken", "", "3", '{"winner_member": 7}', '{"winner_member": " "}', '{"winner_member": ""}'])
async def test_one_bad_feature_summary_does_not_hide_the_other_calls(client, storage, stored):
    bad_id = await hear(storage, "2026-12-19T15:17:00+00:00")
    await hear(storage, "2026-12-19T16:17:00+00:00")
    db = storage._require_db()
    await db.execute("UPDATE detections SET feature_summary_json = ? WHERE id = ?", (stored, bad_id))
    await db.commit()

    detail = await label_detail(client, window="7d")
    assert (detail["total"], len(detail["recent"])) == (2, 2)
    assert (await label_detail(client, window="7d", classifier="birdnet"))["total"] == 1
    for route in ("labels?window=7d", "heatmap?window=7d", "daily?end=2026-12-19T18:00:00Z"):
        answer = await client.get(f"/api/v1/analytics/{route}&classifier=birdnet")
        assert answer.status_code == 200, route
    counted = (await client.get("/api/v1/analytics/classifiers")).json()["classifiers"]
    assert {row["name"]: row["count"] for row in counted}["birdnet"] == 1
    # Every one that is offered can also be chosen.
    for row in counted:
        chosen = await client.get("/api/v1/analytics/detections", params={"window": "7d", "classifier": row["name"]})
        assert (chosen.json()["classifier"], chosen.json()["total"]) == (row["name"], row["count"])


async def test_old_summaries_with_bare_infinity_keep_their_classifier(client, storage):
    """``json.dumps`` once wrote ``Infinity``: not strict JSON, but SQLite and Python both read it."""
    detection_id = await hear(storage, "2026-12-19T15:17:00+00:00")
    db = storage._require_db()
    await db.execute(
        "UPDATE detections SET feature_summary_json = ? WHERE id = ?",
        ('{"gdop": Infinity, "x": NaN, "winner_member": "birdnet"}', detection_id),
    )
    await db.commit()
    answer = await client.get("/api/v1/analytics/labels?window=7d&classifier=birdnet")
    assert [row["count"] for row in answer.json()["labels"]] == [1]


async def test_zones_work_without_a_system_zone_database(client):
    zoneinfo.reset_tzpath(to=[])
    zoneinfo.ZoneInfo.clear_cache()
    try:
        assert (await daily(client, date="2026-11-01", tz=CHICAGO))["hours"] == 25
    finally:
        zoneinfo.reset_tzpath()
        zoneinfo.ZoneInfo.clear_cache()
