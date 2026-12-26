"""What the alert and analytics routes answer, where no other test asks over HTTP."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from minimappr.config import Settings
from minimappr.main import app
from minimappr.models import DetectionEvent
from minimappr.storage.db import Storage
from tests.effector_test_helpers import insert_alert, stored_alert

MOVED_ROUTES = (
    ("GET", "/api/v1/alerts"),
    ("PATCH", "/api/v1/alerts/a1?status=acknowledged"),
    ("GET", "/api/v1/labels"),
    ("GET", "/api/v1/analytics/daily"),
    ("GET", "/api/v1/analytics/labels"),
    ("GET", "/api/v1/analytics/labels/Coyote"),
    ("GET", "/api/v1/analytics/classifiers"),
    ("GET", "/api/v1/analytics/heatmap"),
    ("GET", "/api/v1/analytics/detections"),
)


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[Storage]:
    opened = Storage(tmp_path / "routes.db")
    await opened.initialize()
    yield opened
    await opened.close()


@pytest.fixture
async def client(storage: Storage, monkeypatch, tmp_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "routes.db"))
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", "combined")
    monkeypatch.setattr(app.state, "storage", storage, raising=False)
    monkeypatch.setattr(app.state, "settings", Settings.from_env(), raising=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as opened:
        yield opened


async def store_heard_call(storage: Storage, detection_id: str, **feature_summary: object) -> None:
    await storage.insert_detection(
        DetectionEvent(
            id=detection_id, timestamp_ns=time.time_ns(), position_m=(0.0, 0.0, 0.0), confidence=0.9, gdop=1.0,
            label="Coyote", label_confidence=0.9, reference_sensor="mic-1:ch0", feature_summary=feature_summary,
        ),
        snippet_path=None,
        snippet_expires_ns=None,
    )


async def test_an_alert_is_listed_and_its_status_and_reason_are_saved(client, storage) -> None:
    await insert_alert(storage, "a1")
    (listed,) = (await client.get("/api/v1/alerts")).json()
    assert (listed["id"], listed["status"], listed["payload"]) == ("a1", "sent", {"action_type": "cue"})

    changed = await client.patch("/api/v1/alerts/a1", params={"status": "dismissed", "reason": "a dog"})

    assert (changed.status_code, changed.json()) == (200, {"ok": True, "alert_id": "a1", "status": "dismissed"})
    saved = await stored_alert(storage, "a1")
    assert saved["status"] == "dismissed"
    assert saved["payload"] == {"action_type": "cue", "operator_reason": "a dog"}


async def test_a_missing_alert_or_unknown_status_is_refused(client, storage) -> None:
    await insert_alert(storage, "a1")
    assert (await client.patch("/api/v1/alerts/gone", params={"status": "sent"})).status_code == 404
    assert (await client.patch("/api/v1/alerts/a1", params={"status": "nonsense"})).status_code == 422
    assert (await stored_alert(storage, "a1"))["status"] == "sent"


async def test_classifiers_are_counted_and_filter_the_label_counts(client, storage) -> None:
    await store_heard_call(storage, "d1", winner_member="birdnet")
    await store_heard_call(storage, "d2", winner_member="birdnet")
    await store_heard_call(storage, "d3")  # An older row names no classifier.

    classifiers = (await client.get("/api/v1/analytics/classifiers")).json()["classifiers"]
    assert classifiers == [{"name": "birdnet", "count": 2}, {"name": "yamnet", "count": 1}]
    filtered = (await client.get("/api/v1/analytics/labels", params={"classifier": "birdnet"})).json()["labels"]
    assert [(row["label"], row["count"]) for row in filtered] == [("Coyote", 2)]


@pytest.mark.parametrize("route", ["labels", "labels/Coyote", "heatmap"])
@pytest.mark.parametrize("window", ["", "7q", "xd"])
async def test_an_unreadable_window_is_refused(client, route: str, window: str) -> None:
    assert (await client.get(f"/api/v1/analytics/{route}", params={"window": window})).status_code == 400


async def test_the_ingest_process_serves_none_of_these_routes(client, monkeypatch) -> None:
    for method, url in MOVED_ROUTES:
        if method == "GET":
            assert (await client.request(method, url)).status_code == 200, url
    monkeypatch.setattr(app.state.settings, "process_role", "ingest")
    for method, url in MOVED_ROUTES:
        refused = await client.request(method, url)
        assert refused.status_code == 404, url
        assert refused.json() == {"detail": "Endpoint is not served by the ingest process"}, url
