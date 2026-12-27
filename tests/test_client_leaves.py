"""A client that goes away ends its Analysis or Review request, over real sockets."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from minimappr.main import app
from minimappr.storage import label_summary_queries
from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.review_queue_scope import ReviewQueueScope
from tests.analytics_route_test_helpers import analysis_client, store_call
from tests.uvicorn_in_loop import ask, listening_server

ENDLESS_SQL = "(WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n)"
MORE_CLIENTS_THAN_CONNECTIONS = 8
DEADLINE_S = 5.0


@pytest.fixture
async def served(monkeypatch, tmp_path):
    async with analysis_client(monkeypatch, tmp_path) as client_and_storage:
        yield client_and_storage


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/analytics/heatmap",
        "/api/v1/analytics/daily",
        "/api/v1/analytics/labels",
        "/api/v1/analytics/labels/Killdeer",
        "/api/v1/analytics/classifiers",
        "/api/v1/analytics/detections",
        "/api/v1/review/queue",
        "/api/v1/review/queue/calls/{call}",
    ],
)
async def test_the_read_of_a_client_that_left_ends_and_frees_its_connection(served, monkeypatch, path) -> None:
    _, storage = served
    path = path.format(call=await store_call(storage, "Killdeer"))
    async with listening_server(app) as (_, _, port):
        with monkeypatch.context() as endless:
            endless.setattr(AnalyticsDetectionFilter, "where", lambda _filter: (f"timestamp_ns >= 0 AND {ENDLESS_SQL} > 0", ()))
            endless.setattr(ReviewQueueScope, "conditions", lambda _scope: {"endless": (f"{ENDLESS_SQL} > 0", ())})
            endless.setattr(label_summary_queries, "CLASSIFIER_SQL", ENDLESS_SQL)
            clients = [await ask(port, path) for _ in range(MORE_CLIENTS_THAN_CONNECTIONS)]
            await asyncio.sleep(0.3)
        for client in clients:
            client.close()
        # Heavy, so it needs one of the connections the others held.
        classifiers = await asyncio.wait_for(storage.list_classifiers(), DEADLINE_S)
    assert classifiers == [{"name": "yamnet", "count": 1}]


async def test_a_client_that_waits_gets_its_answer_and_its_error(served) -> None:
    client, storage = served
    await store_call(storage)
    async with listening_server(app) as (_, _, port):
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as over_sockets:
            for _ in range(3):  # Over one kept-alive connection.
                assert (await over_sockets.get("/api/v1/analytics/heatmap")).json()["located_calls"] == 1
                assert (await over_sockets.get("/api/v1/analytics/heatmap", params={"basis": "x"})).status_code == 422
                assert (await over_sockets.get("/api/v1/analytics/detections", params={"cursor": "x"})).status_code == 400
