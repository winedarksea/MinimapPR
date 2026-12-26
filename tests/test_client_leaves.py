"""A client that goes away ends its Analysis or Review request, over real sockets."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

import httpx
import pytest
import uvicorn

from minimappr.main import app
from minimappr.storage import label_summary_queries
from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.review_queue_scope import ReviewQueueScope
from tests.analytics_route_test_helpers import analysis_client, store_call

ENDLESS_SQL = "(WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n)"
MORE_CLIENTS_THAN_CONNECTIONS = 8
DEADLINE_S = 5.0


@pytest.fixture
async def served(monkeypatch, tmp_path):
    async with analysis_client(monkeypatch, tmp_path) as client_and_storage:
        yield client_and_storage


@contextlib.asynccontextmanager
async def _listening(served_app, **config) -> AsyncIterator[tuple[uvicorn.Server, asyncio.Task, int]]:
    options = {"lifespan": "off", "log_level": "warning", **config}
    server = uvicorn.Server(uvicorn.Config(served_app, host="127.0.0.1", port=0, **options))
    serving = asyncio.create_task(server.serve())
    async with asyncio.timeout(DEADLINE_S):
        while not server.started:
            await asyncio.sleep(0.01)
    try:
        yield server, serving, server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = server.force_exit = True
        await serving


async def _ask(port: int, path: str) -> asyncio.StreamWriter:
    _, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"GET {path} HTTP/1.1\r\nHost: test\r\n\r\n".encode())
    await writer.drain()
    return writer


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
    async with _listening(app) as (_, _, port):
        with monkeypatch.context() as endless:
            endless.setattr(AnalyticsDetectionFilter, "where", lambda _filter: (f"timestamp_ns >= 0 AND {ENDLESS_SQL} > 0", ()))
            endless.setattr(ReviewQueueScope, "conditions", lambda _scope: {"endless": (f"{ENDLESS_SQL} > 0", ())})
            endless.setattr(label_summary_queries, "CLASSIFIER_SQL", ENDLESS_SQL)
            clients = [await _ask(port, path) for _ in range(MORE_CLIENTS_THAN_CONNECTIONS)]
            await asyncio.sleep(0.3)
        for client in clients:
            client.close()
        # Heavy, so it needs one of the connections the others held.
        classifiers = await asyncio.wait_for(storage.list_classifiers(), DEADLINE_S)
    assert classifiers == [{"name": "yamnet", "count": 1}]


async def test_a_client_that_waits_gets_its_answer_and_its_error(served) -> None:
    client, storage = served
    await store_call(storage)
    async with _listening(app) as (_, _, port):
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as over_sockets:
            for _ in range(3):  # Over one kept-alive connection.
                assert (await over_sockets.get("/api/v1/analytics/heatmap")).json()["located_calls"] == 1
                assert (await over_sockets.get("/api/v1/analytics/heatmap", params={"basis": "x"})).status_code == 422
                assert (await over_sockets.get("/api/v1/analytics/detections", params={"cursor": "x"})).status_code == 400


async def test_a_request_that_does_not_end_delays_the_shutdown_only_up_to_the_limit() -> None:
    ended = []

    async def slow_app(scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await receive()
            await send({"type": "lifespan.startup.complete"})
            await receive()
            await asyncio.sleep(1.5)  # Longer than the limit, which must not apply to it.
            ended.append("lifespan")
            await send({"type": "lifespan.shutdown.complete"})
            return
        try:
            await asyncio.sleep(60)
        finally:
            ended.append("request")

    async with _listening(slow_app, lifespan="on", timeout_graceful_shutdown=1) as (server, serving, port):
        client = await _ask(port, "/")
        await asyncio.sleep(0.1)
        server.should_exit = True
        await asyncio.wait_for(asyncio.shield(serving), DEADLINE_S)
        client.close()
    assert ended == ["request", "lifespan"]
