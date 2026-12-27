"""SIGTERM: reads end at once, writes finish, a stalled upload is given up, cameras are let go first."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator

import pytest
from fastapi import APIRouter, FastAPI, Request

from minimappr import __main__ as minimappr_cli
from minimappr import main
from minimappr.api.client_disconnect import EndsWithItsClientRoute
from minimappr.config import Settings
from minimappr.core.effectors.reolink_http import PtzDirection
from minimappr.core.server_stopping import SERVER_STOPPING_STATE_KEY, ServerStopping
from tests.effector_test_helpers import motor_operations, reolink_camera_manager
from tests.uvicorn_in_loop import ask, listening_server

UPLOAD_WAIT_S = 1
WRITE_S = 2.5


@pytest.fixture
def server_options(monkeypatch) -> dict:
    """What ``python -m minimappr`` hands to uvicorn."""
    options: dict = {}
    monkeypatch.setenv("MINIMAPPR_SHUTDOWN_UPLOAD_WAIT_SECONDS", str(UPLOAD_WAIT_S))
    monkeypatch.setattr(minimappr_cli.uvicorn, "run", lambda _app, **given: options.update(given))
    minimappr_cli._serve(Settings.from_env(), host="", port=0)
    return {name: value for name, value in options.items() if name not in {"host", "port"}}


async def _nothing() -> None:
    pass


class Scene:
    """An app with a slow read and a slow write, which notes when each thing ended."""

    def __init__(self) -> None:
        self.ends: dict[str, float] = {}
        self.stopped_at = 0.0
        self.before_requests_end = _nothing
        reads = APIRouter(route_class=EndsWithItsClientRoute)

        @reads.get("/read")
        async def read() -> None:
            with self._noting("read"):
                await asyncio.sleep(60)

        @contextlib.asynccontextmanager
        async def lifespan(_app: FastAPI) -> AsyncIterator[dict]:
            stopping = ServerStopping()
            stopping.do_first(self.before_requests_end)
            yield {SERVER_STOPPING_STATE_KEY: stopping}
            with self._noting("lifespan"):
                await asyncio.sleep(0.1)

        self.app = FastAPI(lifespan=lifespan)
        self.app.include_router(reads)

        @self.app.patch("/write")
        async def write(request: Request) -> str:
            await request.body()
            await asyncio.sleep(WRITE_S)
            self.ends["write"] = time.monotonic() - self.stopped_at
            return "stored"

    @contextlib.contextmanager
    def _noting(self, what: str):
        try:
            yield
        finally:
            self.ends[what] = time.monotonic() - self.stopped_at

    async def stop(self, server, serving) -> None:
        self.stopped_at = time.monotonic()
        server.should_exit = True
        await asyncio.wait_for(asyncio.shield(serving), 10)


async def _patch(
    port: int, *, announced: int, sent: bytes, path: str = "/write"
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"PATCH {path} HTTP/1.1\r\nHost: test\r\nContent-Length: {announced}\r\n\r\n".encode() + sent)
    await writer.drain()
    return reader, writer


async def test_reads_end_at_once_and_a_write_finishes_and_is_answered(server_options) -> None:
    scene = Scene()
    async with listening_server(scene.app, **{**server_options, "lifespan": "on"}) as (server, serving, port):
        reading = await ask(port, "/read")
        answer, writing = await _patch(port, announced=2, sent=b"{}")
        await asyncio.sleep(0.2)
        await scene.stop(server, serving)
        assert (await answer.read()).endswith(b'"stored"')
        reading.close()
        writing.close()
    assert scene.ends["read"] < 0.5
    assert UPLOAD_WAIT_S < scene.ends["write"] < scene.ends["lifespan"]


async def test_an_upload_that_does_not_go_on_is_given_up_before_its_handler_writes(server_options) -> None:
    scene = Scene()
    async with listening_server(scene.app, **{**server_options, "lifespan": "on"}) as (server, serving, port):
        _, uploading = await _patch(port, announced=1000, sent=b"{")
        await asyncio.sleep(0.2)
        await scene.stop(server, serving)
        uploading.close()
    assert UPLOAD_WAIT_S - 0.1 < scene.ends["lifespan"] < UPLOAD_WAIT_S + 1
    assert "write" not in scene.ends


@pytest.mark.parametrize("role", ["combined", "api"])
async def test_the_cameras_are_let_go_before_open_requests_end(server_options, monkeypatch, tmp_path, role) -> None:
    for name, value in {
        "PROCESS_ROLE": role, "DB_PATH": tmp_path / "server.db", "INGEST_BACKEND": "python",
        "INGEST_SIDECAR_ENABLED": "false", "FEDERATION_ENABLED": "false",
    }.items():
        monkeypatch.setenv(f"MINIMAPPR_{name}", str(value))
    stops = []
    stop_cameras = main.EffectorManager.stop

    async def noted_stop(manager) -> None:
        stops.append(time.monotonic())
        await stop_cameras(manager)

    monkeypatch.setattr(main.EffectorManager, "stop", noted_stop)
    async with listening_server(main.app, start_deadline_s=60, **{**server_options, "lifespan": "on"}) as (server, serving, port):
        _, uploading = await _patch(port, announced=1000, sent=b"{", path="/api/v1/detections/x/review")
        await asyncio.sleep(0.2)
        stopped_at = time.monotonic()
        server.should_exit = True
        await asyncio.wait_for(asyncio.shield(serving), 40)
        uploading.close()
    assert stops[0] - stopped_at < UPLOAD_WAIT_S / 2
    # Once more after the requests, one of which may have moved a camera meanwhile.
    assert len(stops) == 2 and stops[1] - stopped_at >= UPLOAD_WAIT_S


async def test_a_moving_camera_gets_stop_at_once_beside_waiting_reads_and_a_write(
    server_options, monkeypatch, tmp_path
) -> None:
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    scene = Scene()
    scene.before_requests_end = manager.stop
    async with listening_server(scene.app, **{**server_options, "lifespan": "on"}) as (server, serving, port):
        reading = [await ask(port, "/read") for _ in range(24)]
        _, writing = await _patch(port, announced=2, sent=b"{}")
        await asyncio.sleep(0.2)
        await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")
        await asyncio.sleep(0.02)
        stopping = asyncio.create_task(scene.stop(server, serving))
        while motor_operations(camera) != ["Left", "Stop"]:
            await asyncio.sleep(0.005)
        camera_stopped_after = time.monotonic() - scene.stopped_at
        await stopping
        for client in (*reading, writing):
            client.close()
    assert camera_stopped_after < 0.5 < scene.ends["write"]
