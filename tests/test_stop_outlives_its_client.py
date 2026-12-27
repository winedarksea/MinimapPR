"""The browser gives up a Stop without an answer and sends the next. The first one still counts."""

from __future__ import annotations

import asyncio
import json
import threading
import time

from minimappr.core.effectors.base import ExecutionResult
from minimappr.main import app
from tests.uvicorn_thread_server import UvicornThreadServer, wait_until


class _SlowCameraManager:
    def __init__(self) -> None:
        self.begun = threading.Event()
        self.stopped_node_ids: list[str] = []

    async def stop_movement(self, node_id: str, *, hold_id: str | None = None, press_id: str | None = None) -> ExecutionResult:
        self.begun.set()
        await asyncio.sleep(0.5)  # The camera takes its time to answer.
        self.stopped_node_ids.append(node_id)
        return ExecutionResult(status="COMPLETED")


def test_a_stop_is_carried_out_after_the_browser_has_given_it_up(monkeypatch) -> None:
    manager = _SlowCameraManager()
    monkeypatch.setattr(app.state, "storage", object(), raising=False)
    monkeypatch.setattr(app.state, "effector_manager", manager, raising=False)
    body = json.dumps({"hold_id": None}).encode()
    with UvicornThreadServer(app) as server:
        browser = server.connect()
        browser.sendall(
            b"POST /api/v1/nodes/cam/effector/stop HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode() + body
        )
        assert manager.begun.wait(5.0)
        browser.close()
        time.sleep(0.1)
        assert manager.stopped_node_ids == []
        assert wait_until(lambda: manager.stopped_node_ids == ["cam"], 3.0)
