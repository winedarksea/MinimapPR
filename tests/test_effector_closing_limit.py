"""A camera that answers late or not at all holds up a shutdown, a removal or a reconnect once, not once per Stop."""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from minimappr.core.effectors.reolink_http import PtzDirection
from tests.effector_test_helpers import reolink_camera_manager
from tests.reolink_order_link import ReolinkOrderLink, wait_until


async def _turning_camera(tmp_path, monkeypatch, movement: str, stop_answer_seconds: float | None):
    """With the real limits."""
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver

    def _fate(kind: str, _number: int):
        if kind == "start":
            return 0.0, 0.0, False
        return (None, 0.0, False) if stop_answer_seconds is None else (0.0, stop_answer_seconds, False)

    link = ReolinkOrderLink(camera, _fate)
    driver._client._http = httpx.AsyncClient(transport=httpx.MockTransport(link.handle), timeout=6.0)
    if movement == "hold":
        await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")
    else:
        asyncio.create_task(manager.center_on_picture_point("cam-1", 0.95, 0.5))
    await wait_until(lambda: link.sent)
    return manager, link


@pytest.mark.asyncio
@pytest.mark.parametrize("movement", ["hold", "aim"])
@pytest.mark.parametrize("stop_answer_seconds", [None, 5.0])
@pytest.mark.parametrize("ending", ["shutdown", "removal"])
async def test_one_limit_for_everything(tmp_path, monkeypatch, movement: str, stop_answer_seconds, ending: str) -> None:
    manager, link = await _turning_camera(tmp_path, monkeypatch, movement, stop_answer_seconds)
    started = time.monotonic()
    await (manager.stop() if ending == "shutdown" else manager.detach("cam-1"))
    assert time.monotonic() - started < 8.6
    assert [operation for operation, _ in link.sent].count("Stop") >= 2
    # The server asks a second time before it closes its storage.
    started = time.monotonic()
    await manager.stop()
    assert time.monotonic() - started < 0.5
    await link.settle(0.0)
