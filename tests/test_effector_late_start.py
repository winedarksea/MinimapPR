"""A start that reaches the camera long after it was given up does not leave the camera turning."""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkHttpConfig
from minimappr.core.effectors.reolink_ptz import ReolinkMovementConfig
from tests.effector_test_helpers import reolink_camera_manager
from tests.reolink_order_link import ReolinkOrderLink, wait_until


async def _linked(tmp_path, monkeypatch, fate, *, request_seconds: float = 6.0):
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    link = ReolinkOrderLink(camera, fate)
    driver._client._http = httpx.AsyncClient(transport=httpx.MockTransport(link.handle), timeout=request_seconds)
    driver._client._config = ReolinkHttpConfig(stop_repeat_after_seconds=0.2, stop_answer_limit_seconds=0.8)
    driver._movement = ReolinkMovementConfig(hold_start_limit_seconds=0.15, late_start_seconds=0.15)
    return manager, driver, link


def _hold(manager, hold_id: str = "press-1", direction: PtzDirection = PtzDirection.LEFT):
    return manager.hold_to_move("cam-1", direction, speed="slow", hold_id=hold_id)


def _start_lands_after(seconds: float, *, answer_seconds: float = 0.0):
    """Only the first one; everything else is obeyed and answered at once."""
    return lambda kind, number: (seconds, answer_seconds, False) if (kind, number) == ("start", 1) else (0.0, 0.0, False)


async def _is_stopped_soon_after_landing(link: ReolinkOrderLink, *, within_seconds: float = 1.2) -> bool:
    await wait_until(lambda: "Left" in link.obeyed)
    landed = time.monotonic()
    while time.monotonic() - landed < within_seconds:
        if link.obeyed[-1] == "Stop":
            return True
        await asyncio.sleep(0.01)
    return False


@pytest.mark.asyncio
@pytest.mark.parametrize("lands_after_seconds", [0.25, 0.6, 1.0, 2.2])
@pytest.mark.parametrize("ended_by", ["its limit", "stop"])
async def test_a_hold_whose_start_lands_late(tmp_path, monkeypatch, lands_after_seconds: float, ended_by: str) -> None:
    manager, _, link = await _linked(tmp_path, monkeypatch, _start_lands_after(lands_after_seconds))
    await _hold(manager)
    await wait_until(lambda: link.sent)
    stop = None
    if ended_by == "stop":
        stop = asyncio.create_task(manager.stop_movement("cam-1"))
    assert await _is_stopped_soon_after_landing(link), link.sent
    if stop is not None:
        assert (await stop).status == "COMPLETED"
    await manager.stop()
    await link.settle(0.0)


@pytest.mark.asyncio
async def test_a_stop_is_not_called_done_while_the_start_may_still_land(tmp_path, monkeypatch) -> None:
    manager, _, link = await _linked(tmp_path, monkeypatch, _start_lands_after(0.8))
    await _hold(manager)
    await wait_until(lambda: link.sent)
    result = await manager.stop_movement("cam-1")
    assert result.status == "COMPLETED"
    assert "Left" in link.obeyed and link.obeyed[-1] == "Stop"
    await manager.stop()


@pytest.mark.asyncio
async def test_a_start_that_lands_after_its_request_ended_without_an_answer(tmp_path, monkeypatch) -> None:
    """Nobody can tell then, so Stops follow at growing distances."""
    manager, _, link = await _linked(tmp_path, monkeypatch, _start_lands_after(1.5), request_seconds=0.4)
    await _hold(manager)
    assert await _is_stopped_soon_after_landing(link, within_seconds=2.5), link.sent
    await manager.stop()
    await link.settle(0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("lands_after_seconds", [0.5, 1.2])
async def test_a_newer_hold_goes_on_while_an_older_start_may_land(tmp_path, monkeypatch, lands_after_seconds: float) -> None:
    manager, _, link = await _linked(
        tmp_path, monkeypatch, _start_lands_after(lands_after_seconds, answer_seconds=0.2)
    )
    await _hold(manager)
    await wait_until(lambda: "Stop" in link.obeyed)
    until = time.monotonic() + 1.8
    await _hold(manager, "press-2", PtzDirection.RIGHT)
    await wait_until(lambda: "Right" in link.obeyed)
    while time.monotonic() < until:
        assert (await _hold(manager, "press-2", PtzDirection.RIGHT)).status == "COMPLETED"
        await asyncio.sleep(0.05)
        assert "Stop" not in link.obeyed[link.obeyed.index("Right") :]
    await manager.stop_movement("cam-1")
    assert link.obeyed[-1] == "Stop"
    await manager.stop()


@pytest.mark.asyncio
async def test_a_refused_start_needs_no_further_stops(tmp_path, monkeypatch) -> None:
    manager, _, link = await _linked(
        tmp_path, monkeypatch, lambda kind, _: (0.0, 0.3 if kind == "start" else 0.0, kind == "start")
    )
    await _hold(manager)
    await wait_until(lambda: "Stop" in link.obeyed)
    await asyncio.sleep(0.5)
    sent = len(link.sent)
    await asyncio.sleep(0.8)
    assert len(link.sent) == sent
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("lands_after_seconds", [0.3, 1.8, 3.5])
async def test_a_shutdown_waits_for_a_start_under_way(tmp_path, monkeypatch, lands_after_seconds: float) -> None:
    manager, _, link = await _linked(tmp_path, monkeypatch, _start_lands_after(lands_after_seconds))
    await _hold(manager)
    await wait_until(lambda: link.sent)
    started = time.monotonic()
    await manager.stop()
    # No longer than that: a healthy camera answers in a third of a second.
    assert time.monotonic() - started < lands_after_seconds + 0.6
    await link.settle(0.3)
    # A Stop that was under way when it landed can make it two.
    assert "Left" in link.obeyed and link.obeyed[-1] == "Stop", link.sent
