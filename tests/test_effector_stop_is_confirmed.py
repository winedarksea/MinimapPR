"""The motor's last order is a Stop: also when the server shuts down, and when the camera is slow to answer."""

from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path

import httpx
import pytest

from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkCameraError, ReolinkHttpConfig
from minimappr.core.effectors.reolink_ptz import ReolinkMovementConfig
from tests.effector_test_helpers import reolink_camera_manager

_QUICK_STOPS = ReolinkHttpConfig(stop_repeat_after_seconds=0.1, stop_answer_limit_seconds=0.5)
_QUICK_MOVES = ReolinkMovementConfig(hold_start_limit_seconds=0.2, late_start_seconds=0.3, closing_stop_limit_seconds=3.0)


class _Link:
    """Between the driver and the fake camera: decides what happens to each motor order.

    ``fate(op, number)`` gives the seconds until the camera obeys (None: it never hears of it), the
    seconds until it answers after that, and whether it refuses. Orders count per kind, from 1.
    """

    def __init__(self, camera, fate) -> None:
        self._camera, self.fate = camera, fate
        self.obeyed: list[str] = []
        self.sent: list[tuple[str, float]] = []
        self._landing: set[asyncio.Task] = set()

    async def handle(self, request: httpx.Request) -> httpx.Response:
        operation = json.loads(request.content)[0]["param"].get("op") if request.content else None
        if request.url.params["cmd"] != "PtzCtrl":
            return await self._camera._handle(request)
        self.sent.append((operation, time.monotonic()))
        kind = "Stop" if operation == "Stop" else "start"
        number = sum((sent == "Stop") == (kind == "Stop") for sent, _ in self.sent)
        obey_seconds, answer_seconds, is_refused = self.fate(kind, number)

        async def _obey_and_answer() -> httpx.Response:
            if obey_seconds is None:
                await asyncio.sleep(60.0)
            await asyncio.sleep(obey_seconds)
            if not is_refused:
                self.obeyed.append(operation)
            await asyncio.sleep(answer_seconds)
            error = {"code": 1, "error": {"rspCode": -1, "detail": "failed"}}
            return httpx.Response(200, json=[{"cmd": "PtzCtrl", **(error if is_refused else {"code": 0, "value": {}})}])

        # The camera has the request, whether or not somebody still waits for the answer.
        work = asyncio.create_task(_obey_and_answer())
        self._landing.add(work)
        try:
            return await asyncio.wait_for(asyncio.shield(work), request.extensions["timeout"]["read"])
        except TimeoutError:
            raise httpx.ReadTimeout("no answer", request=request) from None

    async def settle(self, seconds: float) -> None:
        await asyncio.sleep(seconds)
        for work in self._landing:
            work.cancel()
        await asyncio.gather(*self._landing, return_exceptions=True)


async def _linked(tmp_path: Path, monkeypatch, fate):
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    link = _Link(camera, fate)
    driver._client._http = httpx.AsyncClient(transport=httpx.MockTransport(link.handle), timeout=6.0)
    driver._client._config, driver._movement = _QUICK_STOPS, _QUICK_MOVES
    return manager, driver, link


async def _until(condition) -> None:
    async with asyncio.timeout(10.0):
        while not condition():
            await asyncio.sleep(0.005)


def _hold(manager, hold_id: str = "press-1", direction: PtzDirection = PtzDirection.LEFT):
    return manager.hold_to_move("cam-1", direction, speed="slow", hold_id=hold_id)


# --- Shutdown --------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_stop",
    [(None, 0.0, False), (0.0, 0.05, True), (0.3, 0.0, True)],
    ids=["lost", "refused", "refused late"],
)
@pytest.mark.parametrize("began", [0.0, 0.05], ids=["shutdown at once", "its first Stop is under way"])
async def test_a_shutdown_while_a_hold_ends(tmp_path, monkeypatch, first_stop, began: float) -> None:
    manager, _, link = await _linked(
        tmp_path, monkeypatch, lambda kind, number: first_stop if (kind, number) == ("Stop", 1) else (0.0, 0.0, False)
    )
    await _hold(manager)
    await _until(lambda: link.obeyed == ["Left"])
    if began:
        # The dead-man ends it.
        await _until(lambda: link.sent[-1][0] == "Stop")
    await manager.stop()
    assert link.obeyed[-1] == "Stop", link.sent
    await link.settle(0.0)


@pytest.mark.asyncio
async def test_a_shutdown_after_a_start_that_lands_late(tmp_path, monkeypatch) -> None:
    """The start was given up, the camera obeys it after the first Stop."""
    manager, _, link = await _linked(
        tmp_path, monkeypatch, lambda kind, _: (0.25, 0.0, False) if kind == "start" else (0.0, 0.0, False)
    )
    await _hold(manager)
    await _until(lambda: link.sent)
    await manager.stop()
    await link.settle(0.5)
    assert "Left" in link.obeyed and link.obeyed[-1] == "Stop", link.sent


@pytest.mark.asyncio
async def test_a_start_that_lands_while_the_stop_waits_for_its_answer_is_stopped(tmp_path, monkeypatch) -> None:
    """Without a shutdown: the Stop is confirmed later than the start could land, and was sent before."""
    manager, driver, link = await _linked(
        tmp_path, monkeypatch, lambda kind, _: (0.3, 0.0, False) if kind == "start" else (0.0, 0.4, False)
    )
    driver._client._config = ReolinkHttpConfig(stop_repeat_after_seconds=2.0, stop_answer_limit_seconds=3.0)
    await _hold(manager)
    await _until(lambda: "Left" in link.obeyed)
    await _until(lambda: link.obeyed[-1] == "Stop")
    await manager.stop()
    await link.settle(0.0)


@pytest.mark.asyncio
async def test_a_camera_known_to_rest_is_let_go_at_once(tmp_path, monkeypatch) -> None:
    manager, _, link = await _linked(tmp_path, monkeypatch, lambda *_: (0.0, 0.0, False))
    await _hold(manager)
    await _until(lambda: link.obeyed == ["Left", "Stop"])
    await manager.stop_movement("cam-1")
    sent = len(link.sent)
    started = time.monotonic()
    await manager.stop()
    assert len(link.sent) == sent and time.monotonic() - started < 1.0


@pytest.mark.asyncio
async def test_a_camera_that_answers_nothing_does_not_keep_the_server(tmp_path, monkeypatch) -> None:
    manager, driver, link = await _linked(
        tmp_path, monkeypatch, lambda kind, _: (0.0, 0.0, False) if kind == "start" else (None, 0.0, False)
    )
    driver._movement = ReolinkMovementConfig(closing_stop_limit_seconds=0.8)
    await _hold(manager)
    await _until(lambda: link.obeyed == ["Left"])
    started = time.monotonic()
    await manager.stop()
    assert time.monotonic() - started < 4.0
    assert [operation for operation, _ in link.sent].count("Stop") >= 3
    await link.settle(0.0)


@pytest.mark.asyncio
async def test_nothing_starts_on_a_driver_that_is_closing(tmp_path, monkeypatch) -> None:
    _, driver, link = await _linked(tmp_path, monkeypatch, lambda *_: (0.0, 0.2, False))
    stop = asyncio.create_task(driver.stop())
    await _until(lambda: link.sent)
    closing = asyncio.create_task(driver.close())
    await asyncio.sleep(0.01)
    with pytest.raises(ReolinkCameraError, match="unreachable"):
        await driver.start_moving(PtzDirection.LEFT, speed=1)
    await asyncio.gather(stop, closing, return_exceptions=True)
    assert "Left" not in link.obeyed


@pytest.mark.asyncio
@pytest.mark.parametrize("trouble", ["slow", "refusing", "hanging", "dying"])
@pytest.mark.parametrize("first_seed", [0, 100, 200])
async def test_no_shutdown_leaves_a_movement_as_the_last_order(tmp_path, monkeypatch, trouble: str, first_seed: int) -> None:
    async def _trial(seed: int, manager, link) -> str | None:
        chance = random.Random(seed)
        dies_at = time.monotonic() + chance.uniform(0.0, 0.6)

        def _fate(kind: str, _number: int):
            if trouble == "slow":
                return chance.choice([0.0, 0.1]), chance.choice([0.0, 0.05, 0.2, 0.45]), chance.random() < 0.1
            if trouble == "refusing":
                return 0.0, chance.choice([0.0, 0.05]), chance.random() < 0.6
            if trouble == "hanging":
                return (None if chance.random() < 0.5 else 0.0), 0.0, False
            # Away for a second, then back.
            return (None if 0.0 < time.monotonic() - dies_at < 1.0 else 0.0), 0.0, False

        link.fate = _fate
        requests = []
        for step in range(chance.randint(1, 6)):
            what = chance.choice(["hold", "hold", "hold", "stop", "status"])
            if what == "hold":
                direction = chance.choice([PtzDirection.LEFT, PtzDirection.RIGHT])
                requests.append(asyncio.create_task(_hold(manager, f"press-{chance.randint(1, 3)}", direction)))
            elif what == "stop":
                requests.append(asyncio.create_task(manager.stop_movement("cam-1")))
            else:
                requests.append(asyncio.create_task(manager._connections.refresh_status(manager._runtimes["cam-1"])))
            await asyncio.sleep(chance.choice([0.0, 0.01, 0.05, 0.15, 0.3]))
        await manager.stop()
        await link.settle(0.4)
        for request in requests:
            request.cancel()
        await asyncio.gather(*requests, return_exceptions=True)
        ends_turning = bool(link.obeyed) and link.obeyed[-1] != "Stop"
        return f"seed {seed}: {link.obeyed[-6:]}" if ends_turning else None

    trials = []
    for seed in range(first_seed, first_seed + 12):
        manager, _, link = await _linked(tmp_path, monkeypatch, lambda *_: (0.0, 0.0, False))
        trials.append(_trial(seed, manager, link))
    assert [found for found in await asyncio.gather(*trials) if found] == []


# --- A camera that needs long to answer ------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_seconds", [0.17, 0.25, 0.45])
async def test_a_slow_answer_to_stop_is_heard(tmp_path, monkeypatch, answer_seconds: float) -> None:
    """Longer than the time after which it is repeated: 2.5 to 6.8 s with the real limits."""
    manager, _, link = await _linked(tmp_path, monkeypatch, lambda *_: (0.0, answer_seconds, False))
    result = await manager.stop_movement("cam-1")
    assert result.status == "COMPLETED"
    assert 2 <= len(link.sent) <= 3
    await manager.stop()


@pytest.mark.asyncio
async def test_the_first_repeat_comes_as_soon_as_before() -> None:
    config = ReolinkHttpConfig()
    assert config.stop_repeat_after_seconds == 1.5
    # A status read, which repeats a failed Stop, is given up after 8 s.
    assert 5.0 < config.stop_answer_limit_seconds < 8.0


@pytest.mark.asyncio
async def test_a_refused_stop_is_repeated_at_once_while_an_older_one_is_unanswered(tmp_path, monkeypatch) -> None:
    fates = {1: (None, 0.0, False), 2: (0.0, 0.0, True), 3: (0.0, 0.0, False)}
    manager, driver, link = await _linked(tmp_path, monkeypatch, lambda _, number: fates[number])
    await driver.stop()
    first, second, third = (at for _, at in link.sent)
    assert second - first >= 0.09 and third - second < 0.09
    await manager.stop()
    await link.settle(0.0)
