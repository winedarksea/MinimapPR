"""A page repeats its Stop until it is answered. A repeat does not end what somebody else began after the press."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from minimappr.api.effector_routes import effector_router
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.follow_session import FollowSubject
from minimappr.core.effectors.ptz_movement import MovementOwner, MovementState, NewerMove
from minimappr.core.effectors.reolink_http import PtzDirection
from minimappr.core.effectors.requesting_page import UNNAMED_PROGRAM, requesting_page
from minimappr.core.effectors.stop_presses import StopPresses, StopPressConfig
from tests.effector_test_helpers import reolink_camera_manager
from tests.reolink_order_link import ReolinkOrderLink, wait_until

_STOP_ANSWER_SECONDS = 0.6
A, B = "page-a", "page-b"


async def _camera(tmp_path, monkeypatch, *, is_refusing: bool = False):
    """Obeys at once. A Stop is answered late."""
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    link = ReolinkOrderLink(
        camera, lambda kind, _: (0.0, _STOP_ANSWER_SECONDS, is_refusing) if kind == "Stop" else (0.0, 0.0, False)
    )
    client = manager._runtimes["cam-1"].driver._client
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(link.handle), timeout=6.0)
    return manager, link


def _from(page: str | None, request: Awaitable[Any]) -> asyncio.Task[Any]:
    async def _run() -> Any:
        requesting_page.set(page)
        return await request

    return asyncio.create_task(_run())


def _stop(manager, page: str | None, press_id: str | None = None) -> asyncio.Task[ExecutionResult]:
    return _from(page, manager.stop_movement("cam-1", press_id=press_id))


def _hold(manager, page: str | None, hold_id: str, direction: PtzDirection) -> asyncio.Task[ExecutionResult]:
    return _from(page, manager.hold_to_move("cam-1", direction, speed="slow", hold_id=hold_id))


async def _keep_holding(manager, page: str, hold_id: str, direction: PtzDirection, seconds: float) -> set[str | None]:
    reasons = set()
    for _ in range(round(seconds / 0.05)):
        reasons.add((await _hold(manager, page, hold_id, direction)).failure_class)
        await asyncio.sleep(0.05)
    return reasons


def _stop_count(link: ReolinkOrderLink) -> int:
    return [operation for operation, _ in link.sent].count("Stop")


@pytest.mark.asyncio
@pytest.mark.parametrize("newer_page", [B, UNNAMED_PROGRAM], ids=["another page", "another program"])
@pytest.mark.parametrize("had_moved", [True, False])
async def test_a_repeat_does_not_end_a_newer_hold(tmp_path, monkeypatch, had_moved: bool, newer_page) -> None:
    manager, link = await _camera(tmp_path, monkeypatch)
    if had_moved:
        await _hold(manager, A, "a", PtzDirection.LEFT)
        await wait_until(lambda: "Left" in link.obeyed)
    first = _stop(manager, A, "press-1")
    await wait_until(lambda: "Stop" in link.obeyed)
    # Accepted, but with a movement before it, it waits for the end of that.
    holding = _from(None, _keep_holding(manager, newer_page, "b", PtzDirection.RIGHT, 2.5))
    await asyncio.sleep(0.1)
    for _ in range(3):
        # The first waits until the new movement begins.
        repeat = await asyncio.wait_for(_stop(manager, A, "press-1"), 2.0)
        assert (repeat.status, repeat.failure_class) == ("REJECTED", "superseded")
        await asyncio.sleep(0.3)
    assert await holding == {None}
    assert "Stop" not in link.obeyed[link.obeyed.index("Right") :]
    await first
    await manager.stop()
    await link.settle(0.0)


async def _turned_by_b(manager, link) -> None:
    assert (await _hold(manager, B, "b", PtzDirection.RIGHT)).status == "COMPLETED"
    await wait_until(lambda: "Right" in link.obeyed)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("press_id", "earlier_press_id"),
    [("press-1", None), ("press-2", "press-1"), (None, "press-1")],
    ids=["the first copy that arrives", "a new press", "without an id"],
)
async def test_these_always_stop(tmp_path, monkeypatch, press_id, earlier_press_id) -> None:
    manager, link = await _camera(tmp_path, monkeypatch)
    if earlier_press_id is not None:
        await _stop(manager, A, earlier_press_id)
    await _turned_by_b(manager, link)
    result = await _stop(manager, A, press_id)
    assert result.status == "COMPLETED"
    assert link.obeyed[-1] == "Stop"
    await manager.stop()


@pytest.mark.asyncio
async def test_a_repeat_ends_a_movement_of_its_own_page_that_it_overtook(tmp_path, monkeypatch) -> None:
    manager, link = await _camera(tmp_path, monkeypatch)
    await _stop(manager, A, "press-1")
    await _hold(manager, A, "a", PtzDirection.LEFT)
    await wait_until(lambda: "Left" in link.obeyed)
    assert (await _stop(manager, A, "press-1")).status == "COMPLETED"
    assert link.obeyed[-1] == "Stop"
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("meanwhile", ["nothing", "another person's refused request", "another person's ended move"])
async def test_a_stop_that_the_camera_refused_is_repeated(tmp_path, monkeypatch, meanwhile: str) -> None:
    manager, link = await _camera(tmp_path, monkeypatch, is_refusing=True)
    assert (await _stop(manager, A, "press-1")).status == "FAILED"
    if meanwhile == "another person's refused request":

        async def _ask() -> None:
            manager.take_camera("cam-1", manager.movement_permit("cam-1"), owner=MovementOwner.MANUAL, reason="moved")

        await _from(B, _ask())
    elif meanwhile == "another person's ended move":
        await _turned_by_b(manager, link)
        await wait_until(lambda: not manager._runtimes["cam-1"].slewing)
    sent = _stop_count(link)
    assert (await _stop(manager, A, "press-1")).failure_class != "superseded"
    assert _stop_count(link) > sent
    await link.settle(0.0)
    await manager.stop()


def _follow(manager, *, locate_answer, locate_seconds: float = 0.0) -> Any:
    async def _locate() -> Any:
        await asyncio.sleep(locate_seconds)
        return locate_answer

    return manager.start_follow(
        "cam-1", permit=manager.movement_permit("cam-1"), subject=FollowSubject("trk-1"), locate=_locate
    )


@pytest.mark.asyncio
async def test_a_center_that_never_starts_supersedes_nothing(tmp_path, monkeypatch) -> None:
    manager, link = await _camera(tmp_path, monkeypatch, is_refusing=True)
    movement = manager._runtimes["cam-1"].movement
    await _stop(manager, A, "press-1")

    async def _no_answer(*_: Any) -> ExecutionResult:
        await asyncio.sleep(0.5)
        return ExecutionResult(status="FAILED", failure_class="timeout")

    monkeypatch.setattr(manager._runtimes["cam-1"].driver, "center_on_picture_point", _no_answer)
    centering = _from(B, manager.center_on_picture_point("cam-1", 0.5, 0.5))
    await asyncio.sleep(0.05)
    stop_count = movement.stop_count
    assert (await _stop(manager, A, "press-1")).failure_class != "superseded"
    assert movement.stop_count > stop_count
    # The repeat waited for it.
    assert (await centering).failure_class == "timeout"
    await link.settle(0.0)
    await manager.stop()


@pytest.mark.asyncio
async def test_a_hold_whose_start_the_camera_does_not_answer_supersedes_nothing(tmp_path, monkeypatch) -> None:
    manager, link = await _camera(tmp_path, monkeypatch, is_refusing=True)
    movement = manager._runtimes["cam-1"].movement
    await _stop(manager, A, "press-1")
    link.fate = lambda kind, _: (0.0, 0.0, True) if kind == "Stop" else (None, 0.0, False)
    await _hold(manager, B, "b", PtzDirection.RIGHT)
    await wait_until(lambda: "Right" in [operation for operation, _ in link.sent])
    stop_count = movement.stop_count
    assert (await _stop(manager, A, "press-1")).failure_class != "superseded"
    assert movement.stop_count > stop_count
    await link.settle(0.0)
    await manager.stop()


@pytest.mark.asyncio
async def test_a_follow_that_is_refused_before_its_first_aim_supersedes_nothing(tmp_path, monkeypatch) -> None:
    manager, link = await _camera(tmp_path, monkeypatch, is_refusing=True)
    movement = manager._runtimes["cam-1"].movement
    await _stop(manager, A, "press-1")

    async def _ask() -> Any:
        return _follow(manager, locate_answer="track_lost", locate_seconds=0.5)

    session = await _from(B, _ask())
    await asyncio.sleep(0.05)
    stop_count = movement.stop_count
    assert (await _stop(manager, A, "press-1")).failure_class != "superseded"
    assert movement.stop_count > stop_count
    assert (await session.ended).failure_class == "track_lost"
    await link.settle(0.0)
    await manager.stop()


@pytest.mark.asyncio
async def test_a_move_that_waits_too_long_does_not_hold_up_the_repeat(tmp_path, monkeypatch) -> None:
    manager, link = await _camera(tmp_path, monkeypatch)
    manager._stop_presses = StopPresses(StopPressConfig(newer_move_wait_seconds=0.2))

    async def _never(*_: Any) -> ExecutionResult:
        await asyncio.sleep(60.0)

    monkeypatch.setattr(manager._runtimes["cam-1"].driver, "center_on_picture_point", _never)
    await _stop(manager, A, "press-1")
    centering = _from(B, manager.center_on_picture_point("cam-1", 0.5, 0.5))
    await asyncio.sleep(0.05)
    assert (await _stop(manager, A, "press-1")).status == "COMPLETED"
    assert (await centering).failure_class == "stopped"
    await manager.stop()


@pytest.mark.asyncio
async def test_what_a_rule_begins_is_no_persons_newer_request(tmp_path, monkeypatch) -> None:
    manager, _ = await _camera(tmp_path, monkeypatch)
    await _stop(manager, A, "press-1")
    # Outside of any request.
    session = _follow(manager, locate_answer=(0.0, 5.0, 0.0))
    manager._runtimes["cam-1"].movement.motor_was_started()
    assert (await _stop(manager, A, "press-1")).status == "COMPLETED"
    assert (await session.ended).failure_class == "stopped"
    await manager.stop()


@pytest.mark.asyncio
async def test_a_release_that_goes_on_with_a_press_ends_its_own_hold_only(tmp_path, monkeypatch) -> None:
    manager, link = await _camera(tmp_path, monkeypatch)
    await _stop(manager, A, "press-1")
    await _turned_by_b(manager, link)
    release = await _from(A, manager.stop_movement("cam-1", hold_id="a", press_id="press-1"))
    assert release.failure_class == "superseded"
    # The hold that the release overtook.
    assert (await _hold(manager, A, "a", PtzDirection.LEFT)).status == "REJECTED"
    assert (await _hold(manager, B, "b", PtzDirection.RIGHT)).status == "COMPLETED"
    await manager.stop()


def test_follow_counts_between_two_of_its_aims() -> None:
    class _Follow:
        def end(self, reason: str) -> None: ...

    state = MovementState()
    state.take(2, MovementOwner.MANUAL, "follow", page=B)
    state.accept_newest_request()
    assert state.newer_move_of_another_page(since_arrival=1, page=A) == NewerMove.NONE
    state.follow = _Follow()
    assert state.newer_move_of_another_page(since_arrival=1, page=A) == NewerMove.WAITS
    state.motor_was_started()
    assert state.newer_move_of_another_page(since_arrival=1, page=A) == NewerMove.HOLDS_CAMERA
    assert state.newer_move_of_another_page(since_arrival=3, page=A) == NewerMove.NONE
    assert state.newer_move_of_another_page(since_arrival=1, page=B) == NewerMove.NONE


def test_presses_are_remembered_for_a_limited_time_and_number() -> None:
    presses = StopPresses(StopPressConfig(max_remembered=2, remembered_seconds=60.0))
    assert presses.earlier_arrival("p1", arrival=1, now=0.0) is None
    assert presses.earlier_arrival("p1", arrival=2, now=50.0) == 1
    # Counted from its last copy.
    assert presses.earlier_arrival("p1", arrival=3, now=100.0) == 1
    assert presses.earlier_arrival("p1", arrival=4, now=161.0) is None
    assert presses.earlier_arrival("p2", arrival=5, now=161.0) is None
    assert presses.earlier_arrival("p3", arrival=6, now=161.0) is None
    assert presses.earlier_arrival("p2", arrival=7, now=162.0) == 5
    assert presses.earlier_arrival("p1", arrival=8, now=162.0) is None


def test_the_routes_tell_which_page_asks_and_which_press_it_is() -> None:
    seen = []

    class _Manager:
        async def stop_movement(self, node_id: str, *, hold_id: str | None, press_id: str | None) -> ExecutionResult:
            seen.append((node_id, hold_id, press_id, requesting_page.get()))
            return ExecutionResult(status="COMPLETED")

    app = FastAPI()
    app.include_router(effector_router)
    app.state.storage, app.state.effector_manager = None, _Manager()
    client = TestClient(app)
    url = "/api/v1/nodes/cam-1/effector/stop"
    assert client.post(url, json={"press_id": "p1"}, headers={"X-Minimappr-Page": A}).status_code == 200
    assert client.post(url, json={"hold_id": "h1"}).status_code == 200
    assert client.post(url, json={"press_id": "x" * 65}).status_code == 422
    assert seen == [("cam-1", None, "p1", A), ("cam-1", "h1", None, UNNAMED_PROGRAM)]
