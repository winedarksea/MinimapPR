"""Automatic aim workers: newest target wins, outcomes on alerts, clean ends."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from minimappr.core.effectors.automatic_aim import (
    AutomaticAimConfig,
    AutomaticAimWorkers,
    CameraRequest,
    CameraRequestKind,
)
from minimappr.core.effectors.base import ExecutionResult
from minimappr.storage.db import Storage
from tests.effector_test_helpers import insert_alert, stored_alert


class _HeldCamera:
    """Stands in for the manager: every action waits until released."""

    def __init__(self) -> None:
        self.started: list[tuple[str, str | None]] = []
        self.ended = 0
        self.release = asyncio.Event()
        self.result = ExecutionResult(status="COMPLETED")
        self.wait_seconds = 0.0

    def has_camera(self, node_id: str) -> bool:
        return node_id != "ghost"

    def seconds_until_next_slew(self, node_id: str) -> float:
        return self.wait_seconds

    async def _act(self, name: str, detection_id: str | None) -> ExecutionResult:
        self.started.append((name, detection_id))
        try:
            await self.release.wait()
        finally:
            self.ended += 1
        return self.result

    def next_arrival(self) -> int:
        return 1

    async def slew_to_target(self, node_id, target, *, track_id, detection_id, arrival):
        return await self._act("cue", detection_id)

    async def capture(self, node_id, *, track_id, detection_id):
        return await self._act("capture", detection_id)

    async def aim_and_capture(self, node_id, target, *, track_id, detection_id, arrival):
        return await self._act("cue_and_capture", detection_id)


@pytest.fixture
async def storage(tmp_path: Path):
    storage = Storage(tmp_path / "alerts.db")
    await storage.initialize()
    yield storage
    await storage.close()


def _workers(camera: _HeldCamera, storage: Storage, **config) -> AutomaticAimWorkers:
    return AutomaticAimWorkers(camera, storage=storage, config=AutomaticAimConfig(**config))  # type: ignore[arg-type]


async def _request(storage: Storage, name: str, kind: str = "cue", *, node_id: str = "cam-1", age_seconds: float = 0.0):
    aims = kind != "capture"
    return CameraRequest(
        node_id=node_id,
        kind=CameraRequestKind(kind),
        alert_id=await insert_alert(storage, name),
        detection_id=name,
        target_position_m=(1.0, 2.0, 0.0) if aims else None,
        heard_ns=time.time_ns() - int(age_seconds * 1e9) if aims else None,
    )


async def _until(condition) -> None:
    async with asyncio.timeout(5.0):
        while not condition():
            await asyncio.sleep(0.005)


async def _outcome(storage: Storage, name: str) -> tuple[str, str | None, str | None]:
    alert = await stored_alert(storage, name)
    return alert["status"], alert["payload"].get("status"), alert["payload"].get("failure_class")


@pytest.mark.asyncio
async def test_the_newest_waiting_target_wins_and_the_running_one_finishes(storage: Storage) -> None:
    camera = _HeldCamera()
    workers = _workers(camera, storage)
    assert await workers.queue(await _request(storage, "first")) is None
    await _until(lambda: camera.started)
    await workers.queue(await _request(storage, "second"))
    await workers.queue(await _request(storage, "third"))

    # Said at once, not when the camera is done.
    assert await _outcome(storage, "second") == ("sent", "REJECTED", "superseded")
    assert await _outcome(storage, "first") == ("sent", None, None)

    camera.release.set()
    await _until(lambda: not workers.busy_node_ids)
    assert camera.started == [("cue", "first"), ("cue", "third")]
    assert await _outcome(storage, "first") == ("sent", "COMPLETED", None)
    assert await _outcome(storage, "third") == ("sent", "COMPLETED", None)
    assert (await stored_alert(storage, "third"))["payload"]["action_type"] == "cue", "the rule's own payload stays"


@pytest.mark.asyncio
async def test_a_target_heard_earlier_but_delivered_later_does_not_win(storage: Storage) -> None:
    camera = _HeldCamera()
    workers = _workers(camera, storage)
    await workers.queue(await _request(storage, "running"))
    await _until(lambda: camera.started)
    await workers.queue(await _request(storage, "newer"))
    await workers.queue(await _request(storage, "older", age_seconds=5.0))
    assert (await _outcome(storage, "older"))[2] == "superseded"
    camera.release.set()
    await _until(lambda: not workers.busy_node_ids)
    assert camera.started == [("cue", "running"), ("cue", "newer")]


@pytest.mark.asyncio
async def test_cameras_do_not_wait_for_each_other(storage: Storage) -> None:
    camera = _HeldCamera()
    workers = _workers(camera, storage)
    await workers.queue(await _request(storage, "one"))
    await workers.queue(await _request(storage, "two", node_id="cam-2"))
    await _until(lambda: len(camera.started) == 2)
    await workers.stop()


@pytest.mark.asyncio
async def test_a_still_after_its_cue_is_taken_before_the_camera_turns_to_the_next_target(storage: Storage) -> None:
    """The older way to write "aim, then take a still": two actions in one rule."""
    camera = _HeldCamera()
    workers = _workers(camera, storage)
    await workers.queue(await _request(storage, "cue-1"))
    await _until(lambda: camera.started)
    for name in ("still-1", "cue-2", "still-2", "cue-3", "still-3"):
        await workers.queue(await _request(storage, name, "capture" if name.startswith("still") else "cue"))
    camera.release.set()
    await _until(lambda: not workers.busy_node_ids)
    assert [name for _, name in camera.started] == ["cue-1", "still-1", "cue-3", "still-3"]
    # It would have shown target 3 and been filed under detection 2.
    assert (await _outcome(storage, "still-2"))[2] == "superseded"


@pytest.mark.asyncio
async def test_a_target_that_grew_old_while_waiting_is_skipped(storage: Storage) -> None:
    camera = _HeldCamera()
    workers = _workers(camera, storage, max_target_age_seconds=0.2)
    await workers.queue(await _request(storage, "first"))
    await _until(lambda: camera.started)
    await workers.queue(await _request(storage, "waited"))
    await asyncio.sleep(0.25)
    camera.release.set()
    await _until(lambda: not workers.busy_node_ids)
    assert camera.started == [("cue", "first")]
    assert await _outcome(storage, "waited") == ("sent", "REJECTED", "target_too_old")


@pytest.mark.asyncio
async def test_a_target_waits_out_the_rate_limit_and_can_still_be_replaced(storage: Storage) -> None:
    camera = _HeldCamera()
    camera.release.set()
    camera.wait_seconds = 0.05
    workers = _workers(camera, storage)
    await workers.queue(await _request(storage, "early"))
    await asyncio.sleep(0.02)
    await workers.queue(await _request(storage, "newer"))
    await asyncio.sleep(0.1)
    assert camera.started == []
    camera.wait_seconds = 0.0
    await _until(lambda: not workers.busy_node_ids)
    assert camera.started == [("cue", "newer")]
    assert (await _outcome(storage, "early"))[2] == "superseded"

    # Longer than a target lives: ask at once, so the refusal is recorded and nothing hangs around.
    camera.wait_seconds = 3600.0
    await workers.queue(await _request(storage, "hopeless"))
    await _until(lambda: not workers.busy_node_ids)
    assert camera.started[-1] == ("cue", "hopeless")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "camera_status"),
    [("acknowledged", "REJECTED"), ("dismissed", "REJECTED"), ("acknowledged", "COMPLETED")],
)
async def test_an_answer_given_while_the_camera_moves_is_kept(
    storage: Storage, answer: str, camera_status: str
) -> None:
    camera = _HeldCamera()
    workers = _workers(camera, storage)
    await workers.queue(await _request(storage, "alert"))
    await _until(lambda: camera.started)
    await storage.update_alert_status(
        alert_id="alert", status=answer, updated_ns=time.time_ns(), payload_patch={"operator_reason": "seen"}
    )
    camera.result = ExecutionResult(status=camera_status, failure_class="held_by_manual")
    camera.release.set()
    await _until(lambda: not workers.busy_node_ids)
    alert = await stored_alert(storage, "alert")
    assert alert["status"] == answer
    assert alert["payload"]["operator_reason"] == "seen"
    assert alert["payload"]["failure_class"] == "held_by_manual", "the outcome is recorded all the same"


@pytest.mark.asyncio
async def test_a_stuck_or_failing_request_does_not_end_the_worker(storage: Storage) -> None:
    camera = _HeldCamera()
    workers = _workers(camera, storage, request_time_limit_seconds=0.05)
    await workers.queue(await _request(storage, "stuck"))
    await _until(lambda: camera.started)
    await workers.queue(await _request(storage, "next"))
    await _until(lambda: not workers.busy_node_ids)
    assert camera.ended == 2
    assert await _outcome(storage, "stuck") == ("action_failed", "FAILED", "timeout")
    assert await _outcome(storage, "next") == ("action_failed", "FAILED", "timeout")

    async def _broken(*args, **kwargs):
        raise RuntimeError("http://user:secret@camera/ broke")

    camera.slew_to_target = _broken  # type: ignore[method-assign]
    await workers.queue(await _request(storage, "broken"))
    await _until(lambda: not workers.busy_node_ids)
    assert await _outcome(storage, "broken") == ("action_failed", "FAILED", "RuntimeError")
    assert "secret" not in str(await stored_alert(storage, "broken"))


@pytest.mark.asyncio
async def test_stopping_ends_every_worker_and_says_so_on_the_alerts(storage: Storage) -> None:
    camera = _HeldCamera()
    workers = _workers(camera, storage)
    tasks_before = asyncio.all_tasks()
    await workers.queue(await _request(storage, "running"))
    await _until(lambda: camera.started)
    await workers.queue(await _request(storage, "waiting"))
    await workers.stop()

    assert camera.ended == 1 and workers.busy_node_ids == []
    assert asyncio.all_tasks() == tasks_before
    for name in ("running", "waiting"):
        assert await _outcome(storage, name) == ("sent", "REJECTED", "camera_shut_down")
    assert await workers.queue(await _request(storage, "late")) == "camera_shut_down"
    assert workers.busy_node_ids == []


@pytest.mark.asyncio
async def test_an_unknown_camera_gets_no_worker(storage: Storage) -> None:
    workers = _workers(_HeldCamera(), storage)
    assert await workers.queue(await _request(storage, "lost", node_id="ghost")) == "not_found"
    assert workers.busy_node_ids == []
