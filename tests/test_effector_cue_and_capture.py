"""Aim, wait for arrival, save a linked still: over the real manager and a mock camera."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from minimappr.core.effectors import registry as registry_module
from minimappr.core.effectors.automatic_aim import CameraRequest, CameraRequestKind
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.models import NodeSafetyConfig
from tests.effector_test_helpers import (
    MockCameraDriver,
    effector_manager,
    insert_alert,
    register_ptz_node,
    stored_alert,
)

_TARGET = (5.0, 5.0, 0.0)


class _Camera(MockCameraDriver):
    def __init__(self) -> None:
        super().__init__()
        self.log: list[str] = []
        self.arrival: str | None = None
        self.during_arrival = None
        self.during_still = None
        self.hold = asyncio.Event()
        self.hold.set()

    async def execute(self, command) -> ExecutionResult:
        self.log.append("aim")
        await self.hold.wait()
        return await super().execute(command)

    async def wait_for_arrival(self) -> str | None:
        self.log.append("arrive")
        if self.during_arrival is not None:
            await self.during_arrival()
        return self.arrival

    async def snapshot(self, *, dest_path: Path) -> Path:
        self.log.append("still")
        if self.during_still is not None:
            await self.during_still()
        return await super().snapshot(dest_path=dest_path)

    async def go_home(self) -> None:
        self.log.append("home")

    async def stop(self) -> None:
        self.log.append("stop")


@pytest.fixture
async def cam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    camera = _Camera()
    monkeypatch.setattr(registry_module, "_build_driver", lambda spec, *, snapshot_dir: camera)
    manager, storage, _ = await effector_manager(tmp_path, min_slew_interval_seconds=0.0, slew_dwell_seconds=0.03)
    await register_ptz_node(manager, storage, "cam-1")
    yield manager, storage, camera
    await manager.stop()
    await storage.close()


async def _aim(manager) -> ExecutionResult:
    return await manager.aim_and_capture("cam-1", _TARGET, track_id="trk-1", detection_id="det-1")


async def _queue(manager, storage, name: str = "alert") -> None:
    request = CameraRequest(
        node_id="cam-1",
        kind=CameraRequestKind.CUE_AND_CAPTURE,
        alert_id=await insert_alert(storage, name),
        detection_id="det-1",
        track_id="trk-1",
        target_position_m=_TARGET,
        heard_ns=time.time_ns(),
    )
    assert await manager.queue_request(request) is None


async def _until_idle(manager) -> None:
    async with asyncio.timeout(5.0):
        while manager._automatic_aim.busy_node_ids:
            await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_the_still_is_taken_on_arrival_and_linked(cam) -> None:
    manager, storage, camera = cam

    async def _longer_than_the_dwell() -> None:
        await asyncio.sleep(0.1)

    camera.during_still = _longer_than_the_dwell
    await _queue(manager, storage)
    await _until_idle(manager)

    assert camera.log == ["aim", "arrive", "still"], "the camera did not turn home during the still"
    payload = (await stored_alert(storage, "alert"))["payload"]
    assert (payload["status"], payload["delivered"]) == ("COMPLETED", True)
    artifact = await storage.get_node_artifact(payload["artifact_ids"][0])
    assert (artifact["detection_id"], artifact["track_id"]) == ("det-1", "trk-1")
    assert Path(artifact["path"]).read_bytes() == b"jpeg-bytes"
    await asyncio.sleep(0.1)
    assert camera.log[-1] == "home"


@pytest.mark.asyncio
async def test_no_still_without_arrival(cam) -> None:
    manager, _, camera = cam
    camera.arrival = "did_not_converge"
    result = await _aim(manager)
    assert (result.status, result.failure_class, camera.snapshots) == ("FAILED", "did_not_converge", [])


@pytest.mark.asyncio
async def test_no_still_once_someone_took_the_camera(cam) -> None:
    manager, _, camera = cam

    async def _someone_aims() -> None:
        await manager.slew_to_target("cam-1", (0.0, 9.0, 0.0), owner=MovementOwner.MANUAL)

    camera.during_arrival = _someone_aims
    result = await _aim(manager)
    assert (result.status, result.failure_class, camera.snapshots) == ("REJECTED", "superseded", [])
    await asyncio.sleep(0.1)
    assert "home" not in camera.log, "a person's aim is left alone"


@pytest.mark.asyncio
async def test_a_still_during_which_the_camera_moved_says_so(cam) -> None:
    manager, _, camera = cam
    camera.during_still = lambda: manager.stop_movement("cam-1")
    result = await _aim(manager)
    assert (result.status, result.detail) == ("COMPLETED", "camera_moved_during_still")


@pytest.mark.asyncio
async def test_a_failed_still_is_told_apart_from_a_failed_aim(cam) -> None:
    manager, _, camera = cam

    async def _fail() -> None:
        raise RuntimeError("no picture")

    camera.during_still = _fail
    result = await _aim(manager)
    assert (result.status, result.failure_class, result.detail) == ("FAILED", "RuntimeError", "aimed_without_still")


@pytest.mark.asyncio
async def test_a_cue_during_a_manual_hold_is_skipped_and_not_made_up_for(cam) -> None:
    manager, storage, camera = cam
    await manager.stop_movement("cam-1")
    await _queue(manager, storage)
    await _until_idle(manager)
    alert = await stored_alert(storage, "alert")
    assert (alert["status"], alert["payload"]["failure_class"]) == ("escalated", "held_by_manual")
    manager._runtimes["cam-1"].movement.manual_until_monotonic = 0.0
    await asyncio.sleep(0.05)
    assert "aim" not in camera.log


@pytest.mark.asyncio
async def test_arming_rate_limit_and_no_go_zones_still_apply(cam) -> None:
    manager, storage, camera = cam

    async def _zones(target) -> set[str]:
        return {"neighbor"}

    async def _reason(name: str, **safety) -> str:
        await manager.update_safety("cam-1", NodeSafetyConfig(**safety))
        await _queue(manager, storage, name)
        await _until_idle(manager)
        return (await stored_alert(storage, name))["payload"]["failure_class"]

    manager.set_target_zone_resolver(_zones)
    assert await _reason("disarmed", require_arm_for_action=True) == "interlock:disarmed"
    assert await _reason("zone", no_go_zone_ids=["neighbor"]) == "interlock:no_go_zone"
    manager._runtimes["cam-1"].last_slew_ns = time.time_ns()
    assert await _reason("rate", min_action_interval_seconds=3600.0) == "rate_limited"
    assert camera.log == []


@pytest.mark.asyncio
async def test_a_second_target_within_the_rate_limit_is_reached_after_it(cam) -> None:
    manager, storage, camera = cam
    await manager.update_safety("cam-1", NodeSafetyConfig(min_action_interval_seconds=0.2))
    await _queue(manager, storage, "one")
    await _until_idle(manager)
    await _queue(manager, storage, "two")
    await _until_idle(manager)
    assert camera.log.count("aim") == 2
    assert (await stored_alert(storage, "two"))["payload"]["status"] == "COMPLETED"


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["detach", "stop"])
async def test_detach_and_stop_end_a_running_request_and_leave_nothing_behind(cam, end: str) -> None:
    manager, storage, camera = cam
    await asyncio.sleep(0.02)
    camera.hold.clear()
    await _queue(manager, storage, "running")
    async with asyncio.timeout(5.0):
        while "aim" not in camera.log:
            await asyncio.sleep(0.005)
    await _queue(manager, storage, "waiting")

    await (manager.detach("cam-1") if end == "detach" else manager.stop())
    await asyncio.sleep(0.05)

    assert [task.get_name() for task in asyncio.all_tasks() if task.get_name().startswith("ptz-")] == []
    for name in ("running", "waiting"):
        assert (await stored_alert(storage, name))["payload"]["failure_class"] == "camera_shut_down"
    assert camera.snapshots == [] and "home" not in camera.log
