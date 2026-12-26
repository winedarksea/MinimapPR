"""Movement ownership, hold-to-move, Stop and live settings, over the real Reolink driver."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from minimappr.core.effectors import registry as registry_module
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.ptz_movement import HoldToMoveConfig, MovementOwner, MovementState, PtzMovementControl
from minimappr.core.effectors.registry import EffectorManager, EffectorManagerConfig
from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkHttpClient
from minimappr.core.effectors.reolink_ptz import ReolinkPtzDriver
from tests.fake_reolink_camera import FAKE_CAMERA_PASSWORD, FakeReolinkCamera

_NODE = {"id": "cam-1", "position_m": [1.0, 2.0, 300.0], "transport": {"host": "192.0.2.1"}}


class _StorageStub:
    async def update_node_operator_fields(self, node_id: str, **fields) -> bool:
        return True


class _HeldMove:
    """A movement that runs until cancelled or released, and counts its stops."""

    def __init__(self) -> None:
        self.running = asyncio.Event()
        self.release = asyncio.Event()
        self.stops = 0

    async def __call__(self) -> ExecutionResult:
        self.running.set()
        try:
            await self.release.wait()
            return ExecutionResult(status="COMPLETED")
        finally:
            self.stops += 1


def _operations(camera: FakeReolinkCamera) -> list[str]:
    return [parameters["op"] for command, parameters in camera.commands if command == "PtzCtrl"]


async def _camera_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **node):
    camera = FakeReolinkCamera()

    def _build(spec, *, snapshot_dir):
        return ReolinkPtzDriver(
            effector_id=spec.id,
            client=ReolinkHttpClient(
                host="192.0.2.1", port=80, username="admin", password=FAKE_CAMERA_PASSWORD, transport=camera.transport()
            ),
        )

    monkeypatch.setattr(registry_module, "_build_driver", _build)
    events: list[dict] = []

    async def _record(event: dict) -> None:
        events.append(event)

    manager = EffectorManager(
        storage=_StorageStub(),  # type: ignore[arg-type]
        live_callback=_record,
        config=EffectorManagerConfig(
            snapshot_dir=tmp_path, status_poll_interval_seconds=3600.0, moving_status_interval_seconds=0.02
        ),
    )
    manager._movements = PtzMovementControl(
        manual_hold_seconds=60.0, hold=HoldToMoveConfig(renewal_limit_seconds=0.15)
    )
    await manager.register_node({**_NODE, **node})
    assert _operations(camera) == ["Stop"], "connecting stops a camera left turning"
    camera.commands.clear()
    return manager, camera, events


@pytest.mark.asyncio
async def test_manual_replaces_automatic_and_then_holds_the_camera() -> None:
    control, state = PtzMovementControl(manual_hold_seconds=60.0), MovementState()
    automatic, manual = _HeldMove(), _HeldMove()
    automatic_run = asyncio.create_task(control.run(state, MovementOwner.AUTOMATIC, automatic))
    await automatic.running.wait()
    manual_run = asyncio.create_task(control.run(state, MovementOwner.MANUAL, manual))
    await manual.running.wait()
    assert automatic.stops == 1, "the first move stopped before the second started"
    assert (await automatic_run).failure_class == "superseded"
    manual.release.set()
    assert (await manual_run).status == "COMPLETED"
    assert (await control.run(state, MovementOwner.AUTOMATIC, _HeldMove())).failure_class == "held_by_manual"
    state.manual_until_monotonic = 0.0
    finished = _HeldMove()
    finished.release.set()
    assert (await control.run(state, MovementOwner.AUTOMATIC, finished)).status == "COMPLETED"


@pytest.mark.asyncio
async def test_calibration_is_not_interrupted_by_manual_but_is_by_stop() -> None:
    control, state = PtzMovementControl(manual_hold_seconds=60.0), MovementState()
    calibration = _HeldMove()
    run = asyncio.create_task(control.run(state, MovementOwner.CALIBRATION, calibration))
    await calibration.running.wait()
    assert (await control.run(state, MovementOwner.MANUAL, _HeldMove())).failure_class == "held_by_calibration"

    async def _stop_motor() -> None:
        return None

    assert (await control.stop(state, _stop_motor)).status == "COMPLETED"
    assert (await run).failure_class == "superseded"


@pytest.mark.asyncio
async def test_a_move_waiting_its_turn_does_not_start_after_stop() -> None:
    control, state = PtzMovementControl(manual_hold_seconds=60.0), MovementState()
    stopping = asyncio.Event()

    async def _slow_to_stop() -> ExecutionResult:
        try:
            await asyncio.sleep(3600)
        finally:
            await asyncio.shield(stopping.wait())

    async def _stop_motor() -> None:
        stopping.set()

    first = asyncio.create_task(control.run(state, MovementOwner.MANUAL, _slow_to_stop))
    await asyncio.sleep(0.01)
    waiting = _HeldMove()
    second = asyncio.create_task(control.run(state, MovementOwner.MANUAL, waiting))
    await asyncio.sleep(0.01)
    await control.stop(state, _stop_motor)
    assert (await second).failure_class == "stopped"
    assert not waiting.running.is_set()
    await first


@pytest.mark.asyncio
async def test_hold_moves_while_renewed_and_stops_without_renewal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, camera, events = await _camera_manager(tmp_path, monkeypatch)
    for _ in range(6):
        result = await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")
        assert result.status == "COMPLETED"
        await asyncio.sleep(0.05)
    assert _operations(camera) == ["Left"], "renewals do not restart the move"
    assert any(event.get("state") == "slewing" for event in events)
    await asyncio.sleep(0.3)
    assert _operations(camera) == ["Left", "Stop"]
    late = await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")
    assert late.failure_class == "hold_ended"
    await manager.stop()


@pytest.mark.asyncio
async def test_stop_ends_a_hold_and_ignores_its_late_renewal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager, camera, _ = await _camera_manager(tmp_path, monkeypatch)
    await manager.hold_to_move("cam-1", PtzDirection.RIGHT, speed="fast", hold_id="press-1")
    await asyncio.sleep(0.02)
    assert (await manager.stop_movement("cam-1", hold_id="press-1")).status == "COMPLETED"
    assert _operations(camera)[-1] == "Stop"
    commands = len(_operations(camera))
    late = await manager.hold_to_move("cam-1", PtzDirection.RIGHT, speed="fast", hold_id="press-1")
    assert late.failure_class == "hold_ended"
    # A Stop that overtakes the first request of its own press also wins.
    await manager.stop_movement("cam-1", hold_id="press-2")
    early = await manager.hold_to_move("cam-1", PtzDirection.RIGHT, speed="fast", hold_id="press-2")
    assert early.failure_class == "hold_ended"
    assert set(_operations(camera)[commands:]) == {"Stop"}
    await manager.stop()


@pytest.mark.asyncio
async def test_up_is_refused_near_the_flip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager, camera, _ = await _camera_manager(tmp_path, monkeypatch)
    camera.position["Tpos"] = 435
    # Put there by the test, so not a count that shifted.
    manager._runtimes["cam-1"].driver._motor_count = MotorCountMonitor()
    await asyncio.sleep(0.02)
    await manager.hold_to_move("cam-1", PtzDirection.UP, speed="normal", hold_id="press-1")
    await asyncio.sleep(0.05)
    result = await manager.hold_to_move("cam-1", PtzDirection.UP, speed="normal", hold_id="press-1")
    assert result.failure_class == "target_out_of_range"
    assert "Up" not in _operations(camera)
    await manager.stop()


@pytest.mark.asyncio
async def test_unconfirmed_stop_is_repeated_by_the_status_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, camera, _ = await _camera_manager(tmp_path, monkeypatch)
    camera.stops_to_refuse = 6
    assert (await manager.stop_movement("cam-1")).status == "FAILED"
    camera.stops_to_refuse = 0
    camera.commands.clear()
    await manager._poll_once()
    assert set(_operations(camera)) == {"Stop"}
    camera.commands.clear()
    await manager._poll_once()
    assert _operations(camera) == [], "a confirmed Stop is not repeated"
    await manager.stop()


@pytest.mark.asyncio
async def test_shutdown_stops_a_moving_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager, camera, _ = await _camera_manager(tmp_path, monkeypatch)
    await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")
    await asyncio.sleep(0.02)
    await manager.stop()
    assert _operations(camera) == ["Left", "Stop"]


@pytest.mark.asyncio
async def test_disarm_ends_a_running_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager, camera, _ = await _camera_manager(tmp_path, monkeypatch, safety={"require_arm_for_action": True})
    await manager.arm("cam-1")
    await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")
    await asyncio.sleep(0.02)
    await manager.disarm("cam-1")
    assert _operations(camera) == ["Left", "Stop"]
    await manager.stop()


@pytest.mark.asyncio
async def test_refresh_applies_settings_without_reconnecting_or_disarming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, camera, _ = await _camera_manager(tmp_path, monkeypatch)
    await manager.arm("cam-1")
    assert manager.ground_target("cam-1", 5.0, 6.0) == "camera_height_unknown"
    await manager.refresh_node(
        {
            **_NODE,
            "safety": {"require_arm_for_action": True},
            "capability_config": {"ptz_camera": {"height_above_ground_m": 3.0}},
        }
    )
    assert camera.login_count == 1
    assert (await manager.get_status("cam-1")).armed is True
    assert manager.ground_target("cam-1", 5.0, 6.0) == (5.0, 6.0, 297.0)
    await manager.disarm("cam-1")
    move = await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")
    assert move.failure_class == "interlock:disarmed"
    center = await manager.center_on_picture_point("cam-1", 0.2, 0.5)
    assert center.failure_class == "interlock:disarmed"
    await manager.refresh_node({**_NODE, "position_m": None})
    assert manager.ground_target("cam-1", 5.0, 6.0) == "camera_position_unknown"
    await manager.stop()


@pytest.mark.asyncio
async def test_tracking_switched_on_later_blocks_moves_until_it_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, camera, _ = await _camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    for enabled, press in ((1, "press-1"), (0, "press-2")):
        camera.ai_config["bSmartTrack"] = enabled
        driver._self_movement_checked_monotonic = float("-inf")
        await manager._poll_once()
        result = await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id=press)
        await asyncio.sleep(0.05)
        if enabled:
            assert (result.failure_class or "").startswith("camera_moves_itself:")
            assert _operations(camera) == []
        else:
            assert _operations(camera) == ["Left"]
    await manager.stop()
