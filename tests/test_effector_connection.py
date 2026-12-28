"""EffectorManager connection behaviour: cached status, reconnects, shared live frames."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from minimappr.core.effectors import registry as registry_module
from minimappr.core.effectors.base import EffectorDriverError
from minimappr.core.effectors.registry import EffectorManager, EffectorManagerConfig
from minimappr.core.effectors.shared_live_frame import SharedLiveFrame


class _StorageStub:
    async def update_node_operator_fields(self, node_id: str, **fields) -> bool:
        return True


class _Driver:
    def __init__(self, *, connect_error: Exception | None = None) -> None:
        self.connect_error = connect_error
        self.status_error: Exception | None = None
        self.hang = False
        self.closed = False

    async def connect(self) -> None:
        if self.connect_error is not None:
            raise self.connect_error

    async def close(self) -> None:
        self.closed = True

    async def arm(self, *, zone_id: str | None = None) -> bool:
        return True

    async def get_status(self) -> dict:
        if self.hang:
            await asyncio.sleep(3600)
        if self.status_error is not None:
            raise self.status_error
        return {"state": "idle"}

    async def live_frame(self) -> bytes:
        return b"frame"


def _manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drivers: list[_Driver], **config) -> EffectorManager:
    remaining = list(drivers)
    monkeypatch.setattr(registry_module, "_build_driver", lambda spec, *, snapshot_dir: remaining.pop(0))
    return EffectorManager(
        storage=_StorageStub(),  # type: ignore[arg-type]
        live_callback=None,
        config=EffectorManagerConfig(
            snapshot_dir=tmp_path, **{"status_poll_interval_seconds": 3600.0, "status_timeout_seconds": 0.05, **config}
        ),
    )


_NODE = {"id": "cam-1", "transport": {"host": "192.0.2.1", "password": "planted"}}


@pytest.mark.asyncio
async def test_hung_camera_does_not_delay_status_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    driver = _Driver()
    manager = _manager(tmp_path, monkeypatch, [driver], status_timeout_seconds=30.0)
    await manager.register_node(_NODE)
    driver.hang = True
    poll = asyncio.create_task(manager._poll_once())
    await asyncio.sleep(0.01)

    started = time.monotonic()
    statuses = await manager.list_status()
    await manager.arm("cam-1")
    assert time.monotonic() - started < 1.0
    assert not poll.done()
    assert statuses[0].state == "idle"
    poll.cancel()
    await manager.stop()


@pytest.mark.asyncio
async def test_a_hung_camera_does_not_hold_up_the_next_polls_of_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hung, healthy = _Driver(), _Driver()
    manager = _manager(
        tmp_path, monkeypatch, [hung, healthy], status_poll_interval_seconds=0.02, status_timeout_seconds=30.0
    )
    await manager.register_node(_NODE)
    await manager.register_node({**_NODE, "id": "cam-2"})
    hung.hang = True
    asked_of_hung_camera = 0
    ask_hung_camera = hung.get_status

    async def _count_questions() -> dict:
        nonlocal asked_of_hung_camera
        asked_of_hung_camera += 1
        return await ask_hung_camera()

    hung.get_status = _count_questions  # type: ignore[method-assign]
    await asyncio.sleep(0.1)
    status = await manager.get_status("cam-2")
    assert status is not None and status.last_seen_ns is not None
    first_answer_ns = status.last_seen_ns
    await asyncio.sleep(0.2)

    status = await manager.get_status("cam-2")
    assert status is not None and status.last_seen_ns is not None
    assert status.last_seen_ns > first_answer_ns
    assert asked_of_hung_camera == 1, "a camera is asked again only after its answer or the time limit"
    await manager.stop()
    left_over = [task.get_name() for task in asyncio.all_tasks() if task.get_name().startswith("ptz-status-poll")]
    assert left_over == []


@pytest.mark.asyncio
async def test_repeated_status_failures_rebuild_the_driver_and_keep_it_armed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stuck, fresh = _Driver(), _Driver()
    manager = _manager(tmp_path, monkeypatch, [stuck, fresh], status_failures_before_reconnect=2)
    await manager.register_node(_NODE)
    await manager.arm("cam-1")
    stuck.status_error = EffectorDriverError("login expired http://secret", reason="login_rejected")

    await manager._poll_once()
    status = await manager.get_status("cam-1")
    assert (status.state, status.failure_reason) == ("error", "login_rejected")
    await manager._poll_once()

    status = await manager.get_status("cam-1")
    assert (status.state, status.armed, status.failure_reason) == ("idle", True, None)
    assert stuck.closed and not fresh.closed
    await manager.stop()
    assert fresh.closed


@pytest.mark.asyncio
async def test_failed_connects_back_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A camera locks its account after a few wrong passwords, so polls must not each retry."""
    rejected = [_Driver(connect_error=EffectorDriverError("no", reason="login_rejected")) for _ in range(2)]
    manager = _manager(tmp_path, monkeypatch, rejected, status_poll_interval_seconds=60.0)
    await manager.register_node(_NODE)
    for _ in range(5):
        await manager._poll_once()  # A second attempt would pop the second driver.
    assert rejected[0].closed and not rejected[1].closed

    runtime = manager._runtimes["cam-1"]
    runtime.next_connect_attempt_monotonic = 0.0
    await manager._poll_once()
    assert rejected[1].closed
    assert runtime.connect_retry_delay_seconds == 120.0
    status = await manager.get_status("cam-1")
    assert (status.state, status.failure_reason) == ("offline", "login_rejected")
    await manager.stop()


@pytest.mark.asyncio
async def test_connect_finishing_after_detach_is_discarded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = asyncio.Event()

    class _SlowDriver(_Driver):
        async def connect(self) -> None:
            await release.wait()

    slow = _SlowDriver()
    manager = _manager(tmp_path, monkeypatch, [_Driver(connect_error=RuntimeError("booting")), slow])
    await manager.register_node(_NODE)
    runtime = manager._runtimes["cam-1"]
    runtime.next_connect_attempt_monotonic = 0.0
    poll = asyncio.create_task(manager._poll_once())
    await asyncio.sleep(0.01)
    await manager.detach("cam-1")
    release.set()
    await poll
    assert slow.closed and runtime.driver is None


@pytest.mark.asyncio
async def test_a_camera_can_be_edited_and_removed_while_it_connects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = asyncio.Event()

    class _SlowDriver(_Driver):
        async def connect(self) -> None:
            await release.wait()

    replaced, removed = _SlowDriver(), _SlowDriver()
    manager = _manager(tmp_path, monkeypatch, [replaced, removed])
    first = asyncio.create_task(manager.register_node(_NODE))
    await asyncio.sleep(0.01)
    second = asyncio.create_task(manager.register_node(_NODE))
    await asyncio.sleep(0.01)
    await manager.refresh_node({**_NODE, "safety": {"require_arm_for_action": True}})
    assert manager._runtimes["cam-1"].spec.safety.require_arm_for_action
    await manager._poll_once()  # Must not connect a third time.
    await manager.detach("cam-1")
    release.set()
    await asyncio.gather(first, second)
    assert replaced.closed and removed.closed
    assert not manager.has_camera("cam-1")
    await manager.stop()


@pytest.mark.asyncio
async def test_a_bad_port_leaves_the_camera_offline_and_the_server_running(tmp_path: Path) -> None:
    manager = EffectorManager(
        storage=_StorageStub(),  # type: ignore[arg-type]
        live_callback=None,
        config=EffectorManagerConfig(snapshot_dir=tmp_path, status_poll_interval_seconds=3600.0),
    )
    for port in ("abc", None):
        await manager.register_node({**_NODE, "transport": {"host": "192.0.2.1", "port": port}})
        status = await manager.get_status("cam-1")
        assert (status.state, status.failure_reason) == ("offline", "driver_not_configured")
    await manager.stop()


@pytest.mark.asyncio
async def test_live_frames_are_shared_and_never_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _manager(tmp_path, monkeypatch, [_Driver()])
    await manager.register_node(_NODE)
    assert await manager.live_frame("cam-1") == b"frame"
    assert list(tmp_path.rglob("*.jpg")) == []
    await manager.stop()


@pytest.mark.asyncio
async def test_shared_live_frame_coalesces_viewers_and_survives_one_leaving() -> None:
    fetches = 0
    release = asyncio.Event()

    async def _fetch() -> bytes:
        nonlocal fetches
        fetches += 1
        await release.wait()
        return b"frame-%d" % fetches

    shared = SharedLiveFrame(_fetch, max_age_seconds=0.05)
    viewers = [asyncio.create_task(shared.get()) for _ in range(3)]
    await asyncio.sleep(0)
    viewers[0].cancel()
    release.set()
    assert await asyncio.gather(*viewers[1:]) == [b"frame-1", b"frame-1"]
    assert await shared.get() == b"frame-1"
    await asyncio.sleep(0.06)
    assert await shared.get() == b"frame-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("older_answer", [{"state": "idle", "pan_deg": 10.0}, TimeoutError("late")])
async def test_a_late_answer_does_not_replace_a_newer_status(tmp_path: Path, monkeypatch, older_answer) -> None:
    driver = _Driver()
    manager = _manager(tmp_path, monkeypatch, [driver], status_timeout_seconds=30.0)
    await manager.register_node(_NODE)
    runtime = manager._runtimes["cam-1"]
    is_asked, may_answer = asyncio.Event(), asyncio.Event()

    async def _older() -> dict:
        is_asked.set()
        await may_answer.wait()
        if isinstance(older_answer, Exception):
            raise older_answer
        return older_answer

    async def _newer() -> dict:
        return {"state": "idle", "pan_deg": 90.0}

    driver.get_status = _older
    older = asyncio.create_task(manager._connections.refresh_status(runtime))
    await is_asked.wait()
    driver.get_status = _newer
    await manager._connections.refresh_status(runtime)
    may_answer.set()
    await older
    assert (runtime.camera_status.state, runtime.camera_status.pan_deg) == ("idle", 90.0)
    await manager.stop()
