"""Follow beside others: its pace, rule cues, other cameras and a second Follow. Mock cameras."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import replace
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core.alert_actions.follow_handler import CameraFollowAction
from minimappr.core.alert_actions.service import AlertActionService
from minimappr.core.effectors import registry as registry_module
from minimappr.core.effectors.automatic_aim import CameraRequest, CameraRequestKind
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.follow_session import FollowSubject
from minimappr.core.effectors.ptz_movement import MovementOwner
from tests.alert_action_helpers import evidence, store_alert, store_located_track
from tests.effector_test_helpers import MockCameraDriver, effector_manager, heard_track, register_ptz_node, stored_alert

_FOLLOW = "follow_with_camera"
# The rate limit uses the wall clock and the test the monotonic one.
_CLOCK_STEP_SECONDS = 0.002


class _Camera(MockCameraDriver):
    def __init__(self) -> None:
        super().__init__()
        # Of each aim: when the session last asked whether it may look, and when the aim came.
        self.asked_and_aimed_monotonic: list[tuple[float, float]] = []
        self.last_asked_monotonic = 0.0
        self.went_home = False

    async def execute(self, command) -> ExecutionResult:
        self.asked_and_aimed_monotonic.append((self.last_asked_monotonic, time.monotonic()))
        return await super().execute(command)

    async def go_home(self) -> None:
        self.went_home = True

    async def stop(self) -> None:
        return None


@pytest.fixture
async def scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cameras: dict[str, _Camera] = {}

    def _build(spec, *, snapshot_dir):
        return cameras.setdefault(spec.id, _Camera())

    monkeypatch.setattr(registry_module, "_build_driver", _build)
    manager, storage, _ = await effector_manager(tmp_path, min_slew_interval_seconds=0.0, slew_dwell_seconds=0.02)
    manager._config.follow = replace(manager._config.follow, reaim_interval_seconds=0.1)
    for node_id in ("cam-1", "cam-2"):
        await register_ptz_node(manager, storage, node_id, host="192.0.2.1")
    service = AlertActionService(
        storage=lambda: storage, handlers=[CameraFollowAction(storage=lambda: storage, manager=lambda: manager)]
    )
    yield service, manager, storage, cameras
    await manager.stop()
    await service.finish()
    await storage.close()


async def _put_track(storage, bearing_deg: float, track_id: str = "trk-1") -> None:
    position_m = (20.0 * math.sin(math.radians(bearing_deg)), 20.0 * math.cos(math.radians(bearing_deg)), 0.0)
    detection = {"id": f"det-{track_id}-{time.time_ns()}"}
    await store_located_track(storage, id=track_id, first_seen_ns=1, position_m=position_m, detection=detection)


async def _follow(service, storage, alert_id: str, track_id: str, camera_id: str = "cam-1") -> dict:
    await _put_track(storage, 0.0, track_id)
    await store_alert(storage, alert_id, track_id=track_id, heard=evidence())
    return await service.run(alert_id, _FOLLOW, camera_id)


async def _ending(service, alert_id: str) -> tuple:
    async with asyncio.timeout(5.0):
        while (row := (await service.describe(alert_id))["history"][0])["running"]:
            await asyncio.sleep(0.01)
    return row["status"], row["failure_class"], row["detail"]


async def _until(condition) -> None:
    async with asyncio.timeout(5.0):
        while not condition():
            await asyncio.sleep(0.005)


async def _walk(storage, steps: int, step_deg: float) -> None:
    for step in range(1, steps + 1):
        await _put_track(storage, step * step_deg)
        await asyncio.sleep(0.02)


@pytest.mark.parametrize(
    ("reaim_seconds", "camera_seconds", "expected_seconds"), [(0.3, 0.0, 0.3), (0.05, 0.3, 0.3)], ids=["interval", "rate limit"]
)
async def test_it_is_no_faster_than_its_interval_and_the_cameras_rate_limit(
    scene, monkeypatch, reaim_seconds: float, camera_seconds: float, expected_seconds: float
) -> None:
    service, manager, storage, cameras = scene
    seconds_until_next_slew = manager.seconds_until_next_slew

    def _asked(node_id: str) -> float:
        cameras[node_id].last_asked_monotonic = time.monotonic()
        return seconds_until_next_slew(node_id)

    monkeypatch.setattr(manager, "seconds_until_next_slew", _asked)
    manager._config.min_slew_interval_seconds = camera_seconds
    manager._config.follow = replace(manager._config.follow, reaim_interval_seconds=reaim_seconds)
    assert (await _follow(service, storage, "alr-1", "trk-1"))["running"] is True
    await _walk(storage, 50, 10.0)
    aims = cameras["cam-1"].asked_and_aimed_monotonic
    # Both limits count from after the question. From one arrival to the next would be shorter
    # than the limit when a busy computer delays the first; from the question a delay only adds.
    gaps = [next_aimed - asked for (asked, _), (_, next_aimed) in zip(aims, aims[1:])]
    assert len(gaps) >= 2 and min(gaps) >= expected_seconds - _CLOCK_STEP_SECONDS


async def test_a_turn_too_small_to_matter_is_not_made(scene) -> None:
    service, _, storage, cameras = scene
    await _follow(service, storage, "alr-1", "trk-1")
    await _put_track(storage, 1.5)
    await asyncio.sleep(0.3)
    assert len(cameras["cam-1"].executed) == 1
    await _put_track(storage, 2.5)
    await _until(lambda: len(cameras["cam-1"].executed) == 2)


def _cue(node_id: str, alert_id: str, kind: CameraRequestKind = CameraRequestKind.CUE) -> CameraRequest:
    return CameraRequest(
        node_id=node_id, kind=kind, alert_id=alert_id, target_position_m=(0.0, -9.0, 0.0), heard_ns=time.time_ns()
    )


@pytest.mark.parametrize("kind", [CameraRequestKind.CUE, CameraRequestKind.CUE_AND_CAPTURE])
async def test_rule_cues_for_its_camera_are_skipped_and_others_are_not_affected(scene, kind) -> None:
    service, manager, storage, cameras = scene
    # So short that only Follow itself can be what keeps the cue away.
    manager._movements._manual_hold_seconds = 0.0
    await _follow(service, storage, "alr-1", "trk-1")
    for node_id, alert_id in (("cam-1", "cue-1"), ("cam-2", "cue-2")):
        await store_alert(storage, alert_id, status="sent")
        assert await manager.queue_request(_cue(node_id, alert_id, kind)) is None
    await _until(lambda: not manager._automatic_aim.busy_node_ids)
    skipped = await stored_alert(storage, "cue-1")
    assert (skipped["payload"]["failure_class"], skipped["payload"]["skipped"], skipped["status"]) == ("held_by_follow", True, "sent")
    assert (len(cameras["cam-1"].executed), len(cameras["cam-2"].executed)) == (1, 1)
    await asyncio.sleep(0.1)
    assert cameras["cam-1"].went_home is False
    assert manager._runtimes["cam-1"].movement.follow is not None, "a cue does not end it"


async def test_a_cue_in_its_safety_check_when_follow_begins_does_not_turn_the_camera(scene) -> None:
    service, manager, storage, cameras = scene
    manager._movements._manual_hold_seconds = 0.0
    asked, answer = asyncio.Event(), asyncio.Event()

    async def _held_open(target_m) -> set[str]:
        # Only the cue waits; the aim of Follow gets its answer at once.
        if not asked.is_set():
            asked.set()
            await answer.wait()
        return set()

    manager._target_zone_resolver = _held_open
    manager._runtimes["cam-1"].spec.safety.no_go_zone_ids = ["neighbor"]
    cue = asyncio.create_task(manager.slew_to_target("cam-1", (0.0, -9.0, 0.0), owner=MovementOwner.AUTOMATIC))
    await asyncio.wait_for(asked.wait(), 5.0)
    follow = asyncio.create_task(_follow(service, storage, "alr-1", "trk-1"))
    await _until(lambda: manager._runtimes["cam-1"].movement.follow is not None)
    answer.set()
    assert (await cue).failure_class == "replaced_by_follow"
    assert (await follow)["running"] is True
    assert len(cameras["cam-1"].executed) == 1


async def test_follow_calls_off_the_home_return_that_a_cue_left_behind(scene) -> None:
    service, manager, storage, cameras = scene
    # So long that it is still waiting when Follow begins, however busy the computer is.
    manager._config.slew_dwell_seconds = 60.0
    await store_alert(storage, "cue-1", status="sent")
    await manager.queue_request(_cue("cam-1", "cue-1"))
    await _until(lambda: not manager._automatic_aim.busy_node_ids)
    home_return = manager._runtimes["cam-1"].home_return_task
    assert home_return is not None and not home_return.done()
    await _follow(service, storage, "alr-1", "trk-1")
    await _until(home_return.done)
    assert home_return.cancelled() and manager._runtimes["cam-1"].home_return_task is None
    assert cameras["cam-1"].went_home is False


@pytest.mark.parametrize("kind", [CameraRequestKind.CUE, CameraRequestKind.CUE_AND_CAPTURE])
@pytest.mark.parametrize("ends", ["stop", "track lost"])
async def test_a_cue_that_finishes_while_follow_begins_never_sends_the_camera_home(scene, monkeypatch, kind, ends) -> None:
    """The cue learns only after Follow began that its own move is done, and plans its home return then."""
    service, manager, storage, cameras = scene
    # So short that nothing but the order of the requests keeps the camera from going home.
    manager._movements._manual_hold_seconds = 0.0
    run, runtime = manager._movements.run, manager._runtimes["cam-1"]

    async def _follow_begins_before_the_cue_goes_on(state, owner, *args, **kwargs):
        result = await run(state, owner, *args, **kwargs)
        if owner == MovementOwner.AUTOMATIC and not cameras["cam-1"].went_home and state.follow is None and not begun:
            begun.append(True)
            assert (await _follow(service, storage, "alr-1", "trk-1"))["running"] is True
            if ends == "stop":
                await manager.stop_movement("cam-1")
            else:
                await storage.upsert_track(heard_track(id="trk-1", status="dropped"))
            await _until(lambda: state.follow is None)
        return result

    begun: list[bool] = []
    monkeypatch.setattr(manager._movements, "run", _follow_begins_before_the_cue_goes_on)
    await store_alert(storage, "cue-1", status="sent")
    await manager.queue_request(_cue("cam-1", "cue-1", kind))
    await _until(lambda: begun and not manager._automatic_aim.busy_node_ids)
    if runtime.home_return_task is not None:
        await asyncio.wait({runtime.home_return_task}, timeout=5.0)
    await asyncio.sleep(0.1)
    assert cameras["cam-1"].went_home is False


async def test_a_home_return_that_is_about_to_turn_gives_way_to_follow(scene, monkeypatch) -> None:
    """Follow begins between the last check of the home return and its first command."""
    service, manager, storage, cameras = scene
    manager._movements._manual_hold_seconds = 0.0
    start, sessions = manager._movements._start, []
    await _put_track(storage, 0.0)

    async def _where() -> tuple[float, float, float]:
        return (0.0, 20.0, 0.0)

    async def _follow_begins(state, owner, *args, **kwargs):
        task = await start(state, owner, *args, **kwargs)
        # The first automatic movement is the cue, the second one its home return.
        if owner == MovementOwner.AUTOMATIC and cameras["cam-1"].executed and not sessions:
            sessions.append(
                manager.start_follow(
                    "cam-1", permit=manager.movement_permit("cam-1"), subject=FollowSubject("trk-1"), locate=_where
                )
            )
        return task

    monkeypatch.setattr(manager._movements, "_start", _follow_begins)
    await store_alert(storage, "cue-1", status="sent")
    await manager.queue_request(_cue("cam-1", "cue-1"))
    await _until(lambda: sessions)
    assert (await sessions[0].first_aim).status == "COMPLETED"
    assert cameras["cam-1"].went_home is False


async def test_a_second_follow_replaces_the_first(scene) -> None:
    service, manager, storage, cameras = scene
    await _follow(service, storage, "alr-1", "trk-1")
    assert (await _follow(service, storage, "alr-2", "trk-2"))["running"] is True
    assert await _ending(service, "alr-1") == ("COMPLETED", None, "replaced_by_follow")
    already = len(cameras["cam-1"].executed)
    await _put_track(storage, 90.0, "trk-1")
    await asyncio.sleep(0.3)
    assert len(cameras["cam-1"].executed) == already, "the first track is not followed any more"
    await _put_track(storage, 45.0, "trk-2")
    await _until(lambda: len(cameras["cam-1"].executed) == already + 1)


async def test_the_same_follow_asked_for_again_is_not_started_twice(scene) -> None:
    service, manager, storage, cameras = scene
    await _follow(service, storage, "alr-1", "trk-1")
    running = manager._runtimes["cam-1"].movement.follow
    again = await service.run("alr-1", _FOLLOW, "cam-1")
    assert (again["status"], again["failure_class"], again["running"]) == ("REJECTED", "already_running", False)
    assert manager._runtimes["cam-1"].movement.follow is running and running.status().active
    assert len(cameras["cam-1"].executed) == 1
    await manager.stop_movement("cam-1")
    assert (await service.run("alr-1", _FOLLOW, "cam-1"))["running"] is True, "it is over, so it may start again"


async def test_a_second_follow_that_is_not_possible_ends_the_first_as_a_refused_aim_does(scene) -> None:
    service, manager, storage, cameras = scene
    await _follow(service, storage, "alr-1", "trk-1")
    await storage.upsert_track(heard_track(id="gone", status="dropped"))
    await store_alert(storage, "alr-2", track_id="gone", heard=evidence())
    assert (await service.run("alr-2", _FOLLOW, "cam-1"))["failure_class"] == "track_lost"
    assert manager._runtimes["cam-1"].movement.follow is None
    assert await _ending(service, "alr-1") == ("COMPLETED", None, "replaced_by_follow")
    assert len(cameras["cam-1"].executed) == 1


async def test_two_cameras_follow_apart_from_each_other(scene) -> None:
    service, manager, storage, _ = scene
    await _follow(service, storage, "alr-1", "trk-1", "cam-1")
    await _follow(service, storage, "alr-2", "trk-2", "cam-2")
    await manager.stop_movement("cam-1")
    assert await _ending(service, "alr-1") == ("COMPLETED", None, "stopped")
    assert manager._runtimes["cam-2"].movement.follow is not None


async def test_an_error_while_it_looks_for_the_track_ends_it(scene, monkeypatch) -> None:
    service, manager, storage, cameras = scene
    await _follow(service, storage, "alr-1", "trk-1")

    async def _broken(track_id: str):
        raise TimeoutError

    monkeypatch.setattr(storage, "get_track", _broken)
    await _until(lambda: manager._runtimes["cam-1"].movement.follow is None)
    monkeypatch.undo()
    assert await _ending(service, "alr-1") == ("FAILED", "timeout", "followed_until_refused")
    assert len(cameras["cam-1"].executed) == 1


@pytest.mark.parametrize(
    ("alert", "reason"), [({"track_id": None}, "no_track"), ({"track_id": "gone"}, "track_lost")]
)
async def test_without_a_live_track_it_is_not_offered(scene, alert: dict, reason: str) -> None:
    service, _, storage, cameras = scene
    await storage.upsert_track(heard_track(id="gone", status="dropped"))
    await store_alert(storage, heard=evidence(), **alert)
    offers = (await service.describe("alr-1"))["actions"]
    assert [(offer["available"], offer["failure_class"]) for offer in offers] == [(False, reason)] * 2
    answer = await service.run("alr-1", _FOLLOW, "cam-1")
    assert (answer["status"], answer["failure_class"], answer["running"]) == ("REJECTED", reason, False)
    assert cameras["cam-1"].executed == []


@pytest.mark.parametrize(
    "field", ["effector_follow_reaim_interval_seconds", "effector_follow_time_limit_seconds", "effector_follow_minimum_turn_degrees"]
)
def test_the_settings_reach_it_and_must_be_numbers(field: str) -> None:
    config = Settings(**{field: 7.0}).effector_manager_config().follow
    assert getattr(config, field.removeprefix("effector_follow_")) == 7.0
    for unusable in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            Settings(**{field: unusable}).validate()
