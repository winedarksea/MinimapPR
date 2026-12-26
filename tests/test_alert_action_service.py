"""Alert actions below HTTP: ownership of the camera, halves that fail, records, tracks and Home Assistant."""

from __future__ import annotations

import asyncio
import json
import time
from functools import partial
from pathlib import Path

import pytest

from minimappr.core.alert_actions.camera_handler import CameraAlertActions
from minimappr.core.alert_actions.home_assistant_handler import HomeAssistantAlertActions
from minimappr.core.alert_actions.service import AlertActionService
from minimappr.core.effectors import registry as registry_module
from minimappr.core.effectors.automatic_aim import CameraRequest, CameraRequestKind
from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.hass.bridge import HassBridge
from tests.alert_action_helpers import (
    SECOND_NS,
    evidence,
    raw_alert,
    set_raw_payload,
    store_alert,
    store_located_track,
)
from tests.effector_test_helpers import (
    MockCameraDriver,
    effector_manager,
    heard_track,
    register_ptz_node,
    stored_alert,
)
from tests.fake_mqtt_broker import FakeMqttBroker
from tests.hass_helpers import build_test_bridge, hass_test_config

_PHOTO = "point_camera_and_save_photo"


class _Camera(MockCameraDriver):
    def __init__(self) -> None:
        super().__init__()
        self.started, self.release = asyncio.Event(), asyncio.Event()
        self.release.set()
        self.arrival: str | None = None
        self.during_arrival = None
        self.photo_error: Exception | None = None
        self.went_home = False

    async def execute(self, command) -> ExecutionResult:
        self.executed.append(command)
        self.started.set()
        await self.release.wait()
        return ExecutionResult(status="COMPLETED")

    async def wait_for_arrival(self) -> str | None:
        if self.during_arrival is not None:
            await self.during_arrival()
        return self.arrival

    async def snapshot(self, *, dest_path: Path) -> Path:
        if self.photo_error is not None:
            raise self.photo_error
        return await super().snapshot(dest_path=dest_path)

    async def go_home(self) -> None:
        self.went_home = True

    async def stop(self) -> None:
        return None


@pytest.fixture
async def scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    camera = _Camera()
    monkeypatch.setattr(registry_module, "_build_driver", lambda spec, *, snapshot_dir: camera)
    manager, storage, _ = await effector_manager(tmp_path, min_slew_interval_seconds=0.0, slew_dwell_seconds=0.02)
    await register_ptz_node(manager, storage, "cam-1", host="192.0.2.1")
    service = AlertActionService(
        storage=lambda: storage,
        handlers=[CameraAlertActions(storage=lambda: storage, manager=lambda: manager)],
    )
    yield service, manager, storage, camera
    camera.release.set()
    await manager.stop()
    await storage.close()


async def _history(service: AlertActionService) -> list[dict]:
    return (await service.describe("alr-1"))["history"]


async def test_a_rules_cue_does_not_replace_it_and_the_camera_stays(scene) -> None:
    service, manager, storage, camera = scene
    await store_alert(storage, heard=evidence())
    assert (await service.run("alr-1", "point_camera", None))["status"] == "COMPLETED"
    await store_alert(storage, "cue", status="sent")
    cue = CameraRequest(
        node_id="cam-1", kind=CameraRequestKind.CUE, alert_id="cue", target_position_m=(0.0, 9.0, 0.0),
        heard_ns=time.time_ns(),
    )
    assert await manager.queue_request(cue) is None
    async with asyncio.timeout(5.0):
        while manager._automatic_aim.busy_node_ids:
            await asyncio.sleep(0.005)
    assert (await stored_alert(storage, "cue"))["payload"]["failure_class"] == "held_by_manual"
    await asyncio.sleep(0.1)
    assert (len(camera.executed), camera.went_home) == (1, False)


async def test_the_answer_says_which_half_failed(scene) -> None:
    service, manager, storage, camera = scene
    await store_alert(storage, heard=evidence())

    async def run() -> tuple:
        answer = await service.run("alr-1", _PHOTO, "cam-1")
        return answer["status"], answer["failure_class"], answer["detail"]

    camera.photo_error = TimeoutError()
    assert await run() == ("FAILED", "timeout", "aimed_without_still")
    camera.photo_error, camera.arrival = None, "arrival_unconfirmed"
    assert await run() == ("FAILED", "arrival_unconfirmed", "aimed_without_still")
    camera.arrival = None

    async def _someone_stops() -> None:
        await manager.stop_movement("cam-1")

    camera.during_arrival = _someone_stops
    assert await run() == ("FAILED", "superseded", "aimed_without_still")
    camera.during_arrival = None

    camera.started.clear()
    camera.release.clear()
    running = asyncio.create_task(service.run("alr-1", _PHOTO, "cam-1"))
    await camera.started.wait()
    await manager.stop_movement("cam-1")
    answer = await running
    assert (answer["status"], answer["failure_class"], answer["detail"]) == ("REJECTED", "stopped", "not_aimed")
    assert camera.snapshots == []


async def test_two_quick_identical_requests_make_one_movement(scene) -> None:
    service, _, storage, camera = scene
    await store_alert(storage, heard=evidence())
    camera.release.clear()
    first = asyncio.create_task(service.run("alr-1", "point_camera", None))
    await camera.started.wait()
    second = await service.run("alr-1", "point_camera", None)
    assert (second["status"], second["failure_class"]) == ("REJECTED", "already_running")
    newest, oldest = await _history(service)
    assert (newest["failure_class"], oldest["status"], oldest["running"]) == ("already_running", "UNFINISHED", True)
    camera.release.set()
    assert (await first)["status"] == "COMPLETED"
    assert len(camera.executed) == 1
    assert (await service.run("alr-1", "point_camera", None))["status"] == "COMPLETED", "no longer running"


async def test_a_caller_that_goes_away_leaves_a_finished_record(scene) -> None:
    service, _, storage, camera = scene
    await store_alert(storage, heard=evidence())
    camera.release.clear()
    caller = asyncio.create_task(service.run("alr-1", "point_camera", None))
    await camera.started.wait()
    caller.cancel()
    await asyncio.wait({caller})
    camera.release.set()
    await asyncio.gather(*service._tasks)
    (row,) = await _history(service)
    assert (row["status"], row["running"]) == ("COMPLETED", False)


async def test_a_crash_leaves_an_unfinished_record_and_a_failure_leaves_the_alert_alone(scene) -> None:
    service, _, storage, camera = scene
    await store_alert(storage, heard=evidence())
    before = await raw_alert(storage)
    camera.release.clear()
    caller = asyncio.create_task(service.run("alr-1", "point_camera", None))
    await camera.started.wait()
    (crashed,) = service._tasks
    crashed.cancel()
    await asyncio.wait({crashed, caller})
    (row,) = await _history(service)
    assert (row["status"], row["finished_ns"], row["running"]) == ("UNFINISHED", None, False)
    assert await raw_alert(storage) == before


@pytest.mark.parametrize("payload", ["", "{", "null", "[1]", '"text"', '{"evidence": []}', '{"evidence": "x"}'])
async def test_a_broken_payload_is_refused_and_kept_as_it_is(scene, payload: str) -> None:
    service, _, storage, camera = scene
    await store_alert(storage)
    await set_raw_payload(storage, payload)
    described = await service.describe("alr-1")
    assert {offer["failure_class"] for offer in described["actions"]} == {"evidence_unreadable"}
    assert (await service.run("alr-1", "point_camera", None))["failure_class"] == "evidence_unreadable"
    assert (await raw_alert(storage))["payload_json"] == payload
    assert camera.executed == []


@pytest.mark.parametrize(
    "track",
    [
        {"status": "dropped"},
        {"capability_tier": "classification_only"},
        {"last_seen_ns": time.time_ns() - 3600 * SECOND_NS},
    ],
)
async def test_a_track_that_is_not_live_is_not_aimed_at(scene, track: dict) -> None:
    service, _, storage, _ = scene
    await store_located_track(storage, **track)
    await store_alert(storage, track_id="trk-1", heard=evidence())
    answer = await service.run("alr-1", "point_camera", None)
    assert (answer["aimed_at"]["basis"], answer["aimed_at"]["position_m"]) == ("where_heard", [10.0, 0.0, 2.0])


_HARDLY_MEASURED = {"localization_range_projection_mode": "range_refined", "localization_range_observability": 0.0}


async def _nothing_placed_it(storage) -> None:
    await storage.upsert_track(heard_track(status="confirmed"))


@pytest.mark.parametrize(
    "store_track",
    [
        pytest.param(_nothing_placed_it, id="no detection"),
        pytest.param(partial(store_located_track, range_mode="range_bearing_projected"), id="assumed"),
        pytest.param(partial(store_located_track, range_mode=None), id="not recorded"),
        pytest.param(partial(store_located_track, range_mode="a_new_mode"), id="unknown mode"),
        pytest.param(partial(store_located_track, detection={"feature_summary": _HARDLY_MEASURED}), id="hardly measured"),
        pytest.param(
            partial(store_located_track, detection={"timestamp_ns": time.time_ns() - 20 * SECOND_NS}),
            id="measured, then moved by something unrecorded",
        ),
    ],
)
async def test_a_track_is_a_place_only_if_its_distance_was_measured(scene, store_track) -> None:
    service, _, storage, camera = scene
    await store_track(storage)
    await store_alert(storage, "alr-1", track_id="trk-1", heard=evidence(range_projection_mode="range_bearing_projected"))
    assert (await service.run("alr-1", "point_camera", None))["failure_class"] == "bearing_origin_unknown"
    assert camera.executed == []
    await store_alert(storage, "alr-2", track_id="trk-1", heard=evidence())
    assert (await service.run("alr-2", "point_camera", None))["aimed_at"]["basis"] == "where_heard"


async def test_a_track_with_a_measured_distance_is_aimed_at(scene) -> None:
    service, _, storage, _ = scene
    await store_located_track(storage)
    await store_alert(storage, track_id="trk-1", heard=evidence())
    aimed_at = (await service.run("alr-1", "point_camera", None))["aimed_at"]
    assert (aimed_at["basis"], aimed_at["position_m"]) == ("live_track", [3.0, 4.0, 0.0])


_HUGE = "9" * 400


@pytest.mark.parametrize(
    "broken",
    [
        {"position_m": f"[{_HUGE},0,0]"},
        {"position_m": f"[0,-{_HUGE},0]"},
        {"position_m": f"[{'9' * 5000},0,0]"},
        {"position_m": "[1e300,0,0]"},
        {"position_m": "[NaN,0,0]"},
        {"event_time_ns": _HUGE},
        {"event_time_ns": f"-{_HUGE}"},
    ],
    ids=lambda broken: "".join(f"{key}={value[:6]}" for key, value in broken.items()),
)
async def test_a_number_out_of_all_bounds_is_unreadable(scene, broken: dict[str, str]) -> None:
    service, _, storage, camera = scene
    await store_alert(storage)
    fields = {key: json.dumps(value) for key, value in evidence().items()} | broken
    await set_raw_payload(storage, '{"evidence":{' + ",".join(f'"{key}":{value}' for key, value in fields.items()) + "}}")
    described = await service.describe("alr-1")
    assert {offer["failure_class"] for offer in described["actions"]} == {"evidence_unreadable"}
    assert (await service.run("alr-1", "point_camera", None))["failure_class"] == "evidence_unreadable"
    assert camera.executed == []


async def test_a_track_number_used_again_after_a_restart_is_not_the_alerts_track(scene) -> None:
    service, _, storage, _ = scene
    hour_ago_ns = time.time_ns() - 3600 * SECOND_NS
    await storage.upsert_track(heard_track(first_seen_ns=hour_ago_ns, last_seen_ns=hour_ago_ns))
    await store_alert(storage, timestamp_ns=hour_ago_ns, track_id="trk-1", heard=evidence(event_time_ns=hour_ago_ns))
    await store_located_track(storage, position_m=(-50.0, 0.0, 0.0))
    answer = await service.run("alr-1", "point_camera", None)
    assert (answer["aimed_at"]["basis"], answer["aimed_at"]["position_m"]) == ("where_heard", [10.0, 0.0, 2.0])


# --- Home Assistant ------------------------------------------------------------------------------


def _hass_service(storage, bridge: HassBridge | None, *, is_enabled: bool = True) -> AlertActionService:
    return AlertActionService(
        storage=lambda: storage,
        handlers=[HomeAssistantAlertActions(bridge=lambda: bridge, is_enabled=lambda: is_enabled)],
    )


async def _until(condition) -> None:
    async with asyncio.timeout(10.0):
        while not condition():
            await asyncio.sleep(0.01)


async def test_an_alert_is_published_once_through_the_bridge(scene, tmp_path: Path) -> None:
    pytest.importorskip("aiomqtt")
    _, _, storage, _ = scene
    await store_alert(storage, heard=evidence())
    before = await raw_alert(storage)
    with FakeMqttBroker() as broker:
        config = hass_test_config(tmp_path, mqtt_host="127.0.0.1", mqtt_port=broker.port, publish_interval_seconds=0.02)
        bridge = HassBridge(config=config)
        service = _hass_service(storage, bridge)
        refused = await service.run("alr-1", "send_to_home_assistant", None)
        assert (refused["failure_class"], refused["status"]) == ("bridge_not_connected", "REJECTED")
        await bridge.start()
        try:
            await _until(lambda: bridge.connection_state == "connected")
            assert (await service.describe("alr-1"))["actions"][0]["available"] is True
            sent = await service.run("alr-1", "send_to_home_assistant", None)
            assert (sent["status"], sent["detail"]) == ("COMPLETED", "handed_to_bridge")
            topic = bridge.mapper.topics.alert_event
            await _until(lambda: broker.count_for(topic) > 0)
            await asyncio.sleep(0.2)
            assert broker.count_for(topic) == 1, "the refused request was not kept for later"
        finally:
            await bridge.stop()
    assert await raw_alert(storage) == before


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [({"enabled": False}, "bridge_disabled"), ({"publish_events": False}, "bridge_events_off"), ({}, "bridge_not_connected")],
)
async def test_a_bridge_that_cannot_send_is_unavailable(scene, tmp_path, monkeypatch, overrides, reason: str) -> None:
    _, _, storage, _ = scene
    await store_alert(storage)
    bridge, transport = build_test_bridge(tmp_path, monkeypatch, **overrides)
    service = _hass_service(storage, bridge)
    (offer,) = (await service.describe("alr-1"))["actions"]
    assert (offer["available"], offer["failure_class"]) == (False, reason)
    assert (await service.run("alr-1", "send_to_home_assistant", None))["failure_class"] == reason
    assert transport.published == []


@pytest.mark.parametrize(("is_enabled", "reason"), [(True, "bridge_in_other_process"), (False, "bridge_disabled")])
async def test_a_process_without_the_bridge_says_so(scene, is_enabled: bool, reason: str) -> None:
    _, _, storage, _ = scene
    await store_alert(storage)
    service = _hass_service(storage, None, is_enabled=is_enabled)
    assert (await service.run("alr-1", "send_to_home_assistant", None))["failure_class"] == reason
