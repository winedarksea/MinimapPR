"""A camera that never answers must not delay detections (real fusion node, manager and driver)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.effectors import registry as registry_module
from minimappr.core.effectors.ptz_calibration_record import CameraPictureSettings, PtzCalibration
from minimappr.core.effectors.ptz_mount_calibration import MountModel
from minimappr.core.effectors.reolink_http import ReolinkHttpClient
from minimappr.core.effectors.reolink_ptz import ReolinkPtzDriver
from minimappr.core.fusion_node import FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationEngine
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import GeoPoint
from minimappr.runtime_bootstrap import _wire_effector_rules_handler
from tests.effector_test_helpers import effector_manager, heard_detection, ptz_node_spec
from tests.fake_reolink_camera import FAKE_CAMERA_PASSWORD, FakeReolinkCamera

# Far below any camera timeout, far above what the database needs.
_PIPELINE_LIMIT_SECONDS = 2.0
_CAMERA_M = (0.0, 0.0, 2.0)
_RULES = {
    "rules": [
        {
            "id": "look_at_people",
            "when": {"label_categories": ["human"]},
            "actions": [
                {"type": "cue_and_capture", "destination": "effector", "payload": {"node_id": "cam-1"}},
                {"type": "alert", "destination": "cop"},
            ],
        }
    ]
}


@pytest.fixture
async def scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    camera = FakeReolinkCamera()

    def _driver(spec, *, snapshot_dir):
        client = ReolinkHttpClient(
            host="192.0.2.1", port=80, username="admin", password=FAKE_CAMERA_PASSWORD, transport=camera.transport()
        )
        return ReolinkPtzDriver(effector_id=spec.id, client=client)

    monkeypatch.setattr(registry_module, "_build_driver", _driver)
    manager, storage, _ = await effector_manager(tmp_path)
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(json.dumps(_RULES), encoding="utf-8")
    settings = Settings(
        db_path=tmp_path / "effectors.db", snippet_dir=tmp_path / "snippets", rules_config_path=rules_path
    )
    live_events: list[dict] = []

    async def _live(payload: dict) -> None:
        live_events.append(payload)

    fusion = FusionNode(
        settings=settings,
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=2.0),
        localizer=LocalizationEngine(max_tau_s=0.02),
        classifier=None,  # type: ignore[arg-type]
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=_live,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    _wire_effector_rules_handler(fusion, manager)

    calibration = PtzCalibration(
        mount=MountModel(0.0, 0.0, 0.0, 0.0),
        camera_position_m=_CAMERA_M,
        zoom_counts=26,
        picture=CameraPictureSettings(True, True),
        created_ns=1,
        report={},
    )
    spec = ptz_node_spec("cam-1").model_copy(
        update={"position_m": _CAMERA_M, "capability_config": {"ptz_calibration": calibration.to_config()}}
    )
    await storage.insert_node_registration(spec, last_seen_ns=time.time_ns())
    await manager.register_node(await storage.get_node_by_id("cam-1"))
    yield fusion, manager, storage, camera, live_events
    camera.hang = False
    await manager.stop()
    await storage.close()


async def _camera_alerts(storage) -> list[dict]:
    return [alert for alert in await storage.list_alerts(limit=100) if alert["destination"] == "effector"]


@pytest.mark.asyncio
async def test_a_hung_camera_does_not_delay_detections(scene) -> None:
    fusion, manager, storage, camera, live_events = scene
    camera.hang = True

    async with asyncio.timeout(_PIPELINE_LIMIT_SECONDS):
        for number in range(5):
            detection = heard_detection(id=f"det-{number}", position_m=(5.0, 5.0, 3.0))
            await fusion._evaluate_and_dispatch_rules(detection, None)
            while not manager._runtimes["cam-1"].slewing:
                await asyncio.sleep(0.005)
    # Long enough for a camera that only needed a moment.
    await asyncio.sleep(0.3)

    assert [event["detection_id"] for event in live_events] == [f"det-{number}" for number in range(5)]
    alerts = await _camera_alerts(storage)
    assert len(alerts) == 5
    assert manager._runtimes["cam-1"].slewing, "the camera really is stuck in a move"
    # One is stuck, one waits, three were replaced.
    assert [alert["payload"].get("failure_class") for alert in alerts].count("superseded") == 3
    assert sum(alert["payload"].get("queued") is True and "status" not in alert["payload"] for alert in alerts) == 2


@pytest.mark.asyncio
async def test_the_outcome_survives_the_pipelines_own_note_on_the_alert(scene, monkeypatch) -> None:
    """The worker can finish before the pipeline stores what the handler returned."""
    fusion, manager, storage, _camera, _ = scene
    queue_request = manager.queue_request

    async def _queue_and_let_it_finish(request):
        refusal = await queue_request(request)
        async with asyncio.timeout(5.0):
            while manager._automatic_aim.busy_node_ids:
                await asyncio.sleep(0.005)
        return refusal

    monkeypatch.setattr(manager, "queue_request", _queue_and_let_it_finish)
    await manager.stop_movement("cam-1")
    await fusion._evaluate_and_dispatch_rules(heard_detection(position_m=(5.0, 5.0, 3.0)), None)

    (alert,) = await _camera_alerts(storage)
    assert (alert["status"], alert["payload"]["failure_class"]) == ("sent", "held_by_manual")
    assert alert["payload"]["delivered"] is False


@pytest.mark.asyncio
async def test_a_skipped_target_is_explained_on_its_alert(scene) -> None:
    fusion, _, storage, camera, _ = scene
    camera.commands.clear()
    await fusion._evaluate_and_dispatch_rules(heard_detection(reporting_modality="omni"), None)
    (alert,) = await _camera_alerts(storage)
    assert (alert["status"], alert["payload"]["failure_class"]) == ("sent", "placed_at_node")
    assert not [command for command, _ in camera.commands if command == "PtzCtrl"]


@pytest.mark.asyncio
async def test_an_answer_given_while_any_handler_runs_is_kept(scene) -> None:
    fusion, _, storage, _, _ = scene

    class _SlowHandler:
        async def handle(self, descriptor, *, alert_id=None, **event) -> dict:
            await storage.update_alert_status(alert_id=alert_id, status="dismissed", updated_ns=time.time_ns())
            return {"delivered": False}

    fusion.set_action_handler("effector", _SlowHandler())
    await fusion._evaluate_and_dispatch_rules(heard_detection(), None)
    (alert,) = await _camera_alerts(storage)
    assert (alert["status"], alert["payload"]["delivered"]) == ("dismissed", False)


@pytest.mark.asyncio
async def test_a_refusal_someone_must_fix_marks_the_alert_as_failed(scene) -> None:
    fusion, manager, storage, _, _ = scene
    await manager.clear_calibration("cam-1")
    await fusion._evaluate_and_dispatch_rules(heard_detection(position_m=(5.0, 5.0, 3.0)), None)
    async with asyncio.timeout(5.0):
        while manager._automatic_aim.busy_node_ids:
            await asyncio.sleep(0.005)
    (alert,) = await _camera_alerts(storage)
    assert (alert["status"], alert["payload"]["failure_class"]) == ("action_failed", "not_calibrated")


class _RaisingHandler:
    async def handle(self, descriptor, **_: object) -> dict:
        raise ConnectionError("no route to the camera")


@pytest.mark.asyncio
async def test_a_rule_action_that_raises_is_stored_as_failed_with_its_reason(scene) -> None:
    fusion, _, storage, _, _ = scene
    fusion.set_action_handler("effector", _RaisingHandler())
    await fusion._evaluate_and_dispatch_rules(heard_detection(), None)
    (alert,) = await _camera_alerts(storage)
    assert (alert["status"], alert["payload"]["error"]) == ("action_failed", "ConnectionError: no route to the camera")
