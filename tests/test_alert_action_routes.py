"""Alert actions over HTTP: the real server, the real Reolink driver and a fake camera."""

from __future__ import annotations

import functools
import time

import pytest
from fastapi.testclient import TestClient

from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.reolink_ptz import ReolinkPtzDriver
from minimappr.main import app
from tests.alert_action_helpers import SECOND_NS, evidence, raw_alert, store_alert, store_located_track
from tests.effector_test_helpers import heard_detection
from tests.fake_reolink_camera import FakeReolinkCamera
from tests.test_effector_routes import _node_body, camera, client  # noqa: F401

_CAMERA = "/api/v1/nodes/cam-1"
_ACTIONS = "/api/v1/alerts/alr-1/actions"
_POINT = {"action": "point_camera"}
_ZONE = {
    "id": "neighbor",
    "name": "Neighbor",
    "zone_type": "alert_zone",
}


@pytest.fixture(params=["combined"])
def process_role(request, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", request.param)
    return request.param


@pytest.fixture
def turns(monkeypatch: pytest.MonkeyPatch, process_role: str, camera: FakeReolinkCamera) -> list[tuple[int, int]]:  # noqa: F811
    """Every turn the driver was told to make. The motor loop has its own tests."""
    made: list[tuple[int, int]] = []

    async def _turn(self, pan_counts: int, tilt_counts: int) -> None:
        made.append((pan_counts, tilt_counts))
        camera.position["Ppos"], camera.position["Tpos"] = pan_counts, tilt_counts
        # Each real turn ends with it. It also makes the status forget what was read during the turn.
        await self.stop()

    monkeypatch.setattr(ReolinkPtzDriver, "turn_to_counts", _turn)
    monkeypatch.setattr(MotorCountMonitor, "observe", lambda self, position, *, asked, answered: False)
    return made


@pytest.fixture
def server(turns, client: TestClient) -> TestClient:  # noqa: F811
    """With one calibrated camera at the origin and a microphone 10 m north of it."""
    assert client.post("/api/v1/nodes", json=_node_body()).status_code == 201
    microphone = {"id": "mic-1", "node_type": "point", "position_m": [0.0, 10.0, 2.0], "sensor_offsets_m": [[0, 0, 0]]}
    assert client.post("/api/v1/nodes", json=microphone).status_code == 201
    pointed = client.post(f"{_CAMERA}/effector/calibration/pointed-at", json={"point": [0.0, 5.0]})
    assert pointed.status_code == 200, pointed.json()
    turns.clear()
    return client


def _stored(server: TestClient, call, *args, **kwargs):
    return server.portal.call(functools.partial(call, app.state.storage, *args, **kwargs))


def _storage(server: TestClient, method: str, *args, **kwargs):
    return server.portal.call(functools.partial(getattr(app.state.storage, method), *args, **kwargs))


def _comes_to_face(server: TestClient, bearing_deg: float) -> bool:
    """The status is refreshed in the background after a move."""
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        status = server.get(f"{_CAMERA}/effector/status").json()["status"]
        if status["bearing_deg"] == pytest.approx(bearing_deg, abs=1.0):
            return True
        time.sleep(0.02)
    return False


def _offers(server: TestClient) -> dict[str, dict]:
    return {offer["action"]: offer for offer in server.get(_ACTIONS).json()["actions"]}


@pytest.mark.parametrize("process_role", ["combined", "api"], indirect=True)
def test_a_live_track_is_aimed_at_where_it_is_now(server: TestClient, turns) -> None:
    _stored(server, store_located_track, position_m=(10.0, 0.0, 2.0), label="coyote")
    _stored(server, store_alert, track_id="trk-1", heard=evidence(position_m=[-10.0, 0.0, 2.0]))

    offer = _offers(server)["point_camera"]
    assert (offer["available"], offer["reason"], offer["label"]) == (True, None, "Point camera")
    answer = server.post(_ACTIONS, json=_POINT)

    assert (answer.status_code, answer.json()["status"], len(turns)) == (200, "COMPLETED", 1)
    aimed_at = answer.json()["aimed_at"]
    assert (aimed_at["basis"], aimed_at["track_id"], aimed_at["label"]) == ("live_track", "trk-1", "coyote")
    assert aimed_at["position_m"] == [10.0, 0.0, 2.0]
    assert _comes_to_face(server, 90.0), "east, where the track is; it was heard in the west"


def test_ten_minutes_later_it_points_to_where_it_was_heard(server: TestClient, turns) -> None:
    heard_ns = time.time_ns() - 600 * SECOND_NS
    _stored(server, store_alert, timestamp_ns=heard_ns, heard=evidence(event_time_ns=heard_ns))
    offer = _offers(server)["point_camera"]
    assert (offer["available"], offer["label"]) == (True, "Point to where it was heard")
    assert offer["aimed_at"]["age_seconds"] == pytest.approx(600.0, abs=20.0)

    answer = server.post(_ACTIONS, json={**_POINT, "target_id": "cam-1"})

    assert (answer.status_code, answer.json()["aimed_at"]["basis"], len(turns)) == (200, "where_heard", 1)
    assert _comes_to_face(server, 90.0)


@pytest.mark.parametrize(
    ("heard", "reason"),
    [
        (evidence(reporting_modality="omni", spatial_display_mode="node_only", position_m=None), "placed_at_node"),
        (evidence(spatial_display_mode="node_only"), "placed_at_node"),
        (evidence(spatial_display_mode="bearing_only"), "bearing_only_camera_far"),
        (evidence(range_projection_mode="range_bearing_projected"), "bearing_only_camera_far"),
        (evidence(range_projection_mode="prior_projected"), "bearing_only_camera_far"),
        (evidence(range_projection_mode=None), "distance_not_recorded"),
        ({k: v for k, v in evidence().items() if k != "range_projection_mode"}, "distance_not_recorded"),
        (evidence(range_projection_mode=["range_refined"]), "distance_not_recorded"),
        (evidence(range_projection_mode="range_bearing_projected", source_node_id="gone"), "bearing_origin_unknown"),
        (evidence(position_m=["a", 0, 0]), "evidence_unreadable"),
        (evidence(position_m=[1.0, 2.0]), "evidence_unreadable"),
        (evidence(event_time_ns="yesterday"), "evidence_unreadable"),
        (evidence(event_time_ns=time.time_ns() + 86_400 * SECOND_NS), "target_time_in_future"),
        (None, "no_position"),
    ],
)
def test_an_alert_that_was_not_located_moves_nothing(server: TestClient, turns, heard, reason: str) -> None:
    _stored(server, store_alert, heard=heard)
    before = _stored(server, raw_alert)
    offers = _offers(server)
    for action in ("point_camera", "point_camera_and_save_photo"):
        assert (offers[action]["available"], offers[action]["failure_class"]) == (False, reason)
        assert offers[action]["reason"].endswith(".") and reason not in offers[action]["reason"]

        answer = server.post(_ACTIONS, json={"action": action})
        assert (answer.status_code, answer.json()["failure_class"]) == (409, reason)

    assert turns == []
    assert _stored(server, raw_alert) == before
    history = server.get(_ACTIONS).json()["history"]
    assert [(row["status"], row["failure_class"]) for row in history] == [("REJECTED", reason)] * 2


def test_a_bearing_is_used_beside_the_microphone_that_heard_it(server: TestClient, turns) -> None:
    moved = server.patch("/api/v1/nodes/mic-1", json={"overrides": {"position_m": [0.0, 2.0, 2.0]}})
    assert moved.status_code == 200, moved.json()
    heard = evidence(range_projection_mode="range_bearing_projected", position_m=[10.0, 2.0, 2.0])
    _stored(server, store_alert, heard=heard)
    offered = _offers(server)["point_camera"]["aimed_at"]
    answer = server.post(_ACTIONS, json=_POINT).json()
    assert (answer["status"], len(turns)) == ("COMPLETED", 1)
    (row,) = server.get(_ACTIONS).json()["history"]
    for aimed_at in (offered, answer["aimed_at"], row["aimed_at"]):
        assert aimed_at["basis"] == "direction_heard"
        assert aimed_at["position_m"] is None, "the distance was assumed, so nobody knows the place"
        assert (aimed_at["heard_from_node_id"], aimed_at["bearing_deg"]) == ("mic-1", 90.0)


def test_a_bearing_to_the_microphone_itself_is_no_direction(server: TestClient, turns) -> None:
    server.patch("/api/v1/nodes/mic-1", json={"overrides": {"position_m": [0.0, 2.0, 2.0]}})
    heard = evidence(range_projection_mode="range_bearing_projected", position_m=[0.0, 2.0, 2.0])
    _stored(server, store_alert, heard=heard)
    assert _offers(server)["point_camera"]["failure_class"] == "placed_at_node"
    assert server.post(_ACTIONS, json=_POINT).json()["failure_class"] == "placed_at_node"
    assert turns == []


def test_without_a_camera_or_with_an_unknown_one_nothing_moves(turns, client: TestClient) -> None:  # noqa: F811
    _stored(client, store_alert, heard=evidence())
    assert _offers(client)["point_camera"]["failure_class"] == "no_camera"
    assert client.post(_ACTIONS, json=_POINT).json()["failure_class"] == "no_camera"
    for node_id in ("cam-1", "cam-2"):
        client.post("/api/v1/nodes", json=_node_body(id=node_id))
    assert client.post(_ACTIONS, json=_POINT).json()["failure_class"] == "camera_not_chosen"
    unknown = client.post(_ACTIONS, json={**_POINT, "target_id": "cam-9"}).json()
    assert (unknown["failure_class"], unknown["target_id"]) == ("unknown_camera", "cam-9")
    assert turns == []


def test_a_camera_without_a_position_is_not_moved(server: TestClient, turns, monkeypatch) -> None:
    _stored(server, store_alert, heard=evidence())
    app.state.effector_manager._runtimes["cam-1"].spec.position_m = None
    assert _offers(server)["point_camera"]["failure_class"] == "camera_position_unknown"
    assert server.post(_ACTIONS, json=_POINT).json()["failure_class"] == "camera_position_unknown"
    assert turns == []


def test_interlocks_refuse_with_the_same_reason_as_the_camera_routes(server: TestClient, turns) -> None:
    _stored(server, store_alert, heard=evidence())
    aim = {"target": [10.0, 0.0, 2.0]}

    server.patch(f"{_CAMERA}/safety", json={"require_arm_for_action": True})
    assert _offers(server)["point_camera"]["failure_class"] == "interlock:disarmed"
    refused = [server.post(_ACTIONS, json=_POINT), server.post(f"{_CAMERA}/effector/aim", json=aim)]
    assert [(r.status_code, r.json()["failure_class"]) for r in refused] == [(409, "interlock:disarmed")] * 2

    here = app.state.coordinate_frame.local_to_geo((10.0, 0.0, 2.0))
    d = 0.00005
    polygon = [[here.lat - d, here.lon - d], [here.lat - d, here.lon + d], [here.lat + d, here.lon + d], [here.lat + d, here.lon - d]]
    assert server.put("/api/v1/zones/neighbor", json={**_ZONE, "polygon_geo": polygon}).status_code < 300
    server.patch(f"{_CAMERA}/safety", json={"no_go_zone_ids": ["neighbor"]})
    assert _offers(server)["point_camera"]["failure_class"] == "interlock:no_go_zone"
    refused = [server.post(_ACTIONS, json=_POINT), server.post(f"{_CAMERA}/effector/aim", json=aim)]
    assert [(r.status_code, r.json()["failure_class"]) for r in refused] == [(409, "interlock:no_go_zone")] * 2
    assert turns == []

    server.patch(f"{_CAMERA}/safety", json={"min_action_interval_seconds": 60.0})
    assert server.post(_ACTIONS, json=_POINT).status_code == 200
    refused = [server.post(_ACTIONS, json=_POINT), server.post(f"{_CAMERA}/effector/aim", json=aim)]
    assert [(r.status_code, r.json()["failure_class"]) for r in refused] == [(409, "rate_limited")] * 2
    assert _offers(server)["point_camera"]["available"] is True, "over before anyone has chosen"
    server.patch(f"{_CAMERA}/safety", json={"no_go_zone_ids": ["neighbor"], "min_action_interval_seconds": 60.0})
    assert _offers(server)["point_camera"]["failure_class"] == "interlock:no_go_zone", "this one stays"
    assert len(turns) == 1

    recorded = [row["failure_class"] for row in server.get(_ACTIONS).json()["history"]]
    assert recorded == ["rate_limited", None, "interlock:no_go_zone", "interlock:disarmed"]


def test_an_uncalibrated_camera_is_offered_with_that_reason(turns, client: TestClient) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body())
    _stored(client, store_alert, heard=evidence())
    assert _offers(client)["point_camera"]["failure_class"] == "not_calibrated"
    assert client.post(_ACTIONS, json=_POINT).json()["failure_class"] == "not_calibrated"
    assert turns == []


def test_a_photo_is_saved_once_and_linked_to_the_action(server: TestClient, turns, tmp_path) -> None:
    _storage(server, "insert_detection", heard_detection(), snippet_path=None, snippet_expires_ns=None)
    _stored(server, store_alert, detection_id="det-1", heard=evidence())
    answer = server.post(_ACTIONS, json={"action": "point_camera_and_save_photo"}).json()
    assert (answer["status"], answer["detail"], len(turns)) == ("COMPLETED", None, 1)
    (artifact_id,) = answer["result_refs"]
    assert server.get(f"/api/v1/node-artifacts/{artifact_id}").status_code == 200
    assert len(list((tmp_path / "effector_snapshots").iterdir())) == 1
    assert _storage(server, "get_node_artifact", artifact_id)["detection_id"] == "det-1"
    (row,) = server.get(_ACTIONS).json()["history"]
    assert (row["result_refs"], row["target_id"], row["running"]) == ([artifact_id], "cam-1", False)


def test_unknown_alerts_and_actions_are_refused(server: TestClient, process_role, monkeypatch) -> None:
    assert server.get("/api/v1/alerts/gone/actions").status_code == 404
    assert server.post("/api/v1/alerts/gone/actions", json=_POINT).status_code == 404
    _stored(server, store_alert, heard=evidence())
    assert server.post(_ACTIONS, json={"action": "open_the_gate"}).status_code == 422
    # Would otherwise mean "the only camera".
    assert server.post(_ACTIONS, json={**_POINT, "camera_id": "cam-9"}).status_code == 422
    assert server.get(_ACTIONS).json()["history"] == []
    monkeypatch.setattr(app.state.settings, "process_role", "ingest")
    assert server.get(_ACTIONS).status_code == 404, "the ingest process has no cameras"
