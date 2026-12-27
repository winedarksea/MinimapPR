"""Calibration over HTTP: survey drawn tags, fit, aim at a point that was not used."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

pytest.importorskip("cv2")

from fastapi.testclient import TestClient

from minimappr.core.effectors import april_tag_survey, ptz_calibration_control
from minimappr.core.effectors.april_tag_survey import TagSurveyConfig, find_april_tags
from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.ptz_mount_calibration import MountModel
from minimappr.core.effectors.reolink_ptz import ReolinkPtzDriver
from tests.fake_reolink_camera import FAKE_FULL_JPEG, FakeReolinkCamera
from tests.ptz_tag_scene import TagScene
from tests.test_effector_routes import _node_body, client  # noqa: F401

_BASE = "/api/v1/nodes/cam-1/effector"
_CAMERA_M = (0.0, 0.0, 2.0)
_TAGS_M = {0: (0.5, 3.0, 1.9), 1: (4.0, 1.0, 2.6), 2: (1.5, -3.0, 1.6), 3: (-1.0, -4.0, 3.0), 4: (-3.5, 0.5, 2.2)}


class _SceneCamera(FakeReolinkCamera):
    """Shows the scene from wherever the driver turned to."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = TagScene(MountModel(130.0, 2.0, 3.0, -4.0), _CAMERA_M, _TAGS_M)

    async def _handle(self, request):
        response = await super()._handle(request)
        if response.content == FAKE_FULL_JPEG:
            response = type(response)(200, content=self.scene.jpeg(self.position["Ppos"], self.position["Tpos"]))
        return response

    def look_near(self, point_m) -> None:
        self.position["Ppos"], self.position["Tpos"] = self.scene.counts_near(point_m)


@pytest.fixture
def camera(monkeypatch: pytest.MonkeyPatch) -> _SceneCamera:
    camera = _SceneCamera()

    async def _turn(self, pan_counts: int, tilt_counts: int) -> None:
        camera.position["Ppos"], camera.position["Tpos"] = pan_counts, tilt_counts

    # The motor loop has its own tests.
    monkeypatch.setattr(ReolinkPtzDriver, "turn_to_counts", _turn)
    # These tests put the camera elsewhere at once, which is what the monitor looks for.
    monkeypatch.setattr(MotorCountMonitor, "observe", lambda self, position, *, asked, answered: False)
    monkeypatch.setattr(april_tag_survey.asyncio, "sleep", _no_wait(april_tag_survey.asyncio.sleep))
    return camera


def _no_wait(sleep):
    survey_delay = TagSurveyConfig().still_delay_seconds
    return lambda seconds, *rest: sleep(0 if seconds == survey_delay else seconds, *rest)


def _survey_all(client: TestClient, camera: _SceneCamera) -> dict:  # noqa: F811
    for tag_id, point_m in camera.scene.tags_m.items():
        camera.look_near(point_m)
        answer = client.post(f"{_BASE}/calibration/survey")
        assert answer.status_code == 200, answer.json()
        assert tag_id in answer.json()["state"]["recorded_tag_ids"]
    return answer.json()["state"]


def _measured(tags_m: dict) -> list[dict]:
    return [{"tag_id": tag_id, "position_m": list(point_m)} for tag_id, point_m in tags_m.items()]


def test_tags_calibrate_the_camera_so_it_hits_other_points(client: TestClient, camera: _SceneCamera) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    aim = {"target": [-2.0, 3.0, 2.5]}
    assert client.post(f"{_BASE}/aim", json=aim).json()["failure_class"] == "not_calibrated"
    assert _survey_all(client, camera)["calibration"] is None

    # A tag 60 cm from where it was measured is named, and nothing is saved.
    wrong = client.post(f"{_BASE}/calibration/fit", json={"tags": _measured({**_TAGS_M, 2: (0.0, -3.0, 2.6)})})
    assert (wrong.status_code, wrong.json()["failure_class"]) == (409, "measurements_disagree:2")
    assert wrong.json()["state"]["calibration"] is None

    fitted = client.post(f"{_BASE}/calibration/fit", json={"tags": _measured(_TAGS_M)})
    assert fitted.status_code == 200, fitted.json()
    report = fitted.json()["state"]["calibration"]["report"]
    assert report["method"] == "full" and report["aim_uncertainty_deg"] < 1.0
    assert client.get("/api/v1/nodes/cam-1").json()["capability_config"]["ptz_calibration"]["report"] == report

    assert client.post(f"{_BASE}/aim", json=aim).status_code == 200
    assert camera.scene.aim_error_deg(camera.position["Ppos"], camera.position["Tpos"], aim["target"]) < 0.6
    assert client.post(f"{_BASE}/aim", json={"target": list(_CAMERA_M)}).json()["failure_class"] in {
        "point_too_close",
        "rate_limited",
    }


def test_a_wider_lens_than_assumed_still_centers_every_tag(client: TestClient, camera: _SceneCamera) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    # Raised, because the first estimate of a tag at the lowest reach can fall below it.
    tags_m = {tag_id: (east, north, up + 0.4) for tag_id, (east, north, up) in _TAGS_M.items()}
    camera.scene = TagScene(camera.scene.mount, _CAMERA_M, tags_m, view_deg=90.0)
    _survey_all(client, camera)
    report = client.post(f"{_BASE}/calibration/fit", json={"tags": _measured(tags_m)}).json()["state"]
    assert report["calibration"]["report"]["rms_error_deg"] < 0.6


def test_offsets_from_the_camera_give_the_same_result(client: TestClient, camera: _SceneCamera) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    _survey_all(client, camera)
    offsets = {tag: tuple(p - c for p, c in zip(point, _CAMERA_M)) for tag, point in _TAGS_M.items()}
    mounts = [
        client.post(f"{_BASE}/calibration/fit", json=body).json()["state"]["calibration"]["mount"]
        for body in ({"tags": _measured(_TAGS_M)}, {"tags": _measured(offsets), "relative_to_camera": True})
    ]
    assert mounts[0] == pytest.approx(mounts[1])


def test_tape_heights_and_compass_calibrate_the_camera(client: TestClient, camera: _SceneCamera) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    _survey_all(client, camera)
    compass_errors = {0: 4.0, 1: -3.0, 2: 2.0, 3: -5.0, 4: 1.0}
    lens_height_m = 0.33
    tags = [
        {
            "tag_id": tag_id,
            "distance_m": math.dist(point, _CAMERA_M),
            "height_m": lens_height_m + point[2] - _CAMERA_M[2],
            "bearing_deg": math.degrees(math.atan2(point[0], point[1])) + compass_errors[tag_id],
        }
        for tag_id, point in _TAGS_M.items()
    ]
    pairs = [{"tag_ids": pair, "distance_m": math.dist(*(_TAGS_M[tag] for tag in pair))} for pair in ((0, 1), (1, 2), (3, 4))]
    body = {"lens_height_m": lens_height_m, "tags": tags, "tag_distances": pairs}
    fitted = client.post(f"{_BASE}/calibration/fit-tape", json=body)
    assert fitted.status_code == 200, fitted.json()
    report = fitted.json()["state"]["calibration"]["report"]
    assert (report["method"], report["doubtful_measurements"]) == ("full", [])
    assert client.post(f"{_BASE}/aim", json={"target": [-2.0, 3.0, 2.5]}).status_code == 200
    assert camera.scene.aim_error_deg(camera.position["Ppos"], camera.position["Tpos"], (-2.0, 3.0, 2.5)) < 2.0


def test_a_shifted_motor_count_is_caught_by_looking_at_a_tag(client: TestClient, camera: _SceneCamera) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    assert client.post(f"{_BASE}/calibration/check").json()["failure_class"] == "not_calibrated"
    _survey_all(client, camera)
    assert client.post(f"{_BASE}/calibration/fit", json={"tags": _measured(_TAGS_M)}).status_code == 200
    # From where no tag is in view it turns to one.
    camera.position["Tpos"] = 400
    checked = client.post(f"{_BASE}/calibration/check")
    assert (checked.status_code, checked.json()["state"]["checked_since_connect"]) == (200, True), checked.json()

    # The head looks where it did, but every count now means 20 degrees further left.
    camera.scene.mount = replace(camera.scene.mount, heading_deg=camera.scene.mount.heading_deg - 20.0)
    camera.look_near(_TAGS_M[1])
    shifted = client.post(f"{_BASE}/calibration/check").json()
    assert shifted["failure_class"] == "calibration_shifted", shifted
    aimed = client.post(f"{_BASE}/aim", json={"target": [0.0, 5.0, 2.0]})
    assert aimed.json()["failure_class"] == "calibration_outdated:motor_count"

    # Neither the tags recorded before the shift nor a new connection make it right again.
    refit = client.post(f"{_BASE}/calibration/fit", json={"tags": _measured(_TAGS_M)})
    assert refit.json()["failure_class"] == "position_jumped"
    transport = {**_node_body()["transport"], "port": 8081}
    assert client.patch("/api/v1/nodes/cam-1", json={"transport": transport}).status_code == 200
    assert client.get(f"{_BASE}/calibration").json()["outdated_by"] == ["motor_count"]
    camera.scene.mount = replace(camera.scene.mount, heading_deg=camera.scene.mount.heading_deg + 20.0)
    camera.look_near(_TAGS_M[1])
    assert client.post(f"{_BASE}/calibration/check").status_code == 200
    state = client.get(f"{_BASE}/calibration").json()
    assert (state["outdated_by"], state["calibration"]["motor_count_shifted"]) == ([], False)


def test_moving_the_camera_node_makes_the_calibration_outdated(client: TestClient, camera: _SceneCamera) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    pointed = client.post(f"{_BASE}/calibration/pointed-at", json={"point": [0.0, 5.0]})
    assert pointed.json()["state"]["calibration"]["report"]["method"] == "pointed_at"
    status = client.get(f"{_BASE}/status").json()["status"]
    client.patch("/api/v1/nodes/cam-1", json={"overrides": {"position_m": [1.0, 0.0, 2.0]}})
    assert client.get(f"{_BASE}/calibration").json()["outdated_by"] == ["camera_position"]
    aimed = client.post(f"{_BASE}/aim", json={"target": [0.0, 5.0, 2.0]})
    assert aimed.json()["failure_class"] == "calibration_outdated:camera_position"
    assert set(status) >= {"bearing_deg", "elevation_deg"}
    cleared = client.delete(f"{_BASE}/calibration").json()["state"]
    assert (cleared["calibration"], cleared["recorded_tag_ids"]) == (None, [])


def test_nothing_is_recorded_without_usable_tags(client: TestClient, camera: _SceneCamera) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    # This camera looks at most 8 degrees below its base.
    camera.scene.tags_m = {0: (0.5, 3.0, 0.8)}
    camera.look_near(camera.scene.tags_m[0])
    assert client.post(f"{_BASE}/calibration/survey").json()["failure_class"] == "tags_out_of_reach"
    camera.scene.tags_m = {}
    assert client.post(f"{_BASE}/calibration/survey").json()["failure_class"] == "no_tags_seen"
    unrecorded = client.post(f"{_BASE}/calibration/fit", json={"tags": _measured({3: _TAGS_M[3]})})
    assert unrecorded.json()["failure_class"] == "tags_not_recorded:3"
    twice = {"tags": _measured({3: _TAGS_M[3]}) * 2}
    assert client.post(f"{_BASE}/calibration/fit", json=twice).status_code == 422


def test_one_tag_at_an_impossible_height_is_refused(client: TestClient, camera: _SceneCamera) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    _survey_all(client, camera)
    east, north, up = _TAGS_M[0]
    # A height above the floor, entered as if measured from the camera.
    body = {"tags": [{"tag_id": 0, "position_m": [east, north, up]}], "relative_to_camera": True}
    assert client.post(f"{_BASE}/calibration/fit", json=body).json()["failure_class"] == "mount_tilt_implausible"


def test_pointing_reports_a_camera_that_does_not_answer(client: TestClient, camera: _SceneCamera) -> None:  # noqa: F811
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    camera.refused_commands.add("GetPtzCurPos")
    answer = client.post(f"{_BASE}/calibration/pointed-at", json={"point": [0.0, 5.0]})
    assert (answer.status_code, answer.json()["failure_class"]) == (409, "command_refused")


def test_a_count_shift_during_a_survey_discards_what_it_found(
    client: TestClient, camera: _SceneCamera, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    client.post("/api/v1/nodes", json=_node_body(position_m=list(_CAMERA_M)))
    survey = ptz_calibration_control.survey_tags_in_view

    async def _survey_with_shift(driver):
        result = await survey(driver)
        driver.count_epoch = object()  # As when the status poll sees the jump.
        return result

    monkeypatch.setattr(ptz_calibration_control, "survey_tags_in_view", _survey_with_shift)
    camera.look_near(_TAGS_M[0])
    answer = client.post(f"{_BASE}/calibration/survey").json()
    assert (answer["failure_class"], answer["state"]["recorded_tag_ids"]) == ("position_jumped", [])


def test_a_small_distant_tag_is_found_where_it_is() -> None:
    scene = TagScene(MountModel(0.0), (0.0, 0.0, 0.0), {7: (1.0, 9.0, 0.5)}, view_deg=62.0)
    (tag,) = find_april_tags(scene.jpeg(0, 60))
    assert tag.tag_id == 7
    assert (tag.x, tag.y) == pytest.approx((0.592, 0.418), abs=0.002)


def test_tag_sheets_are_a_pdf_with_one_page_per_tag() -> None:
    from scripts.make_april_tag_sheets import april_tag_pdf

    pdf = april_tag_pdf([0, 1, 2])
    assert pdf.startswith(b"%PDF-") and pdf.count(b"/Type /Page ") == 3
    table = int(pdf.rsplit(b"startxref\n", 1)[1].split()[0])
    assert pdf[table:].startswith(b"xref\n")
