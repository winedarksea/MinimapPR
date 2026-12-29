"""Round trip of truth accuracy and moving sources: API -> database -> bundle -> reader -> scoring."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from minimappr.calibration.bundle import load_bundle
from minimappr.calibration.ground_truth_events import parse_ground_truth_events, site_frame_from_manifest
from minimappr.main import app
from minimappr.sim.replay_scoring import evaluate_bundle
from tests.test_calibration_ground_truth import SESSION_ID, _configure_env, _seed_calibration_session
from tests.test_ground_truth_accuracy_and_trajectories import WAYPOINTS, _input, _static_input

GROUND_TRUTH_URL = f"/api/v1/calibration/{SESSION_ID}/ground-truth"


def test_round_trip_to_scoring(monkeypatch, tmp_path):
    db_path = _configure_env(monkeypatch, tmp_path)
    _seed_calibration_session(db_path, tmp_path / "artifacts" / f"{SESSION_ID}_calibration")

    with TestClient(app) as client:
        static = client.post(GROUND_TRUTH_URL, json=_static_input(position_std_m=4.0, end_ns=3_000_000_000))
        assert static.status_code == 200, static.text
        assert (static.json()["position_std_m"], static.json()["waypoints"]) == (4.0, None)
        moving = client.post(GROUND_TRUTH_URL, json=_input(waypoints=WAYPOINTS, position_std_m=3.0, start_ns=1_000_000_001))
        assert moving.status_code == 200, moving.text
        assert moving.json()["geometry_kind"] == "trajectory"
        assert moving.json()["waypoints"] == WAYPOINTS
        assert moving.json()["lat"] is None
        listed = client.get(GROUND_TRUTH_URL).json()
        assert [event["position_std_m"] for event in listed] == [4.0, 3.0]

        assert client.post(GROUND_TRUTH_URL, json=_static_input(position_std_m=-1)).status_code == 422
        assert client.post(GROUND_TRUTH_URL, json=_input(waypoints=WAYPOINTS[:1])).status_code == 422
        event_url = f"/api/v1/calibration/ground-truth/{moving.json()['event_id']}"
        assert client.patch(event_url, json={"lat": 45.0}).status_code == 422
        patched = client.patch(event_url, json={"position_std_m": 2.0})
        assert patched.status_code == 200
        assert (patched.json()["position_std_m"], patched.json()["waypoints"]) == (2.0, WAYPOINTS)

        cleared = client.patch(f"/api/v1/calibration/ground-truth/{static.json()['event_id']}", json={"position_std_m": None})
        assert (cleared.status_code, cleared.json()["position_std_m"]) == (200, None)
        restored = client.patch(f"/api/v1/calibration/ground-truth/{static.json()['event_id']}", json={"position_std_m": 4.0})
        assert restored.json()["position_std_m"] == 4.0

        bundle_path = tmp_path / "bundle.zip"
        bundle_path.write_bytes(client.get(f"/api/v1/calibration/{SESSION_ID}/bundle").content)

    bundle = load_bundle(bundle_path)
    static_event, moving_event = parse_ground_truth_events(bundle.events, site_frame_from_manifest(bundle.manifest))
    assert (static_event.position_std_m, moving_event.position_std_m) == (4.0, 2.0)
    assert bundle.events[1]["geometry"]["type"] == "trajectory"
    assert [t for t, _ in moving_event.waypoints_local_m] == [w["t_ns"] for w in WAYPOINTS]
    midpoint = moving_event.position_at(2_000_000_000)
    assert midpoint[1] == pytest.approx(55.6, abs=0.5)  # halfway along 0.001 degrees of latitude
    assert midpoint[2] == pytest.approx(30.0)

    # A detection 3 m above the path passes a 2 m limit only through the 2 m truth accuracy.
    bundle.events = bundle.events[1:]
    detection = {
        "timestamp_ns": 2_000_000_000, "label": "drone", "label_category": "drone",
        "position_m": (midpoint + [0.0, 0.0, 3.0]).tolist(),
    }
    limits = {"localization": {"max_median_position_error_m": 2.0, "max_p90_position_error_m": 2.0}}
    assert not [e for e in evaluate_bundle([detection], bundle, limits).errors if "position error" in e]
    del bundle.events[0]["geometry"]["position_std_m"]
    assert [e for e in evaluate_bundle([detection], bundle, limits).errors if "position error" in e]


@pytest.mark.parametrize("raw_value", ["NaN", "Infinity"])
def test_non_finite_accuracy_from_the_wire_is_rejected(monkeypatch, tmp_path, raw_value):
    db_path = _configure_env(monkeypatch, tmp_path)
    _seed_calibration_session(db_path, tmp_path / "artifacts" / f"{SESSION_ID}_calibration")
    body = (
        '{"label":"drone","lat":45.0,"lon":-93.0,"start_ns":1,"end_ns":2,"position_std_m":' + raw_value + "}"
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(GROUND_TRUTH_URL, content=body, headers={"content-type": "application/json"})
        assert response.status_code >= 400
        assert client.get(GROUND_TRUTH_URL).json() == []
