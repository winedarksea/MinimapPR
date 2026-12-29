"""Truth accuracy and moving sources: validation, storage, migration, bundle, scoring."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from minimappr.calibration.bundle import CalibrationBundle, build_ground_truth_payload, load_bundle, write_bundle_zip
from minimappr.calibration.ground_truth_events import parse_ground_truth_events, site_frame_from_manifest
from minimappr.models import CalibrationGroundTruthIn, CalibrationGroundTruthUpdate
from minimappr.sim.replay_gate_config import UncertaintyCoverageConfig
from minimappr.sim.replay_scoring import evaluate_bundle
from minimappr.sim.replay_uncertainty_coverage import coverage_sample_from_detection, measure_uncertainty_coverage
from minimappr.storage.db import Storage
from tests.test_calibration_ground_truth import SESSION_ID, _write_fake_artifact_dir

SITE_ORIGIN = {"lat": 45.0, "lon": -93.0, "alt_m": 250.0}
WAYPOINTS = [
    {"t_ns": 1_000_000_000, "lat": 45.0, "lon": -93.0, "alt_m": 280.0},
    {"t_ns": 3_000_000_000, "lat": 45.001, "lon": -93.0, "alt_m": 280.0},
]


def _input(**overrides) -> dict:
    body = {"label": "drone", "label_category": "drone", "start_ns": 1_000_000_000, "end_ns": 3_000_000_000}
    body.update(overrides)
    return body


def _static_input(**overrides) -> dict:
    return _input(lat=45.0005, lon=-93.0004, **overrides)


# ── Input validation ─────────────────────────────────────────────────────────

def test_static_and_moving_inputs_are_accepted():
    static = CalibrationGroundTruthIn(**_static_input(position_std_m=0.0))
    assert static.position_std_m == 0.0 and static.waypoints is None
    moving = CalibrationGroundTruthIn(**_input(waypoints=WAYPOINTS, position_std_m=3.0))
    assert [w.t_ns for w in moving.waypoints] == [1_000_000_000, 3_000_000_000]


@pytest.mark.parametrize("bad_std", [-0.1, float("inf"), float("nan")])
def test_position_std_must_be_finite_and_non_negative(bad_std):
    with pytest.raises(ValidationError):
        CalibrationGroundTruthIn(**_static_input(position_std_m=bad_std))
    with pytest.raises(ValidationError):
        CalibrationGroundTruthUpdate(position_std_m=bad_std)


@pytest.mark.parametrize(
    "waypoints",
    [
        [],
        WAYPOINTS[:1],
        [WAYPOINTS[0], WAYPOINTS[0]],
        [WAYPOINTS[1], WAYPOINTS[0]],
        [WAYPOINTS[0], {**WAYPOINTS[1], "lat": float("nan")}],
        [WAYPOINTS[0], {**WAYPOINTS[1], "lon": 181.0}],
        [WAYPOINTS[0], {**WAYPOINTS[1], "alt_m": float("inf")}],
    ],
)
def test_bad_waypoints_are_rejected(waypoints):
    with pytest.raises(ValidationError):
        CalibrationGroundTruthIn(**_input(waypoints=waypoints))
    with pytest.raises(ValidationError):
        CalibrationGroundTruthUpdate(waypoints=waypoints)


@pytest.mark.parametrize("extra", [{"lat": 45.0}, {"lon": -93.0}, {"source_node_id": "node-a"}])
def test_a_moving_source_cannot_also_state_a_fixed_position(extra):
    with pytest.raises(ValidationError):
        CalibrationGroundTruthIn(**_input(waypoints=WAYPOINTS, **extra))
    with pytest.raises(ValidationError):
        CalibrationGroundTruthUpdate(waypoints=WAYPOINTS, **extra)


@pytest.mark.parametrize("bad_std", [-1.0, float("nan"), "3", True])
def test_bundle_reader_rejects_a_bad_truth_accuracy(tmp_path, bad_std):
    _write_fake_artifact_dir(tmp_path / "artifact")
    payload = build_ground_truth_payload([_row()])
    payload["events"][0]["geometry"]["position_std_m"] = bad_std
    with pytest.raises(ValueError, match="position_std_m"):
        load_bundle(write_bundle_zip(tmp_path / "artifact", payload, tmp_path / "b.zip"))


# ── Storage and migration ────────────────────────────────────────────────────

def _row(**overrides) -> dict:
    row = {
        "id": "cgt-old", "session_id": SESSION_ID, "label": "drone", "label_category": "drone",
        "geometry_kind": "static", "lat": 45.0, "lon": -93.0, "alt_m": 250.0, "start_ns": 0, "end_ns": 100, "notes": None,
    }
    row.update(overrides)
    return row


# The table exactly as databases created before truth accuracy have it.
PREVIOUS_GROUND_TRUTH_TABLE = """
CREATE TABLE calibration_ground_truth (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES capture_sessions(session_id) ON DELETE CASCADE,
    label TEXT NOT NULL, label_category TEXT NOT NULL DEFAULT 'unknown',
    geometry_kind TEXT NOT NULL DEFAULT 'static', lat REAL, lon REAL, alt_m REAL,
    source_node_id TEXT, trajectory_json TEXT, start_ns INTEGER NOT NULL, end_ns INTEGER NOT NULL,
    notes TEXT, created_ns INTEGER NOT NULL, updated_ns INTEGER NOT NULL
)
"""


def test_migrating_a_populated_database_keeps_rows_with_null_accuracy(tmp_path):
    db_path = tmp_path / "old.db"
    connection = sqlite3.connect(db_path)
    connection.execute(PREVIOUS_GROUND_TRUTH_TABLE)
    connection.execute(
        "INSERT INTO calibration_ground_truth VALUES "
        "('cgt-old','s','drone','drone','static',45.0,-93.0,250.0,NULL,NULL,0,100,'kept',1,2)"
    )
    connection.commit()
    connection.close()

    async def _open_and_read() -> list[dict]:
        storage = Storage(db_path)
        await storage.initialize()
        try:
            return await storage.list_calibration_ground_truth("s")
        finally:
            await storage.close()

    for _ in range(2):  # an upgrade, then an ordinary restart
        rows = asyncio.run(_open_and_read())
        assert len(rows) == 1
        assert rows[0]["position_std_m"] is None
        assert (rows[0]["notes"], rows[0]["lat"], rows[0]["created_ns"], rows[0]["updated_ns"]) == ("kept", 45.0, 1, 2)
    geometry = build_ground_truth_payload(rows)["events"][0]["geometry"]
    assert geometry == {"type": "static", "position_geo": {"lat": 45.0, "lon": -93.0, "alt_m": 250.0}}


def test_storage_switches_between_static_and_moving(tmp_path):
    async def _exercise() -> None:
        storage = Storage(tmp_path / "gt.db")
        await storage.initialize()
        try:
            db = storage._require_db()
            await db.execute("PRAGMA foreign_keys=OFF")
            row = await storage.insert_calibration_ground_truth(
                session_id="s", label="drone", label_category="drone", lat=None, lon=None, alt_m=None,
                start_ns=0, end_ns=10, source_node_id=None, waypoints=WAYPOINTS, position_std_m=2.5,
            )
            assert (row["geometry_kind"], row["lat"], row["position_std_m"]) == ("trajectory", None, 2.5)

            # One coordinate alone cannot turn a path back into a point.
            with pytest.raises(ValueError, match="lat and lon"):
                await storage.update_calibration_ground_truth(row["id"], {"lat": 45.0})
            static = await storage.update_calibration_ground_truth(row["id"], {"lat": 45.0, "lon": -93.0})
            assert (static["geometry_kind"], static["trajectory_json"], static["alt_m"]) == ("static", None, 0.0)
            assert static["position_std_m"] == 2.5

            await storage.update_calibration_ground_truth(row["id"], {"source_node_id": "node-a"})
            moving = await storage.update_calibration_ground_truth(row["id"], {"waypoints": WAYPOINTS})
            assert moving["geometry_kind"] == "trajectory"
            assert (moving["lat"], moving["lon"], moving["alt_m"], moving["source_node_id"]) == (None, None, None, None)
        finally:
            await storage.close()

    asyncio.run(_exercise())


# ── Scoring ──────────────────────────────────────────────────────────────────

def _bundle(truth_position_m, position_std_m=None) -> CalibrationBundle:
    geometry = {"type": "static", "position_m": list(truth_position_m)}
    if position_std_m is not None:
        geometry["position_std_m"] = position_std_m
    event = {
        "event_id": "e1", "label": "drone", "label_category": "drone", "geometry": geometry,
        "start_ns": 1_000_000_000, "end_ns": 3_000_000_000,
    }
    manifest = {"site": {"origin": SITE_ORIGIN}, "nodes": [{"node_id": "n", "position_m": [0.0, 0.0, 0.0]}]}
    return CalibrationBundle(
        zip_path=Path("unused"), manifest=manifest, events=[event], expectations=None, detections=[]
    )


def _detection(position_m) -> dict:
    return {
        "timestamp_ns": 2_000_000_000, "label": "drone", "label_category": "drone",
        "position_m": list(position_m), "feature_summary": {"resolved_algorithm": "srp"},
    }


TIGHT_LOCALIZATION = {
    "localization": {
        "max_median_position_error_m": 2.0, "max_p90_position_error_m": 2.0,
        "per_algorithm": {"srp": {"max_median_position_error_m": 2.0}},
    }
}


def test_position_limits_widen_by_the_truth_accuracy():
    detections = [_detection([15.0, 0.0, 0.0])]  # 5 m from the stated truth
    unstated = evaluate_bundle(detections, _bundle([10.0, 0.0, 0.0]), TIGHT_LOCALIZATION)
    assert len([e for e in unstated.errors if "position error" in e]) == 3
    assert "median position error 5.0 m above 2.0 m" in unstated.errors
    exact = evaluate_bundle(detections, _bundle([10.0, 0.0, 0.0], 0.0), TIGHT_LOCALIZATION)
    assert exact.errors == unstated.errors

    covered = evaluate_bundle(detections, _bundle([10.0, 0.0, 0.0], 3.0), TIGHT_LOCALIZATION)
    assert not [e for e in covered.errors if "position error" in e]
    assert covered.median_position_error_m == pytest.approx(5.0)  # the reported error stays measured

    still_wrong = evaluate_bundle(detections, _bundle([10.0, 0.0, 0.0], 1.0), TIGHT_LOCALIZATION)
    assert len([e for e in still_wrong.errors if "position error" in e]) == 3

    ignored = {"localization": {**TIGHT_LOCALIZATION["localization"], "truth_position_std_multiplier": 0.0}}
    assert evaluate_bundle(detections, _bundle([10.0, 0.0, 0.0], 3.0), ignored).errors == unstated.errors


def test_far_field_bearing_limit_widens_by_the_truth_accuracy():
    limits = {"localization": {"far_field": {"max_median_bearing_error_deg": 1.0}}}
    detections = [_detection([200.0, 10.0, 0.0])]  # 2.9 degrees off a 200 m truth
    unstated = evaluate_bundle(detections, _bundle([200.0, 0.0, 0.0]), limits)
    assert any("bearing error" in e for e in unstated.errors)
    covered = evaluate_bundle(detections, _bundle([200.0, 0.0, 0.0], 8.0), limits)  # 2.3 degrees of slack
    assert not any("bearing error" in e for e in covered.errors)


def _coverage(truth_position_std_m, variance_m2: float = 1.0):
    covariance = (np.eye(3) * variance_m2).tolist()
    rng = np.random.default_rng(3)
    # Errors drawn from the solver's 1 m plus a 3 m truth error.
    errors = rng.normal(0.0, np.sqrt(1.0 + 3.0**2), size=(60, 3))
    samples = [
        coverage_sample_from_detection(
            1, {"position_m": error.tolist(), "position_covariance_m2": covariance}, (0.0, 0.0, 0.0), truth_position_std_m
        )
        for error in errors
    ]
    return measure_uncertainty_coverage(samples, [1], UncertaintyCoverageConfig())


def test_coverage_includes_the_truth_accuracy():
    assert _coverage(None).verdict == "under_covered"
    assert _coverage(0.0).covered_count == _coverage(None).covered_count
    assert _coverage(3.0).verdict == "consistent"


def test_truth_accuracy_does_not_rescue_a_degenerate_covariance():
    report = _coverage(3.0, variance_m2=0.0)
    assert report.invalid_covariance_count == 60 and report.covered_count == 0


def test_parsed_event_exposes_truth_accuracy():
    frame = site_frame_from_manifest({"site": {"origin": SITE_ORIGIN}})
    events = build_ground_truth_payload([_row(position_std_m=1.5), _row(id="b", position_std_m=None)])["events"]
    assert [e.position_std_m for e in parse_ground_truth_events(events, frame)] == [1.5, None]


@pytest.mark.parametrize("multiplier", [float("nan"), float("inf"), -1.0])
def test_a_multiplier_that_would_switch_the_limits_off_is_refused(multiplier) -> None:
    limits = {"localization": {**TIGHT_LOCALIZATION["localization"], "truth_position_std_multiplier": multiplier}}
    with pytest.raises(ValueError, match="truth_position_std_multiplier"):
        evaluate_bundle([_detection([12.0, 0.0, 0.0])], _bundle([10.0, 0.0, 0.0]), limits)
