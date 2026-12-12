"""Python <-> Rust parity of the height-constrained horizontal solve.

Python is the reference here: with ``MINIMAPPR_REGENERATE_HEIGHT_CONSTRAINED_FIXTURE``
set this test writes ``tests/fixtures/height_constrained_horizontal_parity_cases.json``
(inputs + Python outcome); otherwise it asserts Python still reproduces it. The
Rust test ``minimappr-core/src/height_constrained/parity_tests.rs`` asserts the
Rust port reproduces the same fixture.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from height_constrained_scenes import SCENES, SOUND_SPEED_MPS, draw_trial, solver_config
from minimappr.core.height_constrained_horizontal_geometry import PointNodePairTdoa, PointNodeSensor
from minimappr.core.height_constrained_horizontal_solve import solve_height_constrained_horizontal
from minimappr.core.height_constrained_localization import HeightConstrainedSolveRequest, point_node_inputs

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "height_constrained_horizontal_parity_cases.json"
REGENERATE_ENV_VAR = "MINIMAPPR_REGENERATE_HEIGHT_CONSTRAINED_FIXTURE"
RELATIVE_TOLERANCE = 1.0e-7
ABSOLUTE_TOLERANCE = 1.0e-9
# Two extra cases beyond the review-doc scenes: sources 20 km out, past the
# search ceiling. One leaves a near intersection beside the far one (bearing
# with a distinct alternative); the other only fits as a plane wave.
BEYOND_CEILING_SOURCES_M = {
    "beyond_ceiling_with_near_intersection": (18_000.0, -9_000.0, 3.0),
    "beyond_ceiling_plane_wave": (18_793.9, 6_840.4, 3.0),
}


def _case_inputs():
    cases = []
    for index, scene in enumerate(SCENES):
        cases.append((scene.name, scene, draw_trial(scene, np.random.default_rng(500 + index))))
    for name, source_m in BEYOND_CEILING_SOURCES_M.items():
        far_scene = replace(SCENES[-1], name=name, source_m=source_m)
        cases.append((far_scene.name, far_scene, draw_trial(far_scene, np.random.default_rng(900))))
    return cases


def _solve_inputs(scene, trial) -> tuple[list[PointNodeSensor], list[PointNodePairTdoa]]:
    sensor_ids = list(trial.surveyed_positions_m)
    sensors, pairs, _quality = point_node_inputs(
        ordered_sensor_ids=sensor_ids,
        sensor_positions=trial.surveyed_positions_m,
        pair_tdoas=trial.pair_tdoas,
        request=HeightConstrainedSolveRequest(
            config=solver_config(scene),
            sensor_node_ids={sensor_id: sensor_id for sensor_id in sensor_ids},
            sensor_position_std_m={sensor_id: scene.position_std_m for sensor_id in sensor_ids},
        ),
        reference_time_std_s=1.0 / (48_000 * 4),
    )
    return sensors, pairs


def _outcome_record(outcome) -> dict:
    return {
        "kind": outcome.kind.value,
        "reason": outcome.reason.value,
        "plane_z_m": outcome.plane_z_m,
        "centroid_xy_m": list(outcome.centroid_xy_m),
        "position_m": list(outcome.position_m) if outcome.position_m is not None else None,
        "horizontal_covariance_m2": (
            [list(row) for row in outcome.horizontal_covariance_m2] if outcome.horizontal_covariance_m2 else None
        ),
        "range_m": outcome.range_m,
        "radial_std_m": outcome.radial_std_m,
        "azimuth_rad": outcome.azimuth_rad,
        "azimuth_std_rad": outcome.azimuth_std_rad,
        "closure_chi2": outcome.closure_chi2,
        "alternative_positions_m": [list(position) for position in outcome.alternative_positions_m],
    }


def _config_record(config) -> dict:
    record = asdict(config)
    record["seed_ring_aperture_multiples"] = list(config.seed_ring_aperture_multiples)
    return record


def build_fixture() -> dict:
    cases = []
    for name, scene, trial in _case_inputs():
        sensors, pairs = _solve_inputs(scene, trial)
        config = solver_config(scene)
        outcome = solve_height_constrained_horizontal(sensors, pairs, SOUND_SPEED_MPS, config)
        cases.append(
            {
                "name": name,
                "sound_speed_mps": SOUND_SPEED_MPS,
                "config": _config_record(config),
                "sensors": [
                    {
                        "position_m": list(sensor.position_m),
                        "position_std_m": sensor.position_std_m,
                        "clock_offset_variance_s2": sensor.clock_offset_variance_s2,
                    }
                    for sensor in sensors
                ],
                "pairs": [
                    {
                        "sensor_index_a": pair.sensor_index_a,
                        "sensor_index_b": pair.sensor_index_b,
                        "arrival_difference_s": pair.arrival_difference_s,
                        "measurement_std_s": pair.measurement_std_s,
                    }
                    for pair in pairs
                ],
                "expected": _outcome_record(outcome),
            }
        )
    return {"cases": cases}


def _assert_close(actual, expected, path: str) -> None:
    if isinstance(expected, dict):
        assert set(actual) == set(expected), path
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected)):
            _assert_close(left, right, f"{path}[{index}]")
    elif isinstance(expected, float) and isinstance(actual, float):
        if math.isinf(expected):
            assert actual == expected, path
        else:
            assert actual == pytest.approx(expected, rel=RELATIVE_TOLERANCE, abs=ABSOLUTE_TOLERANCE), path
    else:
        assert actual == expected, path


def test_python_reproduces_the_parity_fixture() -> None:
    fixture = build_fixture()
    if os.environ.get(REGENERATE_ENV_VAR):
        FIXTURE_PATH.write_text(json.dumps(fixture, indent=1) + "\n")
    committed = json.loads(FIXTURE_PATH.read_text())
    _assert_close(fixture, committed, "fixture")


def test_fixture_covers_every_outcome_kind_and_the_plane_wave_path() -> None:
    committed = json.loads(FIXTURE_PATH.read_text())
    kinds = {case["expected"]["kind"] for case in committed["cases"]}
    reasons = {case["expected"]["reason"] for case in committed["cases"]}
    assert kinds == {"horizontal_position", "bearing", "heard"}
    assert {"no_near_field_solution", "distinct_alternatives", "bounded"} <= reasons
