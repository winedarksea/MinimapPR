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
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from height_constrained_scenes import SCENES, SOUND_SPEED_MPS, draw_trial, solver_config
from minimappr.core.height_constrained_horizontal_geometry import PointNodePairTdoa, PointNodeSensor
from minimappr.core.height_constrained_horizontal_solve import solve_height_constrained_horizontal
from minimappr.core.height_constrained_horizontal_geometry import HeightConstrainedSolverConfig
from minimappr.core.height_constrained_localization import (
    HeightConstrainedSolveRequest,
    point_node_inputs,
    solve_height_constrained_localization,
)

pytestmark = pytest.mark.parity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "height_constrained_horizontal_parity_cases.json"
REGENERATE_ENV_VAR = "MINIMAPPR_REGENERATE_HEIGHT_CONSTRAINED_FIXTURE"
# The fixture was recorded on another platform; the ill-conditioned far cases
# (covariances of 1e6 m2) differ by 2e-7 between BLAS builds.
RELATIVE_TOLERANCE = 1.0e-6
ABSOLUTE_TOLERANCE = 1.0e-9
# Two extra cases beyond the review-doc scenes: sources 20 km out, past the
# search ceiling. One leaves a near intersection beside the far one (bearing
# with a distinct alternative); the other only fits as a plane wave.
BEYOND_CEILING_SOURCES_M = {
    "beyond_ceiling_with_near_intersection": (18_000.0, -9_000.0, 3.0),
    "beyond_ceiling_plane_wave": (18_793.9, 6_840.4, 3.0),
}


TRIANGLE_M = ((0.0, 0.0, 1.5), (100.0, 0.0, 1.0), (40.0, 85.0, 2.0))
COLLINEAR_M = ((0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (200.0, 0.0, 0.0))
SMALL_TRIANGLE_M = ((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (5.0, 8.0, 0.0))
TRIANGLE_PAIRS = ((0, 1), (0, 2), (1, 2))


@dataclass(frozen=True)
class SyntheticCase:
    """Noise-free inputs that land on one specific outcome branch."""

    nodes_m: tuple[tuple[float, float, float], ...]
    source_m: tuple[float, float, float]
    source_z_band_m: tuple[float, float]
    measurement_std_s: float = 1.0 / 192_000
    position_std_m: float = 0.3
    clock_std_s: float = 2.0e-5
    clock_bias_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_bearing_std_deg: float = 10.0


# One case per heard/bearing branch the scene draws do not reach.
REASON_CASES = {
    # Clocks far beyond their statement: no closure-passing fit anywhere.
    "heard_no_near_field_solution": SyntheticCase(TRIANGLE_M, (45.0, 30.0, 1.2), (0.0, 10.0), clock_bias_s=(0.0, 0.5, -0.4)),
    # Loose correlation: a near fit whose azimuth is not pinned either.
    "heard_bearing_unbounded": SyntheticCase(
        TRIANGLE_M, (250.0, -200.0, 3.0), (0.0, 10.0), measurement_std_s=1.0e-3, max_bearing_std_deg=5.0
    ),
    # A 10 m triangle and a 500 m band: a band plane has no solution near the fit.
    "heard_height_sweep_unbounded": SyntheticCase(SMALL_TRIANGLE_M, (5.0, 3.0, 1.0), (0.0, 500.0)),
    # Collinear, noise-free, source on the line: the plane normal matrix is singular.
    "heard_singular_normal_radial_unbounded": SyntheticCase(
        COLLINEAR_M, (30.0, 0.0, 0.0), (0.0, 0.0), position_std_m=0.0, clock_std_s=0.0
    ),
}


def _synthetic_inputs(case: SyntheticCase) -> tuple[list[PointNodeSensor], list[PointNodePairTdoa], HeightConstrainedSolverConfig]:
    sensors = [
        PointNodeSensor(f"node-{index}", node_m, case.position_std_m, case.clock_std_s**2)
        for index, node_m in enumerate(case.nodes_m)
    ]
    arrival_s = [
        math.dist(case.source_m, node_m) / SOUND_SPEED_MPS + bias_s
        for node_m, bias_s in zip(case.nodes_m, case.clock_bias_s)
    ]
    pairs = [PointNodePairTdoa(a, b, arrival_s[a] - arrival_s[b], case.measurement_std_s) for a, b in TRIANGLE_PAIRS]
    config = HeightConstrainedSolverConfig(
        source_z_min_m=case.source_z_band_m[0],
        source_z_max_m=case.source_z_band_m[1],
        max_radial_std_fraction=0.25,
        max_bearing_std_rad=math.radians(case.max_bearing_std_deg),
        max_range_m=5_000.0,
        bearing_projection_range_m=50.0,
    )
    return sensors, pairs, config


def _f32(value: float) -> float:
    """The sidecar's pair lags and confidences are f32 on the wire."""
    return float(np.float32(value))


@dataclass(frozen=True)
class AdapterCase:
    """``height_constrained_localization`` (Rust) vs ``solve_height_constrained_localization``."""

    source_m: tuple[float, float, float]
    source_z_band_m: tuple[float, float]
    node_clock_std_s: tuple[float, float, float]
    # False: the node sigmas are withheld and the pair clock sigmas carry them.
    clocks_stated: bool = True
    pairs: tuple[tuple[int, int], ...] = TRIANGLE_PAIRS
    clock_bias_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    confidence: float = 0.6


ADAPTER_CASES = {
    "adapter_placed_stated_clocks": AdapterCase((45.0, 30.0, 1.2), (1.2, 1.2), (2.0e-5, 2.0e-5, 2.0e-5)),
    "adapter_bearing_three_pair_clock_split": AdapterCase(
        (1500.0, 800.0, 3.0), (0.0, 10.0), (1.0e-5, 3.0e-5, 2.0e-4), clocks_stated=False
    ),
    "adapter_two_pair_conservative_clock": AdapterCase(
        (45.0, 30.0, 1.2), (0.0, 10.0), (1.0e-5, 3.0e-5, 2.0e-4), clocks_stated=False, pairs=((0, 1), (0, 2))
    ),
    "adapter_heard": AdapterCase((45.0, 30.0, 1.2), (0.0, 10.0), (2.0e-5,) * 3, clock_bias_s=(0.0, 0.5, -0.4)),
}
ADAPTER_REFERENCE_TIME_STD_S = 1.0 / 192_000
ADAPTER_POSITION_STD_M = 0.3


def _adapter_inputs(case: AdapterCase) -> dict:
    arrival_s = [
        math.dist(case.source_m, node_m) / SOUND_SPEED_MPS + bias_s
        for node_m, bias_s in zip(TRIANGLE_M, case.clock_bias_s)
    ]
    return {
        "nodes_m": [list(node_m) for node_m in TRIANGLE_M],
        "config": _config_record(
            HeightConstrainedSolverConfig(
                source_z_min_m=case.source_z_band_m[0],
                source_z_max_m=case.source_z_band_m[1],
                max_radial_std_fraction=0.25,
                max_bearing_std_rad=math.radians(10.0),
                max_range_m=5_000.0,
                bearing_projection_range_m=50.0,
            )
        ),
        "node_clock_std_s": list(case.node_clock_std_s) if case.clocks_stated else None,
        "position_std_m": [ADAPTER_POSITION_STD_M] * 3,
        "pair_tdoas": [
            {
                "ch_a": a,
                "ch_b": b,
                "lag_seconds": _f32(arrival_s[a] - arrival_s[b]),
                "confidence": _f32(case.confidence),
                "timing_uncertainty_seconds": math.hypot(case.node_clock_std_s[a], case.node_clock_std_s[b]),
            }
            for a, b in case.pairs
        ],
    }


def _adapter_expected(inputs: dict) -> dict:
    sensor_ids = [f"node-{index}:ch0" for index in range(3)]
    clocks = inputs["node_clock_std_s"]
    result, outcome = solve_height_constrained_localization(
        ordered_sensor_ids=sensor_ids,
        sensor_positions={sensor_id: np.asarray(node_m) for sensor_id, node_m in zip(sensor_ids, inputs["nodes_m"])},
        pair_tdoas=inputs["pair_tdoas"],
        request=HeightConstrainedSolveRequest(
            config=HeightConstrainedSolverConfig(
                **{**inputs["config"], "seed_ring_aperture_multiples": tuple(inputs["config"]["seed_ring_aperture_multiples"])}
            ),
            sensor_node_ids={sensor_id: sensor_id.split(":")[0] for sensor_id in sensor_ids},
            sensor_position_std_m=dict(zip(sensor_ids, inputs["position_std_m"])),
            sensor_clock_offset_std_s=None if clocks is None else dict(zip(sensor_ids, clocks)),
        ),
        sound_speed_mps=SOUND_SPEED_MPS,
        reference_time_std_s=ADAPTER_REFERENCE_TIME_STD_S,
    )
    record = {"outcome": _outcome_record(outcome)}
    if result is None:
        record["localization"] = None
    else:
        record["localization"] = {
            "resolved_algorithm": result.resolved_algorithm,
            "position_m": list(result.position_m),
            "position_covariance_m2": result.position_covariance_m2,
            "confidence": result.confidence,
            "range_observability": result.range_observability,
            "range_projection_mode": result.range_projection_mode,
            "gdop": result.gdop,
            "residual_rms_seconds": result.residual_rms_seconds,
        }
    return record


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


def _case_record(name, config, sensors, pairs, outcome) -> dict:
    return {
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


def build_fixture() -> dict:
    cases = []
    for name, scene, trial in _case_inputs():
        sensors, pairs = _solve_inputs(scene, trial)
        config = solver_config(scene)
        outcome = solve_height_constrained_horizontal(sensors, pairs, SOUND_SPEED_MPS, config)
        cases.append(_case_record(name, config, sensors, pairs, outcome))
    for name, synthetic in REASON_CASES.items():
        sensors, pairs, config = _synthetic_inputs(synthetic)
        outcome = solve_height_constrained_horizontal(sensors, pairs, SOUND_SPEED_MPS, config)
        cases.append(_case_record(name, config, sensors, pairs, outcome))
    adapter_cases = []
    for name, adapter_case in ADAPTER_CASES.items():
        inputs = _adapter_inputs(adapter_case)
        adapter_cases.append(
            {
                "name": name,
                "sound_speed_mps": SOUND_SPEED_MPS,
                "reference_time_std_s": ADAPTER_REFERENCE_TIME_STD_S,
                **inputs,
                "expected": _adapter_expected(inputs),
            }
        )
    return {"cases": cases, "adapter_cases": adapter_cases}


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
    heard_reasons = {case["expected"]["reason"] for case in committed["cases"] if case["expected"]["kind"] == "heard"}
    assert {"no_near_field_solution", "bearing_unbounded", "height_sweep_unbounded", "radial_unbounded"} <= heard_reasons
    adapter_kinds = {case["expected"]["outcome"]["kind"] for case in committed["adapter_cases"]}
    assert adapter_kinds == {"horizontal_position", "bearing", "heard"}
