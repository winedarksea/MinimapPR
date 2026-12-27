"""Golden cases for the Rust ``minimappr_core::tdoa_solver`` parity gate.

Defines deterministic synthetic inputs for Python
``cartesian_tdoa.solve_cartesian_tdoa`` and
``multi_node_bearing_fusion.fuse_bearings``, runs Python on them, and (when
executed as ``python -m tests.tdoa_solver_parity_cases``) writes
``tests/fixtures/tdoa_solver_parity_goldens.npz``. The parity test feeds the
same JSON inputs to the sidecar's ``tdoa-solver-oracle`` subcommand.

Golden layout: ``case_inputs_json`` (one JSON object per case) plus, per case
``i``: ``case{i}_position_m``, ``case{i}_covariance_m2``, ``case{i}_scalars``
and ``case{i}_mode`` (cartesian) or ``case{i}_rejection`` (fusion reject).
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from minimappr.core.cartesian_tdoa import BEARING_OBSERVED_OBS_FACTOR_FLOOR, solve_cartesian_tdoa
from minimappr.core.far_field_bearing_cone import CONE_RADIAL_STD_FLOOR_M
from minimappr.core.far_field_model_selection import (
    DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
    DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
)
from minimappr.core.multi_node_bearing_fusion import BearingObservation, fuse_bearings
from minimappr.core.spatial_constraints import AmplitudeRatioConstraint, SpatialBearingConstraint
from minimappr.core.subspace_bearing import BearingPrior
from minimappr.core.tdoa_measurements import PairTdoaMeasurement, solve_reference_tdoas
from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty
from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.tdoa_outlier_refit import DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION, DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
from tests.outlier_error_scenes import OutlierSceneSpec, draw_outlier_scene

GOLDEN_PATH = Path(__file__).resolve().parent / "fixtures" / "tdoa_solver_parity_goldens.npz"
SOUND_SPEED_MPS = 343.0
SAMPLE_RATE_HZ = 48_000
INTERPOLATION_FACTOR = 4
CARTESIAN_SCALAR_NAMES = ("confidence", "gdop", "residual_rms_seconds", "radial_observability", "condition_number")
FUSION_SCALAR_NAMES = ("range_m", "confidence")
SIRITH_TETRA_OFFSETS_M = (
    (-0.016238, 0.025000, -0.010205),
    (0.027063, 0.000000, -0.010205),
    (-0.016238, -0.025000, -0.010205),
    (0.005413, 0.000000, 0.030615),
)


def _tetra(node: str, origin: tuple[float, float, float]) -> dict[str, list[float]]:
    return {
        f"{node}:ch{index}": [origin[axis] + offset[axis] for axis in range(3)]
        for index, offset in enumerate(SIRITH_TETRA_OFFSETS_M)
    }


def _cartesian_case(
    *,
    sensor_positions: dict[str, list[float]],
    source_m: tuple[float, float, float],
    noise_std_s: float,
    seed: int,
    reference_sensor: str | None = None,
    wrong_peaks: dict[int, float] | None = None,
    **extra: object,
) -> dict:
    rng = np.random.default_rng(seed)
    source = np.asarray(source_m, dtype=np.float64)
    sensor_ids = sorted(sensor_positions)
    measurements = []
    for sensor_a, sensor_b in itertools.combinations(sensor_ids, 2):
        distance_a = float(np.linalg.norm(source - np.asarray(sensor_positions[sensor_a])))
        distance_b = float(np.linalg.norm(source - np.asarray(sensor_positions[sensor_b])))
        measurements.append(
            {
                "sensor_a": sensor_a,
                "sensor_b": sensor_b,
                "tdoa_seconds": (distance_a - distance_b) / SOUND_SPEED_MPS + float(rng.normal(0.0, noise_std_s)),
                "correlation_peak": float(rng.uniform(0.3, 0.95)),
                "weight": float(rng.uniform(0.5, 1.0)),
            }
        )
    for pair_index, error_s in (wrong_peaks or {}).items():
        measurements[pair_index]["tdoa_seconds"] += error_s
    reference = reference_sensor or sensor_ids[0]
    reference_tdoa_s = solve_reference_tdoas(
        measurements=[PairTdoaMeasurement(**measurement) for measurement in measurements],
        sensor_ids=sensor_ids,
        reference_sensor=reference,
    )
    case = {
        "kind": "cartesian",
        "sensor_positions": sensor_positions,
        "measurements": measurements,
        "sound_speed_mps": SOUND_SPEED_MPS,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "interpolation_factor": INTERPOLATION_FACTOR,
        "reference_sensor": reference,
        "reference_tdoa_s": reference_tdoa_s,
    }
    if len(set(_node_ids(sensor_positions).values())) > 1:
        # Multi-node layouts state their membership; single-array cases leave it
        # out (None = one array), pinning both forms of the argument.
        case["sensor_node_ids"] = _node_ids(sensor_positions)
    case.update(extra)
    return case


def _outlier_scene_case(spec: OutlierSceneSpec, **extra) -> dict:
    scene = draw_outlier_scene(spec)
    sensor_ids = sorted(scene.sensor_positions)
    return {
        "kind": "cartesian",
        "sensor_positions": {sensor_id: position_m.tolist() for sensor_id, position_m in scene.sensor_positions.items()},
        "measurements": [asdict(measurement) for measurement in scene.measurements],
        "sound_speed_mps": SOUND_SPEED_MPS,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "interpolation_factor": INTERPOLATION_FACTOR,
        "reference_sensor": sensor_ids[0],
        "reference_tdoa_s": solve_reference_tdoas(
            measurements=scene.measurements, sensor_ids=sensor_ids, reference_sensor=sensor_ids[0]
        ),
        "sensor_node_ids": scene.sensor_node_ids,
        **extra,
    }


def _unit(vector: tuple[float, float, float]) -> list[float]:
    array = np.asarray(vector, dtype=np.float64)
    return (array / np.linalg.norm(array)).tolist()


def _fusion_observation(
    node_id, origin, toward, *, lateral_std_m=0.5, confidence=0.8, event_time_ns=0, range_prior_m=None,
    position_std_m=0.0,
):
    """Cone toward ``toward``; ``lateral_std_m`` is stated at ``range_prior_m`` (default: that distance)."""
    direction = np.asarray(toward, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    return {
        "node_id": node_id,
        "origin_m": list(origin),
        "direction": (direction / np.linalg.norm(direction)).tolist(),
        "lateral_std_m": lateral_std_m,
        "confidence": confidence,
        "event_time_ns": event_time_ns,
        "range_prior_m": float(np.linalg.norm(direction)) if range_prior_m is None else range_prior_m,
        "position_std_m": position_std_m,
    }


def _scaled_tetra(node: str, origin: tuple[float, float, float], scale: float) -> dict[str, list[float]]:
    """Sirith tetra geometry scaled up, still compact (aperture 0.05 m x scale <= 0.5 m)."""
    return {
        f"{node}:ch{index}": [origin[axis] + scale * offset[axis] for axis in range(3)]
        for index, offset in enumerate(SIRITH_TETRA_OFFSETS_M)
    }


def _node_ids(sensor_positions: dict[str, list[float]]) -> dict[str, str]:
    """``node:chN`` sensors share their node; a bare id is its own node."""
    return {sensor_id: sensor_id.split(":")[0] for sensor_id in sensor_positions}


def build_cases() -> list[dict]:
    one_sample_s = 1.0 / (SAMPLE_RATE_HZ * INTERPOLATION_FACTOR)
    # Stated, so that these cases do not follow the default.
    refit = {"tdoa_outlier_scale_seconds": 1.0e-4}
    distributed = {
        "n0": [0.0, 0.0, 1.5], "n1": [18.0, 1.0, 1.2], "n2": [17.0, 19.0, 1.8], "n3": [-1.0, 17.5, 1.0],
    }
    six_mics = dict(distributed, n4=[8.0, -6.0, 2.5], n5=[9.0, 26.0, 0.8])
    two_tetras = dict(_tetra("a", (0.0, 0.0, 1.5)), **_tetra("b", (12.0, 3.0, 1.5)))
    three_tetras = dict(_tetra("a", (0.0, 0.0, 1.5)), **_tetra("b", (10.0, 0.0, 1.2)), **_tetra("c", (3.0, 9.0, 1.8)))
    collinear = {"l0": [0.0, 0.0, 1.5], "l1": [6.0, 0.0, 1.5], "l2": [12.0, 0.0, 1.5], "l3": [18.0, 0.0, 1.5]}
    cases = [
        _cartesian_case(sensor_positions=distributed, source_m=(7.0, 9.0, 6.0), noise_std_s=3 * one_sample_s, seed=1),
        _cartesian_case(sensor_positions=six_mics, source_m=(-30.0, 25.0, 12.0), noise_std_s=2 * one_sample_s, seed=2),
        _cartesian_case(sensor_positions=distributed, source_m=(9.0, 8.0, 15.0), noise_std_s=one_sample_s, seed=3),
        _cartesian_case(sensor_positions=_tetra("t", (0.0, 0.0, 1.5)), source_m=(0.6, 0.5, 1.8), noise_std_s=0.2 * one_sample_s, seed=4),
        _cartesian_case(sensor_positions=_tetra("t", (0.0, 0.0, 1.5)), source_m=(25.0, 18.0, 6.0), noise_std_s=0.2 * one_sample_s, seed=5),
        _cartesian_case(
            sensor_positions=_tetra("t", (0.0, 0.0, 1.5)), source_m=(25.0, 18.0, 6.0), noise_std_s=0.2 * one_sample_s, seed=6,
            bearing_prior={"direction": _unit((25.0, 18.0, 4.5)), "strength": 2.0, "quality": 0.7},
        ),
        _cartesian_case(
            sensor_positions=two_tetras, source_m=(6.0, 14.0, 4.0), noise_std_s=0.5 * one_sample_s, seed=7,
            bearing_constraints=[
                {"node_id": "a", "origin_m": [0.0, 0.0, 1.5], "direction": _unit((6.0, 14.0, 2.5)), "strength": 1.5, "quality": 0.8},
                {"node_id": "b", "origin_m": [12.0, 3.0, 1.5], "direction": _unit((-6.0, 11.0, 2.5)), "strength": 1.0, "quality": 0.6},
            ],
            amplitude_constraints=[
                {"node_a": "a", "node_b": "b", "origin_a_m": [0.0, 0.0, 1.5], "origin_b_m": [12.0, 3.0, 1.5],
                 "measured_log_amplitude_ratio": float(np.log(np.hypot(12.5, 2.5) / np.hypot(15.2, 2.5))), "strength": 0.5},
            ],
        ),
        # Collinear along x: the fix is only defined up to rotation about the
        # array axis (TRF drifts along that null space on rounding noise), so
        # the parity test compares rotation invariants for this case.
        _cartesian_case(
            sensor_positions=collinear, source_m=(9.0, 14.0, 3.0), noise_std_s=one_sample_s, seed=8,
            parity_invariant={"kind": "axisymmetric", "axis_point_m": [0.0, 0.0, 1.5], "axis_direction": [1.0, 0.0, 0.0]},
        ),
        _cartesian_case(
            sensor_positions=distributed, source_m=(7.0, 9.0, 6.0), noise_std_s=2 * one_sample_s, seed=9,
            radial_refinement_enabled=False, far_field_initial_range_m=80.0, far_field_prior_radial_std_m=120.0,
        ),
        # Compact-array near-field collapse guard (far_field_model_selection):
        # fires for a 400 m source, a 1 m source, and an 80 m source whose exact
        # fit settles 0.23 m out (4.4 apertures: the old 4-aperture zone kept it
        # as a refined fix, so this case pins the removal of that cutoff).
        _cartesian_case(sensor_positions=_tetra("t", (0.0, 0.0, 1.5)), source_m=(400.0, 100.0, 30.0), noise_std_s=0.2 * one_sample_s, seed=100),
        _cartesian_case(sensor_positions=_tetra("t", (0.0, 0.0, 1.5)), source_m=(1.0, 0.2, 1.6), noise_std_s=one_sample_s, seed=102),
        _cartesian_case(sensor_positions=_tetra("t", (0.0, 0.0, 1.5)), source_m=(80.0, -40.0, 10.0), noise_std_s=0.2 * one_sample_s, seed=105),
        # Curvature-evidence floor (localization_curvature_evidence_timing_floor_seconds):
        # a 0.2 m array's exact fix 3.8 apertures out beats the plane wave by
        # ~11 us, between the legacy one-sample floor (5.2 us, kept refined)
        # and the live 20 us default (bearing). Outside the 3-aperture radius.
        _cartesian_case(sensor_positions=_scaled_tetra("w", (0.0, 0.0, 1.5), 4.0), source_m=(0.6, 0.5, 1.8), noise_std_s=0.2 * one_sample_s, seed=501),
        _cartesian_case(
            sensor_positions=_scaled_tetra("w", (0.0, 0.0, 1.5), 4.0), source_m=(0.6, 0.5, 1.8), noise_std_s=0.2 * one_sample_s, seed=501,
            curvature_evidence_timing_floor_seconds=0.0, minimum_near_field_range_apertures=0.0,
        ),
        # k-aperture rule (localization_compact_array_minimum_near_field_range_apertures):
        # a 0.4 m array's fix 0.9 apertures out has ~97 us of curvature evidence,
        # which passes either floor, so only the 3-aperture radius replaces it.
        _cartesian_case(sensor_positions=_scaled_tetra("w", (0.0, 0.0, 1.5), 8.0), source_m=(0.3, 0.2, 1.6), noise_std_s=0.2 * one_sample_s, seed=500),
        _cartesian_case(
            sensor_positions=_scaled_tetra("w", (0.0, 0.0, 1.5), 8.0), source_m=(0.3, 0.2, 1.6), noise_std_s=0.2 * one_sample_s, seed=500,
            minimum_near_field_range_apertures=0.0,
        ),
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 1.5), (20.0, 30.0, 6.0)),
            _fusion_observation("b", (40.0, 0.0, 1.5), (20.5, 29.0, 5.0), lateral_std_m=1.2, confidence=0.6, event_time_ns=200_000_000),
        ]},
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 1.5), (60.0, 80.0, 10.0)),
            _fusion_observation("b", (30.0, -5.0, 1.0), (61.0, 79.0, 9.0), lateral_std_m=2.0, confidence=0.4),
            _fusion_observation("c", (90.0, 10.0, 2.0), (59.0, 81.0, 11.0), lateral_std_m=1.0, confidence=0.9),
            _fusion_observation("c", (90.0, 10.0, 2.0), (0.0, 0.0, 0.0), confidence=0.3),
        ], "config": {"min_separation_deg": 5.0, "max_condition": 1.0e4, "max_range_m": 1200.0,
                      "sound_speed_mps": 340.0, "window_seconds": 1.5}},
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 0.0), (0.0, 1000.0, 0.0)),
            _fusion_observation("b", (1.0, 0.0, 0.0), (0.0, 1000.0, 0.0)),
        ]},
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 1.5), (20.0, 30.0, 6.0)),
            _fusion_observation("b", (40.0, 0.0, 1.5), (20.0, 30.0, 6.0), event_time_ns=5_000_000_000),
        ]},
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 0.0), (1500.0, 900.0, 0.0)),
            _fusion_observation("b", (300.0, 0.0, 0.0), (1500.0, 900.0, 0.0)),
        ]},
        # Review reproductions: lines that intersect 10 m behind both arrays, and
        # perpendicular forward rays 30 m apart vertically (15 m miss per ray).
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 0.0), (-10.0, 0.0, 0.0), lateral_std_m=1.0),
            _fusion_observation("b", (10.0, 10.0, 0.0), (10.0, 20.0, 0.0), lateral_std_m=1.0),
        ], "config": {"max_range_m": 6000.0}},
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 0.0), (20.0, 0.0, 0.0), lateral_std_m=1.0),
            _fusion_observation("b", (20.0, -20.0, 30.0), (20.0, 0.0, 30.0), lateral_std_m=1.0),
        ], "config": {"max_range_m": 6000.0}},
        # Cones stated at a 50 m solve range, fused ~300 m out: the agreement test
        # must scale lateral std to the fused range or it rejects this pair.
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 1.5), (150.0, 200.0, 10.0), lateral_std_m=2.0, range_prior_m=50.0),
            _fusion_observation("b", (60.0, 0.0, 1.5), (160.0, 190.0, 0.0), lateral_std_m=2.0, range_prior_m=50.0),
        ], "config": {"max_range_m": 6000.0, "max_miss_sigma": 3.0, "min_lateral_std_m": 1.0}},
        # Review round 2: a third node's cone at another bird is dropped, not a veto;
        # node b's confident cone at bird two loses to its agreeing cone at bird one;
        # a range-independent node-position term; a zero-width cone with a zero floor.
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 1.5), (100.0, 100.0, 5.0), lateral_std_m=1.0),
            _fusion_observation("b", (60.0, 0.0, 1.5), (100.0, 100.0, 5.0), lateral_std_m=1.0),
            _fusion_observation("c", (120.0, 20.0, 1.5), (-60.0, 140.0, 5.0), lateral_std_m=1.0),
        ], "config": {"max_range_m": 6000.0}},
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 1.5), (100.0, 100.0, 5.0), lateral_std_m=1.0),
            _fusion_observation("b", (60.0, 0.0, 1.5), (150.0, -80.0, 5.0), lateral_std_m=1.0, confidence=0.9),
            _fusion_observation("b", (60.0, 0.0, 1.5), (100.0, 100.0, 5.0), lateral_std_m=1.0, confidence=0.4),
            _fusion_observation("c", (-40.0, 60.0, 1.5), (100.0, 102.0, 5.0), lateral_std_m=1.0),
        ], "config": {"max_range_m": 6000.0}},
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 1.5), (12.0, 9.0, 4.0), lateral_std_m=1.7, range_prior_m=50.0,
                                position_std_m=3.0),
            _fusion_observation("b", (20.0, 0.0, 1.5), (9.0, 7.0, 4.0), lateral_std_m=1.7, range_prior_m=50.0,
                                position_std_m=3.0),
            _fusion_observation("c", (10.0, 17.0, 1.5), (10.0, 5.0, 3.0), lateral_std_m=1.7, range_prior_m=50.0,
                                position_std_m=3.0, confidence=0.6),
        ], "config": {"max_range_m": 6000.0}},
        {"kind": "bearing_fusion", "observations": [
            _fusion_observation("a", (0.0, 0.0, 0.0), (20.0, 30.0, 5.0), lateral_std_m=0.0),
            _fusion_observation("b", (40.0, 0.0, 0.0), (20.0, 30.0, 5.0), lateral_std_m=0.0),
        ], "config": {"min_lateral_std_m": 0.0}},
        # Configurable bearing-cone radial std floor
        # (localization_cone_radial_std_floor_m): a 400 m far-field bearing
        # cone on a 20 m floor instead of the default 200 m.
        _cartesian_case(
            sensor_positions=_tetra("t", (0.0, 0.0, 1.5)), source_m=(400.0, 100.0, 30.0), noise_std_s=0.2 * one_sample_s,
            seed=100, far_field_initial_range_m=4.0, cone_radial_std_floor_m=20.0,
        ),
        # Multi-node curvature guard (localization_network_curvature_guard_enabled,
        # plan 2.5): three tetras ~10 m apart. A 3.4 km source's refined fix
        # (~1.9 km) has no per-node-pair curvature evidence and becomes a
        # bearing; a 48 m source's does and stays refined.
        _cartesian_case(
            sensor_positions=three_tetras, source_m=(3000.0, 1500.0, 200.0), noise_std_s=0.5 * one_sample_s,
            seed=700, network_curvature_guard_enabled=True,
        ),
        _cartesian_case(
            sensor_positions=three_tetras, source_m=(40.0, 25.0, 8.0), noise_std_s=0.5 * one_sample_s,
            seed=700, network_curvature_guard_enabled=True,
        ),
        # Outlier refit (localization_tdoa_outlier_scale_seconds): one pair of six
        # nodes 20 ms off, left out by the refit and kept without it.
        _cartesian_case(
            sensor_positions=six_mics, source_m=(6.0, 12.0, 6.0), noise_std_s=2 * one_sample_s, seed=800, wrong_peaks={4: 0.02}, **refit,
        ),
        _cartesian_case(
            sensor_positions=six_mics, source_m=(6.0, 12.0, 6.0), noise_std_s=2 * one_sample_s, seed=800, wrong_peaks={4: 0.02},
            tdoa_outlier_scale_seconds=0.0,
        ),
        # The limit grows with the stated node position error: 8 ms off, left out by
        # exact nodes and kept as honest by nodes placed to 1 m.
        _cartesian_case(
            sensor_positions=six_mics, source_m=(6.0, 12.0, 6.0), noise_std_s=2 * one_sample_s, seed=800, wrong_peaks={4: 0.008}, **refit,
        ),
        _cartesian_case(
            sensor_positions=six_mics, source_m=(6.0, 12.0, 6.0), noise_std_s=2 * one_sample_s, seed=800, wrong_peaks={4: 0.008}, **refit,
            node_position_std_m={node: 1.0 for node in six_mics},
        ),
        # The kept pairs fit a source hundreds of kilometres out best: the refit takes the
        # minimum inside the range envelope instead.
        _outlier_scene_case(
            OutlierSceneSpec("5 points", 30, "holdover", "exact", wrong_peak_rate=0.15, seed=156),
            far_field_max_range_m=5000.0, **refit,
        ),
        # Rows that are not pair delays stay in the refit.
        _cartesian_case(
            sensor_positions=six_mics, source_m=(6.0, 12.0, 6.0), noise_std_s=2 * one_sample_s, seed=800, wrong_peaks={4: 0.02}, **refit,
            bearing_constraints=[
                {"node_id": "n0", "origin_m": [0.0, 0.0, 1.5], "direction": _unit((6.0, 12.0, 4.5)), "strength": 1.5, "quality": 0.8},
            ],
        ),
        # The kept pairs measure no range: their bearing, at the placeholder range.
        *(
            _outlier_scene_case(
                OutlierSceneSpec("5 points", 30, "ntp", "exact", wrong_peak_rate=0.1, seed=seed), far_field_max_range_m=5000.0, **refit,
            )
            for seed in (639, 1277)
        ),
        # Stated clocks: a bearing's cone gets no clock term. (Well-conditioned on purpose: where the kept
        # pairs are rank-deficient, rounding alone decides between a cone and a capped axis.)
        _outlier_scene_case(
            OutlierSceneSpec("5 points", 30, "gps+ntp", "exact", wrong_peak_rate=0.1, seed=322), far_field_max_range_m=5000.0, **refit,
            clock_offset_std_s={"node-0": 1.0e-6, "node-1": 2.0e-3, "node-2": 1.0e-6, "node-3": 2.0e-3, "node-4": 1.0e-6},
        ),
        # Clocks on bearings of plain least squares: the clock term may only widen them, and only
        # across the line of sight (cartesian_supplementary_covariance.widening_across_bearing_m2).
        _outlier_scene_case(
            OutlierSceneSpec("3 tetras", 300, "ntp", "exact", wrong_peak_rate=0.1, seed=6), far_field_max_range_m=5000.0,
            clock_offset_std_s=dict.fromkeys(("node-0", "node-1", "node-2"), 2.0e-3),
        ),
        _outlier_scene_case(
            OutlierSceneSpec("5 points", 100, "gps+ntp", "exact", wrong_peak_rate=0.1, seed=11), far_field_max_range_m=5000.0,
            clock_offset_std_s={"node-0": 1.0e-6, "node-1": 2.0e-3, "node-2": 1.0e-6, "node-3": 2.0e-3, "node-4": 1.0e-6},
        ),
    ]
    return cases


def run_python_case(case: dict) -> dict:
    """Run the Python reference on one case; same output schema as the Rust oracle."""
    if case["kind"] == "bearing_fusion":
        config = case.get("config") or {}
        observations = [
            BearingObservation(
                node_id=raw["node_id"],
                origin_m=np.asarray(raw["origin_m"], dtype=np.float64),
                direction=np.asarray(raw["direction"], dtype=np.float64),
                lateral_std_m=raw["lateral_std_m"],
                confidence=raw["confidence"],
                event_time_ns=raw["event_time_ns"],
                range_prior_m=raw["range_prior_m"],
                expiry_ns=0,
                position_std_m=raw.get("position_std_m", 0.0),
            )
            for raw in case["observations"]
        ]
        fused = fuse_bearings(observations, **config)
        if isinstance(fused, str):
            return {"rejection": fused}
        return {
            "position_m": np.asarray(fused.position_m).tolist(),
            "covariance_m2": np.asarray(fused.covariance_m2).tolist(),
            "range_m": fused.range_m,
            "confidence": fused.confidence,
            "contributor_node_ids": fused.contributor_node_ids,
        }
    prior = case.get("bearing_prior")
    solve = solve_cartesian_tdoa(
        sensor_positions={key: np.asarray(value, dtype=np.float64) for key, value in case["sensor_positions"].items()},
        measurements=[PairTdoaMeasurement(**measurement) for measurement in case["measurements"]],
        sound_speed_mps=case["sound_speed_mps"],
        sample_rate_hz=case["sample_rate_hz"],
        interpolation_factor=case["interpolation_factor"],
        reference_sensor=case["reference_sensor"],
        reference_tdoa_s=case["reference_tdoa_s"],
        bearing_prior=None if prior is None else BearingPrior(
            direction=np.asarray(prior["direction"], dtype=np.float64), strength=prior["strength"], quality=prior["quality"],
        ),
        bearing_constraints=[
            SpatialBearingConstraint(
                node_id=raw["node_id"], origin_m=np.asarray(raw["origin_m"], dtype=np.float64),
                direction=np.asarray(raw["direction"], dtype=np.float64), strength=raw["strength"], quality=raw["quality"],
            )
            for raw in case.get("bearing_constraints", [])
        ],
        amplitude_constraints=[
            AmplitudeRatioConstraint(
                node_a=raw["node_a"], node_b=raw["node_b"],
                origin_a_m=np.asarray(raw["origin_a_m"], dtype=np.float64),
                origin_b_m=np.asarray(raw["origin_b_m"], dtype=np.float64),
                measured_log_amplitude_ratio=raw["measured_log_amplitude_ratio"], strength=raw["strength"],
            )
            for raw in case.get("amplitude_constraints", [])
        ],
        far_field_initial_range_m=case.get("far_field_initial_range_m", 50.0),
        far_field_prior_radial_std_m=case.get("far_field_prior_radial_std_m"),
        far_field_max_range_m=case.get("far_field_max_range_m"),
        radial_refinement_enabled=case.get("radial_refinement_enabled", True),
        # Absent keys take Python's defaults and the oracle takes Rust's, so
        # default-keyed compact-array cases pin that both equal the live config.
        curvature_evidence_timing_floor_seconds=case.get(
            "curvature_evidence_timing_floor_seconds", DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
        ),
        minimum_near_field_range_apertures=case.get(
            "minimum_near_field_range_apertures", DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES
        ),
        bearing_observed_obs_floor=case.get("bearing_observed_obs_floor", BEARING_OBSERVED_OBS_FACTOR_FLOOR),
        sensor_node_ids=case.get("sensor_node_ids"),
        cone_radial_std_floor_m=case.get("cone_radial_std_floor_m", CONE_RADIAL_STD_FLOOR_M),
        tdoa_outlier_scale_seconds=case.get("tdoa_outlier_scale_seconds", DEFAULT_TDOA_OUTLIER_SCALE_SECONDS),
        sound_speed_uncertainty_fraction=case.get("sound_speed_uncertainty_fraction", DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION),
        node_position_uncertainty=(
            NodePositionUncertainty(case["sensor_node_ids"], case["node_position_std_m"])
            if "node_position_std_m" in case
            else None
        ),
        clock_offset_uncertainty=(
            SensorClockOffsetUncertainty(case["sensor_node_ids"], case["clock_offset_std_s"])
            if "clock_offset_std_s" in case
            else None
        ),
        network_curvature_guard_enabled=case.get("network_curvature_guard_enabled", False),
    )
    return {
        "position_m": np.asarray(solve.position_m).tolist(),
        "covariance_m2": np.asarray(solve.covariance_m2).tolist(),
        "confidence": solve.confidence,
        "gdop": solve.gdop,
        "residual_rms_seconds": solve.residual_rms_seconds,
        "radial_observability": solve.radial_observability,
        "range_projection_mode": solve.range_projection_mode,
        "condition_number": solve.condition_number,
    }


def golden_arrays(cases: list[dict]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {"case_inputs_json": np.asarray([json.dumps(case) for case in cases])}
    for index, case in enumerate(cases):
        result = run_python_case(case)
        if "rejection" in result:
            arrays[f"case{index}_rejection"] = np.asarray(result["rejection"])
            continue
        arrays[f"case{index}_position_m"] = np.asarray(result["position_m"], dtype=np.float64)
        arrays[f"case{index}_covariance_m2"] = np.asarray(result["covariance_m2"], dtype=np.float64)
        names = FUSION_SCALAR_NAMES if case["kind"] == "bearing_fusion" else CARTESIAN_SCALAR_NAMES
        arrays[f"case{index}_scalars"] = np.asarray([result[name] for name in names], dtype=np.float64)
        if case["kind"] == "cartesian":
            arrays[f"case{index}_mode"] = np.asarray(result["range_projection_mode"])
    return arrays


if __name__ == "__main__":
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, **golden_arrays(build_cases()))
    print(f"wrote {GOLDEN_PATH}")
