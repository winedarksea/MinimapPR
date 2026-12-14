"""Scorecard pair 1: Cartesian TDOA solver.

Python ``minimappr/core/cartesian_tdoa.solve_cartesian_tdoa`` (through the
parity gate's own ``run_python_case``) vs Rust
``minimappr_core::tdoa_solver::solve_cartesian_tdoa`` (``tdoa-solver-oracle``,
``ScipyTrfParity`` engine). Both get the identical pair-TDOA case dict.

Cases: seeded sources over five layouts (point mics, two and four tetras,
one tetra), pair TDOAs with the physical lag noise of each sensor's SNR
(quantisation + time-delay CRLB, ``range_observability_oracle``). Compact
layouts score bearing error, distributed ones position error. The envelope
feeds each E5 cell's reported-time arrivals (clock errors, hand-measured
positions) with the same lag noise model.
"""

from __future__ import annotations

import itertools

import numpy as np

from minimappr.core.range_projection import normalize_range_mode
from minimappr.core.tdoa_measurements import PairTdoaMeasurement, solve_reference_tdoas
from tests.core_scorecard_common import (
    NON_CONVERGENCE_RESIDUAL_SAMPLE_PERIODS,
    EnvelopeCell,
    PairReport,
    SideOutcome,
    bearing_error_deg,
    is_finite_vector,
    rust_batch_compute,
    rust_round_trips,
    python_warm_up,
    timed_python_call,
)
from tests.core_scorecard_scenes import E5CellScene, arrival_noise_std_seconds, e5_cell_meta, score_e5_estimate
from tests.range_matrix_cells import (
    GCC_PHAT_INTERPOLATION_FACTOR,
    SAMPLE_RATE_HZ,
    SOUND_SPEED_MPS,
    TETRA_SENSOR_OFFSETS_BODY_M,
)
from tests.tdoa_solver_parity_cases import run_python_case

ORACLE_MODE = "tdoa-solver-oracle"
CORRELATION_PEAK = 0.9
PAIR_WEIGHT = 1.0
SNR_RANGE_DB = (6.0, 30.0)
ELEVATION_RANGE_DEG = (0.0, 40.0)
RANGE_LOG_UNIFORM_M = (2.0, 300.0)


def _tetra(node_id: str, origin_m) -> dict[str, tuple[str, np.ndarray]]:
    return {
        f"{node_id}:ch{index}": (node_id, np.asarray(origin_m, dtype=np.float64) + np.asarray(offset))
        for index, offset in enumerate(TETRA_SENSOR_OFFSETS_BODY_M)
    }


def _points(positions: dict[str, tuple[float, float, float]]) -> dict[str, tuple[str, np.ndarray]]:
    return {sensor_id: (sensor_id, np.asarray(position, dtype=np.float64)) for sensor_id, position in positions.items()}


# layout name -> ({sensor_id: (node_id, position)}, error unit kind)
LAYOUTS = {
    "points_20m": (
        _points({"n0": (0.0, 0.0, 1.5), "n1": (18.0, 1.0, 1.2), "n2": (17.0, 19.0, 1.8), "n3": (-1.0, 17.5, 1.0)}),
        "position",
    ),
    "points_six_30m": (
        _points({
            "n0": (0.0, 0.0, 1.5), "n1": (18.0, 1.0, 1.2), "n2": (17.0, 19.0, 1.8), "n3": (-1.0, 17.5, 1.0),
            "n4": (8.0, -6.0, 2.5), "n5": (9.0, 26.0, 0.8),
        }),
        "position",
    ),
    "two_tetras_12m": ({**_tetra("a", (0.0, 0.0, 1.5)), **_tetra("b", (12.0, 3.0, 1.5))}, "position"),
    "four_tetras_10m": (
        {
            **_tetra("a", (0.0, 0.0, 1.5)), **_tetra("b", (7.0, 1.0, 3.5)),
            **_tetra("c", (1.0, 6.0, 2.5)), **_tetra("d", (7.0, 7.0, 5.0)),
        },
        "position",
    ),
    "single_tetra": (_tetra("t", (0.0, 0.0, 1.5)), "bearing"),
}


def build_case(
    reported_positions_m: dict[str, np.ndarray],
    sensor_node_ids: dict[str, str],
    arrival_seconds: dict[str, float],
    noise_std_seconds: dict[str, float],
    rng: np.random.Generator,
) -> dict:
    """Oracle/parity case dict (tdoa = arrival_a - arrival_b, per-sensor noise)."""
    sensor_ids = sorted(reported_positions_m)
    noisy = {sid: arrival_seconds[sid] + float(rng.normal(0.0, noise_std_seconds[sid])) for sid in sensor_ids}
    measurements = [
        {
            "sensor_a": a,
            "sensor_b": b,
            "tdoa_seconds": noisy[a] - noisy[b],
            "correlation_peak": CORRELATION_PEAK,
            "weight": PAIR_WEIGHT,
        }
        for a, b in itertools.combinations(sensor_ids, 2)
    ]
    reference = sensor_ids[0]
    case = {
        "kind": "cartesian",
        "sensor_positions": {sid: [float(v) for v in reported_positions_m[sid]] for sid in sensor_ids},
        "measurements": measurements,
        "sound_speed_mps": SOUND_SPEED_MPS,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "interpolation_factor": GCC_PHAT_INTERPOLATION_FACTOR,
        "reference_sensor": reference,
        "reference_tdoa_s": solve_reference_tdoas(
            measurements=[PairTdoaMeasurement(**m) for m in measurements], sensor_ids=sensor_ids, reference_sensor=reference
        ),
    }
    if len(set(sensor_node_ids.values())) > 1:
        case["sensor_node_ids"] = {sid: sensor_node_ids[sid] for sid in sensor_ids}
    return case


def synthetic_cases(cases_per_layout: int, seed: int) -> list[dict]:
    """[{case_id, case, truth_m, observer_m, kind}] with ground truth."""
    rng = np.random.default_rng(seed)
    out = []
    for layout_name, (sensors, kind) in LAYOUTS.items():
        positions = {sid: position for sid, (_node, position) in sensors.items()}
        node_ids = {sid: node for sid, (node, _position) in sensors.items()}
        centroid = np.mean(np.stack(list(positions.values())), axis=0)
        for index in range(cases_per_layout):
            azimuth = rng.uniform(0.0, 2.0 * np.pi)
            elevation = np.radians(rng.uniform(*ELEVATION_RANGE_DEG))
            distance = float(np.exp(rng.uniform(*np.log(RANGE_LOG_UNIFORM_M))))
            direction = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
            truth = centroid + distance * direction
            arrivals = {sid: float(np.linalg.norm(truth - p)) / SOUND_SPEED_MPS for sid, p in positions.items()}
            nearest = min(np.linalg.norm(truth - p) for p in positions.values())
            snr_db = rng.uniform(*SNR_RANGE_DB)
            noise = {
                sid: arrival_noise_std_seconds(snr_db + 20.0 * np.log10(nearest / np.linalg.norm(truth - p)))
                for sid, p in positions.items()
            }
            out.append({
                "case_id": f"{layout_name}-{index}",
                "case": build_case(positions, node_ids, arrivals, noise, rng),
                "truth_m": truth,
                "observer_m": centroid,
                "kind": kind,
            })
    return out


def e5_case(cell: E5CellScene, seed: int) -> dict:
    scene = cell.scene
    noise = {sid: arrival_noise_std_seconds(30.0) for sid in scene.sensor_ids}
    return build_case(scene.reported_positions_m, scene.sensor_node_ids, scene.arrival_seconds, noise, np.random.default_rng(seed))


def score_result(case_id: str, result: dict | None, failure: Exception | None, truth_m, observer_m, kind: str) -> SideOutcome:
    outcome = SideOutcome(case_id=case_id, error_unit="position_m" if kind == "position" else "bearing_deg")
    if failure is not None or result is None or "error" in result:
        outcome.errored = True
        outcome.error_text = str(failure) if failure is not None else str((result or {}).get("error"))
        return outcome
    position = result["position_m"]
    if not is_finite_vector(position):
        outcome.nan = True
        return outcome
    residual = result.get("residual_rms_seconds")
    outcome.non_converged = residual is not None and residual > NON_CONVERGENCE_RESIDUAL_SAMPLE_PERIODS / SAMPLE_RATE_HZ
    if kind == "position":
        outcome.error_value = float(np.linalg.norm(np.asarray(position) - truth_m))
    else:
        outcome.error_value = bearing_error_deg(position, truth_m, observer_m)
    return outcome


def run_pair(binary, *, cases_per_layout: int, repeats: int, seed: int, e5_cells: list[E5CellScene] | None) -> PairReport:
    cases = synthetic_cases(cases_per_layout, seed)
    python_warm_up(lambda: run_python_case(cases[0]["case"]))
    python_outcomes = []
    for item in cases:
        result, failure, seconds = timed_python_call(lambda item=item: run_python_case(item["case"]), repeats)
        outcome = score_result(item["case_id"], result, failure, item["truth_m"], item["observer_m"], item["kind"])
        outcome.compute_seconds = outcome.call_seconds = seconds
        python_outcomes.append(outcome)
    rust_results, rust_compute = rust_batch_compute(binary, ORACLE_MODE, [item["case"] for item in cases], repeats)
    rust_calls = rust_round_trips(binary, ORACLE_MODE, [item["case"] for item in cases])
    rust_outcomes = []
    for item, result, compute, call in zip(cases, rust_results, rust_compute, rust_calls):
        outcome = score_result(item["case_id"], result, None, item["truth_m"], item["observer_m"], item["kind"])
        outcome.compute_seconds, outcome.call_seconds = compute, call
        rust_outcomes.append(outcome)
    envelope = None if e5_cells is None else _envelope(binary, e5_cells, seed)
    return PairReport(
        pair="cartesian_tdoa",
        python_path="cartesian_tdoa.solve_cartesian_tdoa",
        rust_path="tdoa_solver::solve_cartesian_tdoa (tdoa-solver-oracle)",
        outcomes={"python": python_outcomes, "rust": rust_outcomes},
        envelope=envelope,
        envelope_note="every E5 cell, estimator level (pair TDOAs from the cell's reported-time arrivals + CRLB lag noise)",
        notes=[
            "Position error on the four distributed layouts, bearing error on the single tetra. "
            "Python in-process time includes building its dataclasses from the case dict.",
        ],
    )


def _envelope(binary, e5_cells: list[E5CellScene], seed: int) -> list[EnvelopeCell]:
    cases = [e5_case(cell, seed + index) for index, cell in enumerate(e5_cells)]
    rust_results, _ = rust_batch_compute(binary, ORACLE_MODE, cases, 1)
    out = []
    for cell, case, rust in zip(e5_cells, cases, rust_results):
        cell_id, guaranteed, max_honest = e5_cell_meta(cell)
        envelope_cell = EnvelopeCell(cell_id=cell_id, guaranteed=guaranteed, max_honest=max_honest)
        try:
            python = run_python_case(case)
        except Exception as exc:  # noqa: BLE001 - a raising solve scores as no fix
            python = {"error": str(exc)}
        for language, result in (("python", python), ("rust", rust)):
            fix = "error" not in result and is_finite_vector(result.get("position_m"))
            score = score_e5_estimate(
                cell,
                position_m=result["position_m"] if fix else None,
                covariance_m2=result.get("covariance_m2") if fix else None,
                range_projection_mode=normalize_range_mode(result.get("range_projection_mode")) if fix else None,
                range_observability=result.get("radial_observability") if fix else None,
            )
            envelope_cell.achieved[language] = score.achieved
            envelope_cell.passed[language] = score.passed
        out.append(envelope_cell)
    return out
