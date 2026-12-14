"""Scorecard pair 2: single-window SRP-PHAT localization.

Python: the dispatcher's ``srp_phat`` entry built from default ``Settings``
(``advanced_localization.SRPPhatLocalizer``: per-pair GCC-PHAT with the
production band policy, then the Cartesian solve). Rust:
``srp_phat::estimate_tetrahedral_steering_with_solve_constraints`` with the
default ``SrpPhatConfig`` (``srp-oracle``; channels carry their node so
cross-node pairs get their own band). The two are different algorithms with
one job (window in, position out), which is what the scorecard compares.

Cases: 48 kHz, 80 ms windows of a band-limited burst (the E5 source) at a
seeded SNR, over a lone Sirith tetra (bearing error) and the E5 four-tetra
spread (position error). The envelope is every E5 cell's rendered window.

A Python ``LocalizationError`` is a deliberate refusal and scores as
degraded, like Rust's ``srp_phat_degraded_*`` result; any other exception
or a failed oracle run is an error.
"""

from __future__ import annotations

import numpy as np

from minimappr.config import Settings
from minimappr.core.localization import LocalizationError
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.range_projection import normalize_range_mode
from tests.core_scorecard_common import (
    NON_CONVERGENCE_RESIDUAL_SAMPLE_PERIODS,
    EnvelopeCell,
    PairReport,
    SideOutcome,
    bearing_error_deg,
    is_finite_vector,
    run_oracle,
    python_warm_up,
    timed_python_call,
)
from tests.core_scorecard_scenes import E5CellScene, WindowScene, e5_cell_meta, render_window_scene, score_e5_estimate
from tests.range_matrix_cells import SAMPLE_RATE_HZ, SCENE_HUMIDITY_FRACTION, SCENE_TEMPERATURE_C, SOUND_SPEED_MPS, TETRA_SENSOR_OFFSETS_BODY_M

ORACLE_MODE = "srp-oracle"
RUST_RESOLVED_OK = "srp_phat"
SNR_RANGE_DB = (6.0, 30.0)
# (layout, node origins, source range log-uniform bounds, elevation bounds, error kind).
# The spread's 40 m cap keeps every cross-node lag inside half the 80 ms window.
LAYOUTS = (
    ("single_tetra", {"t": (0.0, 0.0, 1.5)}, (2.0, 300.0), (-10.0, 50.0), "bearing"),
    (
        "four_tetras_10m",
        {"a": (0.0, 0.0, 1.5), "b": (7.0, 1.0, 3.5), "c": (1.0, 6.0, 2.5), "d": (7.0, 7.0, 5.0)},
        (3.0, 40.0),
        (0.0, 30.0),
        "position",
    ),
)


def python_localizer():
    return build_localizer_from_settings(Settings()).algorithms["srp_phat"]


def _layout_positions(origins: dict) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    positions, node_ids = {}, {}
    for node_id, origin in origins.items():
        for index, offset in enumerate(TETRA_SENSOR_OFFSETS_BODY_M):
            sensor_id = f"{node_id}:ch{index}"
            positions[sensor_id] = np.asarray(origin, dtype=np.float64) + np.asarray(offset)
            node_ids[sensor_id] = node_id
    return positions, node_ids


def synthetic_scenes(cases_per_layout: int, seed: int) -> list[tuple[str, WindowScene, str]]:
    rng = np.random.default_rng(seed)
    out = []
    for name, origins, range_bounds, elevation_bounds, kind in LAYOUTS:
        positions, node_ids = _layout_positions(origins)
        centroid = np.mean(np.stack(list(positions.values())), axis=0)
        for index in range(cases_per_layout):
            azimuth = rng.uniform(0.0, 2.0 * np.pi)
            elevation = np.radians(rng.uniform(*elevation_bounds))
            distance = float(np.exp(rng.uniform(*np.log(range_bounds))))
            direction = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
            scene = render_window_scene(
                true_positions_m=positions,
                reported_positions_m=positions,
                sensor_node_ids=node_ids,
                clock_error_seconds_by_node={node: 0.0 for node in origins},
                source_m=centroid + distance * direction,
                nearest_in_band_snr_db=float(rng.uniform(*SNR_RANGE_DB)),
                seed=int(rng.integers(1 << 31)),
                observer_m=centroid,
            )
            out.append((f"{name}-{index}", scene, kind))
    return out


def _multi_node(scene: WindowScene) -> bool:
    return len(set(scene.sensor_node_ids.values())) > 1


def oracle_payload(scene: WindowScene) -> dict:
    nodes = sorted(set(scene.sensor_node_ids.values()))
    payload = {
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "sound_speed_mps": SOUND_SPEED_MPS,
        "mic_positions_m": [scene.reported_positions_m[sid].tolist() for sid in scene.sensor_ids],
        "channels": [scene.windows[sid].astype(float).tolist() for sid in scene.sensor_ids],
    }
    if _multi_node(scene):
        payload["array_index_by_channel"] = [nodes.index(scene.sensor_node_ids[sid]) for sid in scene.sensor_ids]
    return payload


def python_localize(localizer, scene: WindowScene) -> dict:
    result = localizer.localize(
        scene.reported_positions_m,
        scene.windows,
        SAMPLE_RATE_HZ,
        SCENE_TEMPERATURE_C,
        SCENE_HUMIDITY_FRACTION,
        sensor_node_ids=scene.sensor_node_ids if _multi_node(scene) else None,
    )
    return {
        "position_m": list(result.position_m),
        "position_covariance_m2": result.position_covariance_m2,
        "range_projection_mode": result.range_projection_mode,
        "range_observability": result.range_observability,
        "residual_rms_seconds": result.residual_rms_seconds,
    }


def score_result(case_id: str, result: dict | None, failure: Exception | None, scene: WindowScene, kind: str) -> SideOutcome:
    outcome = SideOutcome(case_id=case_id, error_unit="position_m" if kind == "position" else "bearing_deg")
    if isinstance(failure, LocalizationError) or (result is not None and result.get("resolved_algorithm", RUST_RESOLVED_OK) != RUST_RESOLVED_OK):
        outcome.degraded = True
        return outcome
    if failure is not None or result is None:
        outcome.errored = True
        outcome.error_text = f"{type(failure).__name__}: {failure}" if failure is not None else "no result"
        return outcome
    position = result.get("position_m")
    if position is None:
        outcome.degraded = True
        return outcome
    if not is_finite_vector(position):
        outcome.nan = True
        return outcome
    residual = result.get("residual_rms_seconds")
    outcome.non_converged = residual is not None and residual > NON_CONVERGENCE_RESIDUAL_SAMPLE_PERIODS / SAMPLE_RATE_HZ
    if kind == "position":
        outcome.error_value = float(np.linalg.norm(np.asarray(position, dtype=np.float64) - scene.truth_m))
    else:
        outcome.error_value = bearing_error_deg(position, scene.truth_m, scene.observer_m)
    return outcome


def _rust_runs(binary, scene: WindowScene, repeats: int) -> tuple[dict | None, Exception | None, float | None, float | None]:
    """(result, failure, median warm compute seconds, median round-trip seconds).

    srp-oracle takes one window per process: ``compute_repeats`` runs one
    untimed warm-up solve plus ``repeats`` timed ones in that process, and
    ``repeats`` separate single-solve processes give the production round trip.
    """
    payload = oracle_payload(scene)
    try:
        timed, _ = run_oracle(binary, ORACLE_MODE, {**payload, "compute_repeats": repeats + 1})
        calls = [run_oracle(binary, ORACLE_MODE, payload)[1] for _ in range(repeats)]
    except Exception as exc:  # noqa: BLE001 - a failed oracle run is a scored error
        return None, exc, None, None
    return timed, None, float(np.median(timed["compute_seconds_runs"][1:])), float(np.median(calls))


def run_pair(binary, *, cases_per_layout: int, repeats: int, seed: int, e5_cells: list[E5CellScene] | None) -> PairReport:
    localizer = python_localizer()
    scenes = synthetic_scenes(cases_per_layout, seed)
    python_warm_up(lambda: python_localize(localizer, scenes[0][1]))
    python_outcomes, rust_outcomes = [], []
    for case_id, scene, kind in scenes:
        result, failure, seconds = timed_python_call(lambda scene=scene: python_localize(localizer, scene), repeats)
        outcome = score_result(case_id, result, failure, scene, kind)
        outcome.compute_seconds = outcome.call_seconds = seconds
        python_outcomes.append(outcome)
        result, failure, compute, call = _rust_runs(binary, scene, repeats)
        outcome = score_result(case_id, result, failure, scene, kind)
        outcome.compute_seconds, outcome.call_seconds = compute, call
        rust_outcomes.append(outcome)
    return PairReport(
        pair="srp_phat_window",
        python_path="SRPPhatLocalizer (GCC-PHAT pairs + Cartesian solve)",
        rust_path="srp_phat::estimate_tetrahedral_steering_with_solve_constraints (srp-oracle)",
        outcomes={"python": python_outcomes, "rust": rust_outcomes},
        envelope=None if e5_cells is None else _envelope(localizer, binary, e5_cells),
        envelope_note="every E5 cell, estimator level (the cell's rendered 80 ms window, reported clocks and positions)",
        notes=[
            "Bearing error on the lone tetra, position error on the four-tetra spread. Rust call time includes "
            "JSON-encoding the 80 ms of samples per channel (the srp-oracle input format).",
        ],
    )


def _envelope(localizer, binary, e5_cells: list[E5CellScene]) -> list[EnvelopeCell]:
    out = []
    for cell in e5_cells:
        cell_id, guaranteed, max_honest = e5_cell_meta(cell)
        envelope_cell = EnvelopeCell(cell_id=cell_id, guaranteed=guaranteed, max_honest=max_honest)
        try:
            python = python_localize(localizer, cell.scene)
        except Exception:  # noqa: BLE001 - a refused or raising solve scores as no fix
            python = None
        rust, _failure, _compute, _call = _rust_runs(binary, cell.scene, 1)
        if rust is not None and (rust.get("resolved_algorithm") != RUST_RESOLVED_OK or rust.get("position_m") is None):
            rust = None
        for language, result in (("python", python), ("rust", rust)):
            fix = result is not None and is_finite_vector(result.get("position_m"))
            score = score_e5_estimate(
                cell,
                position_m=result["position_m"] if fix else None,
                covariance_m2=result.get("position_covariance_m2") if fix else None,
                range_projection_mode=normalize_range_mode(result.get("range_projection_mode")) if fix else None,
                range_observability=result.get("range_observability") if fix else None,
            )
            envelope_cell.achieved[language] = score.achieved
            envelope_cell.passed[language] = score.passed
        out.append(envelope_cell)
    return out
