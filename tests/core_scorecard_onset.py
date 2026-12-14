"""Scorecard pair 3: onset clustering (onset-SRP over a multi-node window).

Python ``onset_srp_clustering.localize_onset_clusters`` with default
``Settings`` vs Rust ``minimappr_core::onset_clustering`` with its default
config (``onset-clustering-oracle``, ``untraced``); the parity gate pins the
two defaults equal. Inputs reuse the parity fixture's encoding
(``tests/onset_clustering_parity_cases.oracle_case``), so both sides see
bit-identical f64 signals.

Cases: one seeded linear-FM call per 0.9 s window at 12 kHz
(``synthetic_entity_scenarios`` renderer, as the parity goldens), over three
5 cm-tetra layouts: the 20 m triangle, a 40 m triangle and the parity
fixture's raised four-node layout. The first accepted cluster is scored by
horizontal error, since the three-node layouts are coplanar and cannot
resolve height. A window with no accepted cluster counts as degraded.

Envelope: not measured. E5 cells are 48 kHz 80 ms windows with up to ~3 s
cross-node lags at 1 km; onset clustering consumes 0.9 s multi-node windows,
so the cells do not map onto its input without a separate harness.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from minimappr.config import Settings
from minimappr.core.onset_srp_clustering import localize_onset_clusters
from minimappr.core.onset_srp_types import CLUSTER_STATUS_ACCEPTED
from minimappr.sim.synthetic_entity_scenarios import SyntheticCall, SyntheticEntityScenario, render_node_audio, _sensor_positions
from tests.core_scorecard_common import (
    NON_CONVERGENCE_RESIDUAL_SAMPLE_PERIODS,
    PairReport,
    SideOutcome,
    is_finite_vector,
    rust_batch_compute,
    rust_round_trips,
    python_warm_up,
    timed_python_call,
)
from tests.onset_clustering_parity_cases import (
    FAR_FIELD_DEFAULT_RANGE_M,
    INTERPOLATION_FACTOR,
    NON_PLANAR_NODE_ORIGINS_M,
    SAMPLE_RATE_HZ,
    SOUND_SPEED_MPS,
    SPAN_S,
    oracle_case,
)

ORACLE_MODE = "onset-clustering-oracle"
CALL_START_S = 1.0
CALL_DURATION_S = 0.3
SCENARIO_DURATION_S = 2.0
SWEEP_START_RANGE_HZ = (1500.0, 3500.0)
SWEEP_SPAN_RANGE_HZ = (400.0, 1800.0)
SOURCE_AMPLITUDE_RANGE = (0.3, 4.0)
HORIZONTAL_RADIUS_RANGE_M = (2.0, 60.0)
SOURCE_HEIGHT_RANGE_M = (1.0, 8.0)
LAYOUTS = {
    "triangle_20m": {"node-a": (0.0, 0.0, 0.0), "node-b": (20.0, 0.0, 0.0), "node-c": (10.0, 18.0, 0.0)},
    "triangle_40m": {"node-a": (0.0, 0.0, 0.0), "node-b": (40.0, 0.0, 0.0), "node-c": (20.0, 36.0, 0.0)},
    "raised_four_node": dict(NON_PLANAR_NODE_ORIGINS_M),
}


def synthetic_windows(cases_per_layout: int, seed: int) -> list[dict]:
    """[{case_id, signals, positions, node_ids, truth_m}] (signals as the parity fixture builds them)."""
    rng = np.random.default_rng(seed)
    out = []
    for layout_name, origins in LAYOUTS.items():
        centroid = np.mean(np.asarray(list(origins.values()), dtype=np.float64), axis=0)
        for index in range(cases_per_layout):
            angle = rng.uniform(0.0, 2.0 * np.pi)
            radius = rng.uniform(*HORIZONTAL_RADIUS_RANGE_M)
            truth = np.array([centroid[0] + radius * np.cos(angle), centroid[1] + radius * np.sin(angle), rng.uniform(*SOURCE_HEIGHT_RANGE_M)])
            sweep_start = rng.uniform(*SWEEP_START_RANGE_HZ)
            call = SyntheticCall(
                event_id="e0", individual_id="i0", species_label="bird", position_m=tuple(float(v) for v in truth),
                start_s=CALL_START_S, duration_s=CALL_DURATION_S, sweep_start_hz=sweep_start,
                sweep_end_hz=sweep_start + rng.uniform(*SWEEP_SPAN_RANGE_HZ),
                source_amplitude=float(rng.uniform(*SOURCE_AMPLITUDE_RANGE)),
            )
            scenario = SyntheticEntityScenario(
                name=f"scorecard-{layout_name}-{index}", description="", duration_s=SCENARIO_DURATION_S, calls=(call,),
            )
            scenario = dataclasses.replace(scenario, node_origins_m=dict(origins))
            audio = render_node_audio(scenario, SAMPLE_RATE_HZ, int(rng.integers(1 << 31)))
            positions_by_node = _sensor_positions(scenario)
            start, stop = (int(t * SAMPLE_RATE_HZ) for t in SPAN_S)
            signals, positions, node_ids = {}, {}, {}
            for node in sorted(audio):
                for channel in range(audio[node].shape[0]):
                    sensor_id = f"{node}:ch{channel}"
                    signals[sensor_id] = audio[node][channel, start:stop].astype(np.float64)
                    positions[sensor_id] = np.asarray(positions_by_node[node][channel], dtype=np.float64)
                    node_ids[sensor_id] = node
            out.append({
                "case_id": f"{layout_name}-{index}", "signals": signals, "positions": positions,
                "node_ids": node_ids, "truth_m": truth,
            })
    return out


def python_window(item: dict, config) -> dict:
    result = localize_onset_clusters(
        sensor_signals=item["signals"],
        sensor_positions=item["positions"],
        sensor_node_ids=item["node_ids"],
        sample_rate_hz=SAMPLE_RATE_HZ,
        sound_speed_mps=SOUND_SPEED_MPS,
        config=config,
        interpolation_factor=INTERPOLATION_FACTOR,
        far_field_default_range_m=FAR_FIELD_DEFAULT_RANGE_M,
    )
    return {
        "clusters": [
            {
                "position_m": [float(v) for v in cluster.position_m],
                "status": cluster.status,
                "range_projection_mode": cluster.range_projection_mode,
                "residual_rms_seconds": cluster.residual_rms_seconds,
            }
            for cluster in result.clusters
        ]
    }


def score_result(case_id: str, result: dict | None, failure: Exception | None, truth_m: np.ndarray) -> SideOutcome:
    outcome = SideOutcome(case_id=case_id, error_unit="horizontal_m")
    if failure is not None or result is None or "error" in result:
        outcome.errored = True
        outcome.error_text = f"{type(failure).__name__}: {failure}" if failure is not None else str((result or {}).get("error"))
        return outcome
    accepted = [cluster for cluster in result["clusters"] if cluster["status"] == CLUSTER_STATUS_ACCEPTED]
    if not accepted:
        outcome.degraded = True
        return outcome
    primary = accepted[0]
    if not is_finite_vector(primary["position_m"]):
        outcome.nan = True
        return outcome
    residual = primary.get("residual_rms_seconds")
    outcome.non_converged = residual is not None and residual > NON_CONVERGENCE_RESIDUAL_SAMPLE_PERIODS / SAMPLE_RATE_HZ
    outcome.error_value = float(np.linalg.norm((np.asarray(primary["position_m"], dtype=np.float64) - truth_m)[:2]))
    return outcome


def _rust_case(item: dict) -> dict:
    return {**oracle_case(item["signals"], item["positions"], item["node_ids"], {}), "untraced": True}


def run_pair(binary, *, cases_per_layout: int, repeats: int, seed: int) -> PairReport:
    items = synthetic_windows(cases_per_layout, seed)
    config = Settings().onset_srp_clustering_config()
    python_warm_up(lambda: python_window(items[0], config))
    python_outcomes = []
    for item in items:
        result, failure, seconds = timed_python_call(lambda item=item: python_window(item, config), repeats)
        outcome = score_result(item["case_id"], result, failure, item["truth_m"])
        outcome.compute_seconds = outcome.call_seconds = seconds
        python_outcomes.append(outcome)
    cases = [_rust_case(item) for item in items]
    rust_results, rust_compute = rust_batch_compute(binary, ORACLE_MODE, cases, repeats)
    rust_calls = rust_round_trips(binary, ORACLE_MODE, cases)
    rust_outcomes = []
    for item, result, compute, call in zip(items, rust_results, rust_compute, rust_calls):
        outcome = score_result(item["case_id"], result, None, item["truth_m"])
        outcome.compute_seconds, outcome.call_seconds = compute, call
        rust_outcomes.append(outcome)
    return PairReport(
        pair="onset_clustering",
        python_path="onset_srp_clustering.localize_onset_clusters",
        rust_path="onset_clustering::localize_onset_clusters (onset-clustering-oracle)",
        outcomes={"python": python_outcomes, "rust": rust_outcomes},
        envelope=None,
        envelope_note="not measured (E5 cells are 80 ms / 48 kHz windows; no onset-window E5 harness exists)",
        notes=["First accepted cluster's horizontal error (one call per window)."],
    )
