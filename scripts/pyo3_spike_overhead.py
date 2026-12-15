#!/usr/bin/env python3
"""Phase 4.1 spike: in-process pyo3 call overhead for the Cartesian TDOA solve.

Times three transports on the scorecard's seeded Cartesian cases
(``tests/core_scorecard_cartesian.synthetic_cases``):

  (a) Python ``cartesian_tdoa.solve_cartesian_tdoa`` (via ``run_python_case``),
  (b) ``minimappr_py.solve_cartesian_tdoa`` (pyo3, same Rust code as the oracle),
  (c) the sidecar ``tdoa-solver-oracle`` subprocess round trip (today's only
      Python-to-Rust path), plus the oracle's own in-process ``compute_seconds``.

Binding overhead per case = median pyo3 call - median oracle compute (dict
conversion both ways + GIL release).

Bit-for-bit check: ``solve_cartesian_tdoa_json`` (pyo3, case parsed by serde_json
like the oracle) must equal the oracle exactly. The dict path is *not* expected
to: serde_json (no ``float_roundtrip``) rounds some input floats 1 ULP off, so
the oracle solves slightly different numbers. The script reports how far the
dict path and the oracle drift apart because of that.

    python scripts/pyo3_spike_overhead.py                  # 40 cases/layout, 5 repeats
    python scripts/pyo3_spike_overhead.py --cases-per-layout 4 --repeats 2

Needs the extension installed: ``cd minimappr-py && maturin develop --release``.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.core_scorecard_cartesian import ORACLE_MODE, synthetic_cases  # noqa: E402
from tests.core_scorecard_common import rust_batch_compute, run_oracle, sidecar_binary  # noqa: E402
from tests.tdoa_solver_parity_cases import run_python_case  # noqa: E402

DEFAULT_CASES_PER_LAYOUT = 40
DEFAULT_REPEATS = 5
DEFAULT_SEED = 20261214
ORACLE_TIMING_KEY = "compute_seconds"
# Input-rounding drift above this is a different answer, not float noise.
DRIFT_REPORT_THRESHOLD_M = 1e-3


def strip_oracle_timing(result: dict) -> dict:
    return {key: value for key, value in result.items() if key != ORACLE_TIMING_KEY}


def per_case_call_seconds(call: Callable[[dict], object], cases: list[dict], repeats: int) -> list[list[float]]:
    """[case][repeat] wall seconds; one untimed warm-up call first."""
    call(cases[0])
    durations = []
    for case in cases:
        case_durations = []
        for _ in range(repeats):
            started = time.perf_counter()
            call(case)
            case_durations.append(time.perf_counter() - started)
        durations.append(case_durations)
    return durations


def quantiles_us(values) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64) * 1e6
    return float(np.quantile(array, 0.5)), float(np.quantile(array, 0.99))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases-per-layout", type=int, default=DEFAULT_CASES_PER_LAYOUT)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--profile", choices=("release", "debug"), default="release", help="sidecar build profile")
    args = parser.parse_args(argv)

    import minimappr_py  # noqa: PLC0415 - fail with a clear message only when the script runs

    items = synthetic_cases(args.cases_per_layout, args.seed)
    cases = [item["case"] for item in items]
    binary = sidecar_binary(args.profile)

    python_seconds = per_case_call_seconds(run_python_case, cases, args.repeats)
    pyo3_seconds = per_case_call_seconds(minimappr_py.solve_cartesian_tdoa, cases, args.repeats)
    oracle_results, oracle_compute_medians = rust_batch_compute(binary, ORACLE_MODE, cases, args.repeats)
    round_trip_seconds = [
        [run_oracle(binary, ORACLE_MODE, {"cases": [case]})[1] for _ in range(args.repeats)] for case in cases
    ]

    mismatches, dict_path_drift_m = [], []
    for item, case, oracle in zip(items, cases, oracle_results):
        oracle = strip_oracle_timing(oracle)
        if minimappr_py.solve_cartesian_tdoa_json(json.dumps(case)) != oracle:
            mismatches.append(item["case_id"])
        dict_result = minimappr_py.solve_cartesian_tdoa(case)
        if "position_m" in dict_result and "position_m" in oracle:
            dict_path_drift_m.append(
                float(np.max(np.abs(np.asarray(dict_result["position_m"]) - np.asarray(oracle["position_m"]))))
            )
    binding_overhead = [
        float(np.median(calls)) - compute for calls, compute in zip(pyo3_seconds, oracle_compute_medians)
    ]

    def flat(per_case: list[list[float]]) -> list[float]:
        return [value for case_values in per_case for value in case_values]

    rows = [
        ("(a) Python solve_cartesian_tdoa, in-process", flat(python_seconds)),
        ("(b) pyo3 minimappr_py.solve_cartesian_tdoa", flat(pyo3_seconds)),
        ("(c) sidecar oracle subprocess round trip", flat(round_trip_seconds)),
        ("Rust compute only (oracle compute_seconds, per-case median)", oracle_compute_medians),
        ("pyo3 binding overhead = (b) - compute (per-case median)", binding_overhead),
    ]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    print(
        f"pyo3 spike overhead, {platform.machine()} {platform.system()}, Python {platform.python_version()}, "
        f"commit {commit.stdout.strip() or 'unknown'}, sidecar {args.profile}, {len(cases)} cases x "
        f"{args.repeats} repeats, seed {args.seed}\n"
    )
    print("| Path | p50 (us) | p99 (us) |")
    print("|---|---:|---:|")
    for label, values in rows:
        p50, p99 = quantiles_us(values)
        print(f"| {label} | {p50:,.1f} | {p99:,.1f} |")
    print(f"\nBit-for-bit pyo3 JSON entry == oracle: {len(cases) - len(mismatches)}/{len(cases)} cases")
    drift = np.asarray(dict_path_drift_m)
    print(
        f"pyo3 dict entry vs oracle (serde_json input rounding): {int(np.count_nonzero(drift))}/{drift.size} cases "
        f"differ; max position difference p50 {np.median(drift):.3g} m, p99 {np.quantile(drift, 0.99):.3g} m, "
        f"max {drift.max():.3g} m; {int(np.count_nonzero(drift > DRIFT_REPORT_THRESHOLD_M))} cases over "
        f"{DRIFT_REPORT_THRESHOLD_M * 1e3:g} mm"
    )
    if mismatches:
        print(f"Mismatched cases: {mismatches[:10]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
