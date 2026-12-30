#!/usr/bin/env python3
"""Do stated 95 % regions hold the truth when stated node positions really are wrong?

Each call is a fresh scene (``tests/pair_weight_scenes.py``): one clear caller, GPS clocks, no
echoes, and every node really off its stated position by a new draw with the stated per-axis
standard deviation. It is solved through the production dispatcher. Coverage is over the calls
that get a position; bearings and failed calls are counted beside it. A row fails only if the
whole 95 % (Wilson) interval of its coverage lies outside 90-98 %.

    python scripts/measure_node_position_coverage.py
    python scripts/measure_node_position_coverage.py --algorithm gcc_phat --calls 200
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Every solve runs in a pool of processes; BLAS threads inside them cost many times the CPU they
# save. Set before NumPy is imported, which is when the libraries read it.
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.quick_check_verdict import CHI2_95_TWO_AXES  # noqa: E402
from scripts.measure_pair_timing_weights import score  # noqa: E402
from scripts.solver_route import (  # noqa: E402
    ALGORITHM_CHOICES,
    ALGORITHM_HELP,
    plain_result,
    production_dispatcher,
    scene_call,
    solve_call,
)
from minimappr.core.localization import LocalizationError  # noqa: E402
from tests.pair_weight_scenes import HUMIDITY_FRACTION, SAMPLE_RATE_HZ, TEMPERATURE_C, SceneSpec, draw_scene  # noqa: E402
from tests.scene_path_effects import source_inside_network  # noqa: E402

LAYOUT_NAMES = ("5 points, 60 m", "3 tetras, 50 m")
STATED_POSITION_STDS_M = (0.3, 1.5, 3.0)
# One sharp broadband call well above the noise: its delays are measured to millimetres, so what
# moves a fix is the position error.
CALL_KIND, CALL_SNR_BAND = "impulse", "strong"
ACCEPTED_COVERAGE = (0.90, 0.98)
WILSON_Z = 1.959964
DEFAULT_CALLS = 1000
DEFAULT_WORKERS = 10

_dispatcher = None


def wilson_interval(hits: int, count: int) -> tuple[float, float]:
    if count == 0:
        return 0.0, 1.0
    share = hits / count
    denominator = 1.0 + WILSON_Z**2 / count
    centre = (share + WILSON_Z**2 / (2.0 * count)) / denominator
    half = WILSON_Z * math.sqrt(share * (1.0 - share) / count + WILSON_Z**2 / (4.0 * count**2)) / denominator
    return centre - half, centre + half


def row_verdict(hits: int, count: int) -> str:
    """FAIL only when the whole interval lies outside the accepted range; no fixes proves nothing."""
    if count == 0:
        return "NO FIXES"
    low, high = wilson_interval(hits, count)
    return "FAIL" if high < ACCEPTED_COVERAGE[0] or low > ACCEPTED_COVERAGE[1] else "pass"


def coverage_spec(layout: str, std_m: float, seed: int) -> SceneSpec:
    return SceneSpec(
        layout, "around", CALL_SNR_BAND, seed, CALL_KIND, clock_class="gps", echoes=False, node_position_error_std_m=std_m
    )


def _start(algorithm: str | None) -> None:
    import logging

    global _dispatcher
    logging.disable(logging.WARNING)
    _dispatcher = production_dispatcher(algorithm)


def _call(spec: SceneSpec) -> dict:
    scene = draw_scene(spec)
    call = scene_call(scene, sample_rate_hz=SAMPLE_RATE_HZ, temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION)
    row = {
        "layout": spec.layout, "std_m": spec.node_position_error_std_m, "outcome": "nothing", "solver": None,
        "inside": source_inside_network(scene.sensor_positions, scene.sensor_node_ids, scene.source_m),
    }
    try:
        result = plain_result(solve_call(_dispatcher, call))
    except LocalizationError:
        return row
    row |= score(scene, result["position_m"], result["covariance_m2"], result["mode"])
    row["solver"] = result["solver"]
    if result["covariance_m2"] is not None:
        determinant = float(np.linalg.det(np.asarray(result["covariance_m2"])[:2, :2]))
        row["area_m2"] = math.pi * CHI2_95_TWO_AXES * math.sqrt(max(determinant, 0.0))
    return row


def describe(rows: list[dict]) -> str:
    fixes = [row for row in rows if row["outcome"] == "position"]
    hits = sum(row["chi2"] is not None and row["chi2"] <= CHI2_95_TWO_AXES for row in fixes)
    if not fixes:
        return f"| {len(rows)} | 0 | - | - | - | - | - |"
    low, high = wilson_interval(hits, len(fixes))
    without = Counter(row["outcome"] for row in rows if row["outcome"] != "position")
    # A position that states no region holds the truth in none: counted as a miss, but shown.
    no_region = sum(row["chi2"] is None for row in fixes)
    return (
        f"| {len(rows)} | {len(fixes)} ({without['bearing']} bearing, {without['nothing']} nothing; {no_region} without region) "
        f"| {hits / len(fixes):.1%} [{low:.1%}, {high:.1%}] | {np.median([row['horizontal_m'] for row in fixes]):.2f} "
        f"| {np.median([row['area_m2'] for row in fixes if 'area_m2' in row]):.3g} |"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", choices=ALGORITHM_CHOICES, help=ALGORITHM_HELP)
    parser.add_argument("--calls", type=int, default=DEFAULT_CALLS, help="per row")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    arguments = parser.parse_args()
    rows_wanted = [(layout, std_m) for layout in LAYOUT_NAMES for std_m in STATED_POSITION_STDS_M]
    # A new seed for every call of every row: a new position error each time.
    specs = [
        coverage_spec(layout, std_m, arguments.first_seed + row * arguments.calls + call)
        for row, (layout, std_m) in enumerate(rows_wanted)
        for call in range(arguments.calls)
    ]
    with ProcessPoolExecutor(
        arguments.workers, mp_context=multiprocessing.get_context("fork"), initializer=_start, initargs=(arguments.algorithm,)
    ) as pool:
        solved = list(pool.map(_call, specs, chunksize=2))
    print(f"solver {arguments.algorithm or 'production'}: {dict(Counter(row['solver'] for row in solved))}")
    print("| layout, stated std | where | calls | positions | coverage [95 %] | median error m | median region m2 | row |")
    print("|---|---|---|---|---|---|---|---|")
    failed = False
    for layout, std_m in rows_wanted:
        members = [row for row in solved if (row["layout"], row["std_m"]) == (layout, std_m)]
        fixes = [row for row in members if row["outcome"] == "position"]
        verdict = row_verdict(sum(row["chi2"] is not None and row["chi2"] <= CHI2_95_TWO_AXES for row in fixes), len(fixes))
        failed |= verdict != "pass"
        for where, chosen in (
            ("all", members),
            ("inside", [row for row in members if row["inside"]]),
            ("outside", [row for row in members if not row["inside"]]),
        ):
            print(f"| {layout}, {std_m} m | {where} {describe(chosen)} {verdict if where == 'all' else ''} |")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
