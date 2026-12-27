#!/usr/bin/env python3
"""Stated regions of bearings with uncertain clocks: one solver build against another.

The clock term corrects the pair covariance. Added to a bearing's cone it gave negative variances.
Leaving it out there made the stated bearing too narrow (development seeds, Rust: the true direction
inside 0.68 of the regions instead of 0.85), so this also compares how often the region holds it, and
how wide it is. The limits were committed before the held-out seeds were scored.

Run ``solve`` once per build, with that build first on PYTHONPATH, then ``compare``:

    PYTHONPATH=OLD:OLD/target/ext python scripts/measure_clock_term_region.py solve old.json --first-seed 33000 --seeds 100
    PYTHONPATH=NEW:NEW/target/ext python scripts/measure_clock_term_region.py solve new.json --first-seed 33000 --seeds 100
    PYTHONPATH=NEW python scripts/measure_clock_term_region.py compare old.json new.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from minimappr.core import cartesian_tdoa as localization_code
from minimappr.core.range_projection import RANGE_REFINED
from tests.outlier_error_scenes import GEOMETRIES, SITE_DIAMETERS_M, OutlierSceneSpec, draw_outlier_scene
from tests.tdoa_solver_parity_cases import _outlier_scene_case, run_python_case

ENGINES = ("python", "rust")
CLOCKS = ("holdover", "ntp", "gps+ntp")
ENVIRONMENTS = ("exact", "all")
WRONG_PEAK_RATES = (0.0, 0.1)
# Plain least squares (the default) and the outlier refit, which gives a bearing no clock term.
OUTLIER_SCALES_S = (0.0, 1.0e-4)
FAR_FIELD_MAX_RANGE_M = 5_000.0
CHI2_95_TWO_AXES = 5.991
# Rounding of a singular region; relative to its largest variance.
NEGATIVE_VARIANCE_SHARE = -1.0e-9
BOOTSTRAP_DRAWS = 2_000

# ---- limits ----
# No region of the new build has a negative variance; the old build must show the flaw.
# Position, mode and confidence are bit-identical, and only bearings or flawed regions change.
# Over the changed regions the true direction is not proven to be inside less often ...
COVERAGE_CHANGE_UPPER_BOUND_FLOOR = 0.0
# ... also counting only those the old build stated without a negative variance, and in no
# geometry, clock and engine by more than this.
LARGEST_SLICE_COVERAGE_LOSS = 0.10
# Coverage alone cannot fail a region that is too wide. The change only takes away what was
# negative, so regions that were sound before stay as wide in the median, and none grows by
# more than the range itself. The outlier refit is left as it was.
LARGEST_MEDIAN_WIDENING = 1.10
ROUNDING = 1.0e-6


def specs(first_seed: int, seeds: int) -> list[OutlierSceneSpec]:
    return [
        OutlierSceneSpec(geometry, diameter_m, clock, environment, wrong_peak_rate, seed)
        for seed in range(first_seed, first_seed + seeds)
        for geometry, diameter_m, clock, environment, wrong_peak_rate in itertools.product(
            GEOMETRIES, SITE_DIAMETERS_M, CLOCKS, ENVIRONMENTS, WRONG_PEAK_RATES
        )
    ]


def across_line_of_sight(offset_m: np.ndarray, covariance_m2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    across = np.linalg.svd(offset_m[None, :] / np.linalg.norm(offset_m))[2][1:]
    return across, across @ covariance_m2 @ across.T


def direction_inside(position_m: np.ndarray, covariance_m2: np.ndarray, centroid_m: np.ndarray, source_m: np.ndarray) -> bool:
    """Is the true direction inside the region's 95 % ellipse across the line of sight?"""
    offset_m, true_m = position_m - centroid_m, source_m - centroid_m
    range_m = float(np.linalg.norm(offset_m))
    along_m = float(true_m @ offset_m / range_m)
    if along_m <= 0.0:
        return False
    across, lateral_m2 = across_line_of_sight(offset_m, covariance_m2)
    if np.linalg.eigvalsh(lateral_m2)[0] <= 0.0:
        return False
    miss_m = across @ true_m * (range_m / along_m)
    return bool(miss_m @ np.linalg.solve(lateral_m2, miss_m) <= CHI2_95_TWO_AXES)


def solve_scene(task: tuple[OutlierSceneSpec, float]) -> list[dict]:
    import minimappr_py

    spec, outlier_scale_s = task

    scene = draw_outlier_scene(spec)
    clocks = {scene.sensor_node_ids[sensor]: std_s for sensor, std_s in scene.sensor_clock_std_s.items()}
    case = _outlier_scene_case(spec, clock_offset_std_s=clocks, far_field_max_range_m=FAR_FIELD_MAX_RANGE_M, tdoa_outlier_scale_seconds=outlier_scale_s)
    centroid_m = np.mean(list(scene.sensor_positions.values()), axis=0)
    rows = []
    for engine in ENGINES:
        try:
            solved = run_python_case(case) if engine == "python" else minimappr_py.solve_cartesian_tdoa(case)
        except (ValueError, np.linalg.LinAlgError):
            solved = {"error": "no solution"}
        row = {"scene": [spec.geometry, spec.diameter_m, spec.clock, spec.environment, spec.wrong_peak_rate, spec.seed], "engine": engine, "outlier_scale_s": outlier_scale_s}
        if "error" not in solved:
            covariance_m2 = np.asarray(solved["covariance_m2"], dtype=np.float64)
            variances_m2 = np.linalg.eigvalsh(covariance_m2)
            row |= {name: solved[name] for name in ("position_m", "covariance_m2", "confidence", "range_projection_mode")}
            row["negative"] = bool(variances_m2[0] < NEGATIVE_VARIANCE_SHARE * variances_m2[-1])
            offset_m = np.asarray(solved["position_m"]) - centroid_m
            # A solve that stops at the centre of the nodes states no direction at all.
            row["has_direction"] = bool(np.linalg.norm(offset_m) > 0.0)
            row["inside"] = row["has_direction"] and direction_inside(np.asarray(solved["position_m"]), covariance_m2, centroid_m, scene.source_m)
            row["reach_m"] = max(float(np.linalg.norm(offset_m)), scene.aperture_m)
            if row["has_direction"]:
                row["lateral_variances_m2"] = np.linalg.eigvalsh(across_line_of_sight(offset_m, covariance_m2)[1]).tolist()
        rows.append(row)
    return rows


def coverage_change(pairs: list[tuple[dict, dict]]) -> tuple[float, float, float]:
    """New minus old coverage with its 95 % interval; a seed's scenes share a layout, so seeds are drawn."""
    seeds = sorted({old["scene"][-1] for old, _ in pairs})
    change, count = np.zeros(len(seeds)), np.zeros(len(seeds))
    for old, new in pairs:
        index = seeds.index(old["scene"][-1])
        change[index] += new["inside"] - old["inside"]
        count[index] += 1
    picks = np.random.default_rng(0).integers(len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
    low, high = np.percentile(change[picks].sum(axis=1) / count[picks].sum(axis=1), (2.5, 97.5))
    return float(change.sum() / count.sum()), float(low), float(high)


def compare(old_rows: list[dict], new_rows: list[dict]) -> bool:
    checks: list[bool] = []

    def verdict(passes: bool, text: str) -> None:
        checks.append(passes)
        print(f"{'PASS' if passes else 'FAIL'}  {text}")

    identity = lambda row: (row["scene"], row["engine"], row["outlier_scale_s"])  # noqa: E731
    if [identity(row) for row in old_rows] != [identity(row) for row in new_rows]:
        raise RuntimeError("the two files hold different scenes")
    for solver, scale_s in itertools.product(ENGINES, OUTLIER_SCALES_S):
        engine = f"{solver}, {'refit' if scale_s else 'plain'}"
        pairs = [(old, new) for old, new in zip(old_rows, new_rows) if (old["engine"], old["outlier_scale_s"]) == (solver, scale_s)]
        kept = ("position_m", "confidence", "range_projection_mode")
        moved = sum(any(old.get(name) != new.get(name) for name in kept) for old, new in pairs)
        changed = [(old, new) for old, new in pairs if old.get("covariance_m2") != new.get("covariance_m2")]
        if scale_s > 0.0:
            verdict(not changed and not moved, f"{engine}: {len(changed)} regions and {moved} positions changed of {len(pairs)}")
            continue
        negative = [sum(row.get("negative", False) for row in rows) for rows in zip(*pairs)]
        verdict(negative[0] > 0 and negative[1] == 0, f"{engine}: negative variances in {negative[0]} -> {negative[1]} of {len(pairs)} regions")
        verdict(moved == 0, f"{engine}: {moved} positions, modes or confidences changed")
        # Past the envelope a "range fix" has a capped range axis, like a bearing.
        unexpected = sum(
            old["range_projection_mode"] == RANGE_REFINED and not old["negative"] and np.linalg.norm(old["position_m"]) <= FAR_FIELD_MAX_RANGE_M
            for old, _ in changed
        )
        verdict(unexpected == 0, f"{engine}: {len(changed)} regions changed, {unexpected} of them sound regions of measured ranges")
        usable = [(old, new) for old, new in changed if not old["negative"] and old["has_direction"]]
        for label, chosen in (("all changed", changed), ("changed, sound before", usable)):
            if not chosen:
                print(f"      {engine}, {label}: none")
                continue
            change, low, high = coverage_change(chosen)
            shares = [np.mean([row["inside"] for row in rows]) for rows in zip(*chosen)]
            verdict(high >= COVERAGE_CHANGE_UPPER_BOUND_FLOOR, f"{engine}, {label} ({len(chosen)}): true direction inside {shares[0]:.3f} -> {shares[1]:.3f}, {change:+.3f} [{low:+.3f}, {high:+.3f}]")
        sizes = [np.array([row["lateral_variances_m2"] for row in rows]) for rows in zip(*usable)]
        # Geometric mean of the two standard deviations across the line of sight.
        widening = float(np.median((sizes[1].prod(axis=1) / sizes[0].prod(axis=1)) ** 0.25))
        verdict(widening <= LARGEST_MEDIAN_WIDENING, f"{engine}: median width across the line of sight {widening:.2f} times that before")
        reach_m = np.array([new["reach_m"] for _, new in usable])
        beyond = int(np.sum(sizes[1][:, 1] > (1.0 + ROUNDING) * (sizes[0][:, 1] + reach_m**2)))
        verdict(beyond == 0, f"{engine}: {beyond} regions widened by more than the range itself")
        for geometry, clock in itertools.product(GEOMETRIES, CLOCKS):
            chosen = [(old, new) for old, new in changed if (old["scene"][0], old["scene"][2]) == (geometry, clock)]
            if chosen:
                change = np.mean([new["inside"] - old["inside"] for old, new in chosen])
                verdict(change >= -LARGEST_SLICE_COVERAGE_LOSS, f"{engine}, {geometry}, {clock} ({len(chosen)}): {change:+.3f}")
    return all(checks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    solving = commands.add_parser("solve")
    solving.add_argument("output", type=Path)
    solving.add_argument("--first-seed", type=int, default=0)
    solving.add_argument("--seeds", type=int, default=10)
    solving.add_argument("--workers", type=int, default=4)
    comparing = commands.add_parser("compare")
    comparing.add_argument("old", type=Path)
    comparing.add_argument("new", type=Path)
    arguments = parser.parse_args()
    print(f"solver code: {localization_code.__file__}", file=sys.stderr)
    if arguments.command == "compare":
        return 0 if compare(*(json.loads(path.read_text(encoding="utf-8")) for path in (arguments.old, arguments.new))) else 1
    with ProcessPoolExecutor(arguments.workers) as pool:
        tasks = list(itertools.product(specs(arguments.first_seed, arguments.seeds), OUTLIER_SCALES_S))
        rows = [row for scene_rows in pool.map(solve_scene, tasks, chunksize=8) for row in scene_rows]
    arguments.output.write_text(json.dumps(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
