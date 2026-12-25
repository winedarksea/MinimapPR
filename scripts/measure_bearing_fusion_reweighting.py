"""Does the second (re-weighting) pass of the multi-node bearing fusion earn its place?

Runs the two-bird scene of ``tests/bearing_fusion_scene.py`` through ``fuse_bearings``
on identical trials in three variants:

* ``with``: the solve is re-weighted at the first fused range.
* ``without``: the first pass is the answer, position and covariance both.
* ``covariance_only`` (diagnostic): first-pass position, covariance re-evaluated at
  the fused range. Separates what the pass does to the position from what it does
  to the stated uncertainty.

Reported per cone statement and bird distance: false ranges (node a hears bird one,
b hears bird two), ranges recovered, position error when every node hears the same
bird (two and three nodes), and how often the stated 95 % region holds that bird.
Differences are ``with - without``, paired by seed, with a 95 % t interval.

    python scripts/measure_bearing_fusion_reweighting.py [--seeds 10] [--trials 1000] [--workers 4] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimappr.core import multi_node_bearing_fusion as fusion  # noqa: E402
from tests.bearing_fusion_scene import ConeStatement, TwoBirdTrial, two_bird_trials  # noqa: E402

VARIANTS = ("with", "without", "covariance_only")
MAX_RANGE_M = 6000.0
NOMINAL_COVERAGE = 0.95
REGION_CHI_SQUARE = float(stats.chi2.ppf(NOMINAL_COVERAGE, df=3))

BIRD_DISTANCE_BANDS_M = {
    "test 20-300": (20.0, 300.0),
    "near 20-50": (20.0, 50.0),
    "middle 50-150": (50.0, 150.0),
    "far 150-600": (150.0, 600.0),
}
# The test's own distance mix overlaps the three bands, so it stays out of the pool.
POOLED_BANDS = ("near 20-50", "middle 50-150", "far 150-600")
# Per node a, b, c; the two-node scenes use the first two.
CONE_STATEMENTS = {
    "equal": ((50.0, 0.8), (50.0, 0.8), (50.0, 0.8)),
    "ranges differ": ((20.0, 0.8), (200.0, 0.8), (50.0, 0.8)),
    "confidences differ": ((50.0, 0.9), (50.0, 0.3), (50.0, 0.6)),
    "both differ": ((20.0, 0.9), (200.0, 0.3), (50.0, 0.6)),
}
NODE_COUNTS = (2, 3)


@dataclass(frozen=True, slots=True)
class Condition:
    node_count: int
    cones: str
    band: str


@contextmanager
def fusion_variant(variant: str) -> Iterator[None]:
    """Replace the second intersection of every solve, leaving the product code as it is."""

    if variant == "with":
        yield
        return
    original_solve, original_intersection = fusion._solve_selection, fusion._weighted_intersection
    first_pass_of_current_solve: list = []

    def solve_selection(selected, gates):
        first_pass_of_current_solve.clear()
        return original_solve(selected, gates)

    def weighted_intersection(*args):
        if not first_pass_of_current_solve:
            first_pass_of_current_solve.append(original_intersection(*args))
            return first_pass_of_current_solve[0]
        first_pass = first_pass_of_current_solve[0]
        if variant == "without":
            return first_pass
        second_pass = original_intersection(*args)
        return second_pass if isinstance(second_pass, str) else (first_pass[0], second_pass[1])

    fusion._solve_selection, fusion._weighted_intersection = solve_selection, weighted_intersection
    try:
        yield
    finally:
        fusion._solve_selection, fusion._weighted_intersection = original_solve, original_intersection


def _score_trial(trial: TwoBirdTrial) -> tuple[float, float, float, float]:
    """(position error m, recovered, squared Mahalanobis distance, false range); NaN when not fused."""

    false_range = np.nan
    if len(trial.true_cones) == 2:
        cross = fusion.fuse_bearings(trial.cross_pair, max_range_m=MAX_RANGE_M)
        false_range = float(isinstance(cross, fusion.BearingFusionResult))
    fused = fusion.fuse_bearings(trial.true_cones, max_range_m=MAX_RANGE_M)
    if not isinstance(fused, fusion.BearingFusionResult):
        return np.nan, 0.0, np.nan, false_range
    error = fused.position_m - trial.bird_one_m
    return (
        float(np.linalg.norm(error)),
        float(trial.is_recovered(fused.position_m)),
        float(error @ np.linalg.solve(fused.covariance_m2, error)),
        false_range,
    )


def run_seed(condition: Condition, seed: int, trial_count: int) -> dict[str, np.ndarray]:
    """Per variant, one row per trial of ``_score_trial``; the same trials for each."""

    statements = tuple(ConeStatement(*s) for s in CONE_STATEMENTS[condition.cones][: condition.node_count])
    trials = list(
        two_bird_trials(
            trial_count, seed, bird_distance_range_m=BIRD_DISTANCE_BANDS_M[condition.band], cone_statements=statements
        )
    )
    scores = {}
    for variant in VARIANTS:
        with fusion_variant(variant):
            scores[variant] = np.array([_score_trial(trial) for trial in trials])
    return scores


Mask = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _fused(rows: np.ndarray) -> np.ndarray:
    return np.isfinite(rows[:, 0])


def _recovered(rows: np.ndarray) -> np.ndarray:
    return rows[:, 1] > 0.0


# Which ranges a figure covers, given a variant's rows and those of its counterpart.
RANGE_SETS: dict[str, Mask] = {
    "recovered by both": lambda own, other: _recovered(own) & _recovered(other),
    "all recovered": lambda own, other: _recovered(own),
    "fused by both": lambda own, other: _fused(own) & _fused(other),
    "all fused": lambda own, other: _fused(own),
}


def summarize(own: np.ndarray, other: np.ndarray) -> dict[str, float]:
    summary = {
        "false ranges %": 100.0 * float(np.mean(own[:, 3])),
        "recovered %": 100.0 * float(np.mean(own[:, 1])),
    }
    for name, range_set in RANGE_SETS.items():
        rows = own[range_set(own, other)]
        inside = rows[:, 2] <= REGION_CHI_SQUARE
        coverage = float(np.mean(inside)) if len(rows) else np.nan
        summary[f"median error m, {name}"] = float(np.median(rows[:, 0])) if len(rows) else np.nan
        summary[f"p90 error m, {name}"] = float(np.percentile(rows[:, 0], 90)) if len(rows) else np.nan
        summary[f"coverage %, {name}"] = 100.0 * coverage
        summary[f"coverage gap to 95 %, {name}"] = 100.0 * abs(coverage - NOMINAL_COVERAGE)
    return summary


def paired_difference(first: list[float], second: list[float]) -> tuple[float, float]:
    """(mean of first - second across seeds, half-width of its 95 % t interval)."""

    differences = np.array(first) - np.array(second)
    standard_error = float(np.std(differences, ddof=1)) / np.sqrt(len(differences))
    return float(np.mean(differences)), float(stats.t.ppf(0.975, df=len(differences) - 1)) * standard_error


def compare(scores_by_seed: list[dict[str, np.ndarray]]) -> dict[str, dict]:
    """Per figure: each variant's mean over seeds and the paired differences to ``without``."""

    # `without` is the common counterpart; its own common set is the one shared with `with`.
    summaries = {
        variant: [
            summarize(scores[variant], scores["with" if variant == "without" else "without"])
            for scores in scores_by_seed
        ]
        for variant in VARIANTS
    }
    comparison = {}
    for figure in summaries["with"][0]:
        values = {variant: [summary[figure] for summary in summaries[variant]] for variant in VARIANTS}
        if not np.all(np.isfinite(values["with"] + values["without"])):
            continue
        mean, half_width = paired_difference(values["with"], values["without"])
        comparison[figure] = {
            **{variant: float(np.mean(values[variant])) for variant in VARIANTS},
            "difference": mean,
            "half_width": half_width,
        }
    return comparison


def _verdict(entry: dict) -> str:
    if abs(entry["difference"]) <= entry["half_width"]:
        return "same"
    return "higher" if entry["difference"] > 0 else "lower"


def print_tables(comparisons: dict[str, dict[str, dict]]) -> None:
    figures = list(dict.fromkeys(figure for comparison in comparisons.values() for figure in comparison))
    for figure in figures:
        print(f"\n### {figure}\n")
        print("| scene | with | without | with - without [95 %] | | covariance only |\n|---|---|---|---|---|---|")
        for scene, comparison in comparisons.items():
            if figure not in comparison:
                continue
            entry = comparison[figure]
            low, high = entry["difference"] - entry["half_width"], entry["difference"] + entry["half_width"]
            print(
                f"| {scene} | {entry['with']:.2f} | {entry['without']:.2f} "
                f"| {entry['difference']:+.3f} [{low:+.3f}, {high:+.3f}] | {_verdict(entry)} "
                f"| {entry['covariance_only']:.2f} |"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    conditions = [Condition(*key) for key in product(NODE_COUNTS, CONE_STATEMENTS, BIRD_DISTANCE_BANDS_M)]
    jobs = [(condition, seed, args.trials) for condition in conditions for seed in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as executor:
        results = dict(zip(((c, s) for c, s, _ in jobs), executor.map(run_seed, *zip(*jobs), chunksize=4)))

    comparisons = {}
    for node_count in NODE_COUNTS:
        pooled_conditions = [c for c in conditions if c.node_count == node_count and c.band in POOLED_BANDS]
        comparisons[f"{node_count} nodes, **pooled**"] = compare(
            [
                {v: np.concatenate([results[c, seed][v] for c in pooled_conditions]) for v in VARIANTS}
                for seed in range(args.seeds)
            ]
        )
        for c in conditions:
            if c.node_count == node_count:
                comparisons[f"{node_count} nodes, {c.cones}, {c.band} m"] = compare(
                    [results[c, seed] for seed in range(args.seeds)]
                )
    print(f"{args.seeds} seeds x {args.trials} trials per scene")
    print_tables(comparisons)
    if args.json:
        args.json.write_text(json.dumps(comparisons, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
