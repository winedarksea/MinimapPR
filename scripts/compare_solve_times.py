#!/usr/bin/env python3
"""Time per solve of two builds, in alternating runs on one idle machine.

A committed baseline from another computer says nothing about this one, so old and new run in turns.
Old against old runs first: if that alone breaks the limits, the machine is too noisy for a verdict.
Give the same command for both builds; ``{tree}`` becomes the build's folder. The command prints one
time per line, in any unit. It runs in the build's folder, so give scripts by their full path.

    python scripts/compare_solve_times.py OLD_TREE NEW_TREE -- python $PWD/scripts/time_scene_solves.py rust
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable, Sequence

import numpy as np

P50_RATIO_LIMIT, P95_RATIO_LIMIT = 1.10, 1.20
RUNS_PER_BUILD = 5
# Load of other programs, as a share of the cores, above which times mean nothing.
IDLE_LOAD_SHARE = 0.10


def solve_times(command: Sequence[str], tree: str) -> list[float]:
    filled = [part.replace("{tree}", tree) for part in command]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((tree, os.path.join(tree, "target", "ext")))}
    output = subprocess.run(filled, cwd=tree, env=environment, capture_output=True, text=True, check=True).stdout
    times = [float(line) for line in output.splitlines() if line.strip()]
    if not times:
        raise RuntimeError(f"no times from {filled}")
    return times


def alternating_ratios(first: Callable[[], list[float]], second: Callable[[], list[float]], runs: int) -> tuple[float, float]:
    """second / first at p50 and p95. The median over runs ignores one disturbed run; the order
    flips every round, so that a machine warming up favours neither."""
    percentiles: tuple[list, list] = ([], [])
    for run in range(runs):
        order = (0, 1) if run % 2 == 0 else (1, 0)
        for index in order:
            percentiles[index].append(np.percentile((first, second)[index](), (50, 95)))
    before, after = (np.median(values, axis=0) for values in percentiles)
    return tuple(float(ratio) for ratio in after / before)


def within_limits(ratios: tuple[float, float]) -> bool:
    return ratios[0] <= P50_RATIO_LIMIT and ratios[1] <= P95_RATIO_LIMIT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old_tree")
    parser.add_argument("new_tree")
    parser.add_argument("command", nargs="+")
    parser.add_argument("--runs", type=int, default=RUNS_PER_BUILD)
    arguments = parser.parse_args()
    load_share = os.getloadavg()[0] / os.cpu_count()
    if load_share > IDLE_LOAD_SHARE:
        print(f"NO VERDICT: the machine is busy ({load_share:.0%} of its cores)")
        return 2
    old, new = (lambda tree=os.path.abspath(tree): solve_times(arguments.command, tree) for tree in (arguments.old_tree, arguments.new_tree))
    for label, second in (("old against old", old), ("new against old", new)):
        ratios = alternating_ratios(old, second, arguments.runs)
        print(f"{label}: p50 x{ratios[0]:.3f} (limit {P50_RATIO_LIMIT}), p95 x{ratios[1]:.3f} (limit {P95_RATIO_LIMIT})")
        if not within_limits(ratios):
            print("NO VERDICT: too noisy, add --runs" if second is old else "FAIL")
            return 2 if second is old else 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
