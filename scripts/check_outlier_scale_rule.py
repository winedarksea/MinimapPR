"""Apply the written acceptance rule of the outlier scale to scored audio scenes.

The rule (docs/point_network_bakeoff.md, "Outlier scale") was written before the scores:
median and p90 position error improve over all scenes, and no source type, layout or clock
class gets more than 10 % worse, counting the upper end of the 95 % interval. The delay
scenes are judged by ``measure_tdoa_outlier_scale.py`` itself, with the same functions.

Every scene counts. An error is capped at 2 km, and a scene without a solution, or one
that fusion drops, gets the cap. A bearing has no range, so its stated position is only a
placeholder; ``--bearings-at-cap`` scores every call that is not a position at the cap.

Usage: python scripts/check_outlier_scale_rule.py [--bearings-at-cap] SOLVE_JSON ...
with the files of ``measure_pair_timing_weights.py solve --json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.measure_tdoa_outlier_scale import (
    BOOTSTRAP_DRAWS,
    ERROR_CAP_M,
    ERROR_FLOOR_M,
    STATISTICS,
    WORSE_LIMIT,
    ratio_with_interval,
)
from tests.pair_weight_report import TODAY

RULE_SLICES = ("kind", "layout", "clock")


def position_error_m(row: dict, bearings_at_cap: bool) -> float:
    outcome = row.get("outcome", "nothing")
    if outcome == "nothing" or (bearings_at_cap and outcome == "bearing"):
        return ERROR_CAP_M + ERROR_FLOOR_M
    return min(row["horizontal_m"], ERROR_CAP_M) + ERROR_FLOOR_M


def report_rule(rows: list[dict], bearings_at_cap: bool) -> None:
    scenes: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        scenes.setdefault((row["path"], row["layout"], row["range_band"], row["snr_band"], row["seed"]), {})[row["curve"]] = row
    print("| path | slice | scenes | median | p90 | error ratio | verdict |")
    print("|---|---|---|---|---|---|---|")
    for path in dict.fromkeys(key[0] for key in scenes):
        solves = [solve for key, solve in scenes.items() if key[0] == path]
        chosen = {("all", ""): solves} | {
            (name, value): [solve for solve in solves if solve[TODAY][name] == value]
            for name in RULE_SLICES
            for value in sorted({solve[TODAY][name] for solve in solves})
        }
        for (name, value), members in chosen.items():
            off_m, on_m = (
                np.array([position_error_m(row, bearings_at_cap) for solve in members for curve, row in solve.items() if (curve == TODAY) == is_off])
                for is_off in (True, False)
            )
            picks = np.random.default_rng(0).integers(0, len(members), (BOOTSTRAP_DRAWS, len(members)))
            cells, failures = [], []
            for label in ("median", "p90", "mean"):
                statistic = STATISTICS[label]
                ratio, low, high = ratio_with_interval(statistic, on_m, off_m, picks)
                cells.append(f"{statistic(off_m):.3g} -> {statistic(on_m):.3g} m, {ratio:.3f} [{low:.3f}, {high:.3f}]")
                # The mean ratio was chosen after seeing results: it is shown, never judged.
                if label != "mean" and (high > WORSE_LIMIT or (name == "all" and ratio >= 1.0)):
                    failures.append(label)
            verdict = f"FAILS {' '.join(failures)}" if failures else "holds"
            print(f"| {path} | {name} {value} | {len(members)} | " + " | ".join(cells) + f" | {verdict} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--bearings-at-cap", action="store_true")
    arguments = parser.parse_args()
    report_rule([row for path in arguments.inputs for row in json.loads(path.read_text())], arguments.bearings_at_cap)


if __name__ == "__main__":
    main()
