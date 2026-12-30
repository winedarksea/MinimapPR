"""Network curvature guard gate, E8 part: the same seeds with the guard off and on.

    cargo build --release -p minimappr-mesh-sim --example point_network_bakeoff
    E8="target/release/examples/point_network_bakeoff --tuning-seeds 0 --held-out-seeds 400 --held-out-base 9000000"
    $E8 --calls off.tsv
    $E8 --calls on.tsv --network-curvature-guard
    python scripts/compare_e8_network_guard.py off.tsv on.tsv

Limits, fixed before the run: the paired 95 % interval excludes a recall loss of more than
2 points, and coverage is not lower on the calls both runs publish. Seeds are resampled whole,
because two calls of one scene share its layout, clocks and noise.

Exit code 0 only for PASS. A guard that never acted is NO EVIDENCE, fewer seeds than planned
are INCOMPLETE: neither passes. E8 drops a bearing, so a position the guard turns into a
bearing counts as lost, and "calls both publish" leaves exactly those calls out.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.pair_weight_report import compare_e8_calls  # noqa: E402

PLANNED_SEED_COUNT = 400
MAXIMUM_RECALL_LOSS = 0.02
INTERVAL_PERCENTILES = (2.5, 97.5)
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 0

PASS = "PASS"
FAIL = "FAIL"
NO_EVIDENCE = "NO EVIDENCE"
INCOMPLETE = "INCOMPLETE"

# What the guard may not touch, and what it decides.
SCENE_COLUMNS = ("event", "clocks", "nodes", "aperture_m", "hand_measured", "truth_x_m", "truth_y_m", "truth_z_m", "solves")
RESULT_COLUMNS = (
    "outcome", "range_mode", "position_x_m", "position_y_m", "position_z_m",
    "horizontal_error_m", "localized", "covered", "region_radius_m",
)

Call = dict[str, str]
CallPair = tuple[Call, Call]


@dataclass(frozen=True)
class GateResult:
    verdict: str
    reasons: list[str]
    seed_count: int
    recall_off: float
    recall_on: float
    recall_interval: tuple[float, float]
    both_published: int
    covered_off: int
    covered_on: int
    calls_guard_acted: int


def read_calls(path: Path) -> dict[tuple[str, str], Call]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    calls = {(row["seed"], row["call"]): row for row in rows}
    if not calls or len(calls) != len(rows):
        raise ValueError(f"{path} holds no calls, or one call twice")
    return calls


def guard_acted(call: Call) -> bool:
    return int(call["guard_changed_solves"]) > 0


def paired_calls(off_path: Path, on_path: Path) -> list[CallPair]:
    """The two runs call by call. Raises ``ValueError`` unless the guard is their only difference."""
    off_calls, on_calls = read_calls(off_path), read_calls(on_path)
    if off_calls.keys() != on_calls.keys():
        raise ValueError(f"{off_path} and {on_path} do not hold the same calls")
    pairs = [(off, on_calls[key]) for key, off in off_calls.items()]
    if any(off["guard_changed_solves"] for off, _ in pairs):
        raise ValueError(f"{off_path} was run with the guard on")
    if not all(on["guard_changed_solves"] for _, on in pairs):
        raise ValueError(f"{on_path} was run with the guard off")
    for off, on in pairs:
        name = f"seed {off['seed']} call {off['call']}"
        if any(off[column] != on[column] for column in SCENE_COLUMNS):
            raise ValueError(f"{name}: the two runs solved different scenes")
        if not guard_acted(on) and any(off[column] != on[column] for column in RESULT_COLUMNS):
            raise ValueError(f"{name}: the result differs, but not because of the guard")
    return pairs


def recall_difference_interval(pairs: list[CallPair]) -> tuple[float, float]:
    """95 % interval of recall on minus recall off, over resampled seeds."""
    by_seed: dict[str, list[int]] = {}
    for off, on in pairs:
        totals = by_seed.setdefault(off["seed"], [0, 0])
        totals[0] += 1
        totals[1] += (on["localized"] == "true") - (off["localized"] == "true")
    calls, gained = np.array(list(by_seed.values()), dtype=np.float64).T
    picks = np.random.default_rng(BOOTSTRAP_SEED).integers(0, calls.size, (BOOTSTRAP_DRAWS, calls.size))
    low, high = np.percentile(gained[picks].sum(axis=1) / calls[picks].sum(axis=1), INTERVAL_PERCENTILES)
    return float(low), float(high)


def judge(pairs: list[CallPair], planned_seed_count: int = PLANNED_SEED_COUNT) -> GateResult:
    both = [(off, on) for off, on in pairs if off["outcome"] == on["outcome"] == "position"]
    covered_off, covered_on = (sum(call["covered"] == "true" for call in side) for side in (zip(*both) if both else ((), ())))
    interval = recall_difference_interval(pairs)
    seed_count = len({off["seed"] for off, _ in pairs})
    calls_guard_acted = sum(guard_acted(on) for _, on in pairs)
    failures = []
    if interval[0] < -MAXIMUM_RECALL_LOSS:
        failures.append(f"a recall loss of more than {100 * MAXIMUM_RECALL_LOSS:.0f} points is not excluded")
    if covered_on < covered_off:
        failures.append("coverage is lower on the calls both runs publish")
    if calls_guard_acted == 0:
        verdict, reasons = NO_EVIDENCE, ["the guard never acted, so E8 proves nothing about it"]
    elif seed_count < planned_seed_count:
        verdict, reasons = INCOMPLETE, [f"{seed_count} of {planned_seed_count} planned seeds", *failures]
    else:
        verdict, reasons = (FAIL, failures) if failures else (PASS, ["both limits hold"])
    recall_off, recall_on = (sum(call["localized"] == "true" for call in side) / len(pairs) for side in zip(*pairs))
    return GateResult(verdict, reasons, seed_count, recall_off, recall_on, interval, len(both), covered_off, covered_on, calls_guard_acted)


def _share(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.3f})" if total else "0/0"


def _median(calls: list[Call], column: str) -> str:
    values = [float(call[column]) for call in calls if call[column]]
    return f"{statistics.median(values):.1f}" if values else "-"


def print_guarded_calls(pairs: list[CallPair]) -> None:
    """What became of the calls the guard acted on, right and wrong positions apart."""
    acted = [(off, on) for off, on in pairs if guard_acted(on)]
    print(f"\n### Calls the guard acted on: {len(acted)} of {len(pairs)}\n")
    if not acted:
        return
    print("| off -> on | off was right | calls | covered off | median error off m | median bearing error on deg |")
    print("|---|---|---|---|---|---|")
    groups = Counter((off["outcome"], on["outcome"], off["localized"] == "true") for off, on in acted)
    for (before, after, right), count in sorted(groups.items()):
        members = [pair for pair in acted if (pair[0]["outcome"], pair[1]["outcome"], pair[0]["localized"] == "true") == (before, after, right)]
        offs, ons = [off for off, _ in members], [on for _, on in members]
        covered = _share(sum(off["covered"] == "true" for off in offs), count) if before == "position" else "-"
        print(f"| {before} -> {after} | {'yes' if right else 'no'} | {count} | {covered} | {_median(offs, 'horizontal_error_m')} | {_median(ons, 'bearing_error_deg')} |")


def print_gate(pairs: list[CallPair], result: GateResult) -> None:
    low, high = result.recall_interval
    print("\n### Gate\n")
    print(f"- seeds: {result.seed_count}, calls: {len(pairs)}")
    print(
        f"- recall: {result.recall_off:.4f} -> {result.recall_on:.4f}, difference {result.recall_on - result.recall_off:+.4f} "
        f"[{low:+.4f}, {high:+.4f}]; the low end may not be under {-MAXIMUM_RECALL_LOSS}"
    )
    print(f"- coverage, both publish: {_share(result.covered_off, result.both_published)} -> {_share(result.covered_on, result.both_published)}")
    every_published = [[call for call in side if call["outcome"] == "position"] for side in zip(*pairs)]
    shares = [_share(sum(call["covered"] == "true" for call in calls), len(calls)) for calls in every_published]
    print(f"- coverage, all each run publishes (no limit): {shares[0]} -> {shares[1]}")
    print(f"\n**{result.verdict}**: {'; '.join(result.reasons)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("off", type=Path, help="--calls file of the run without the guard")
    parser.add_argument("on", type=Path, help="--calls file of the run with --network-curvature-guard")
    arguments = parser.parse_args()
    pairs = paired_calls(arguments.off, arguments.on)
    compare_e8_calls([arguments.off, arguments.on])
    print_guarded_calls(pairs)
    result = judge(pairs)
    print_gate(pairs, result)
    return 0 if result.verdict == PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
