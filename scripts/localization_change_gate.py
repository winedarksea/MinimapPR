#!/usr/bin/env python3
"""Does a localization change pass? Old and new build, scored on the same scenes, against fixed limits.

The rows come from ``scripts/measure_bearing_band.py solve --today-only``, run once per build. Rows
are paired by scene, and a scene whose audio or geometry differs between the two files stops the run.

    python scripts/localization_change_gate.py old.json new.json --target median:0.9 --target-error azimuth_deg
    python scripts/localization_change_gate.py old.json new.json --no-target     # only "nothing got worse"

``--target`` is the item's own clear value: ``median:R`` or ``p90:R`` (the whole interval of new/old
below R) or ``localized:D`` (the whole interval of the change in localized calls above D). It must
hold for every path and with any one recording left out. Write it down before scoring held-out scenes.

Only one of the two channel readings of recorded noise is the true one, so each is judged alone, and so
is each kind of noise. With recorded noise in the files, the target must hold there; simulated noise
then only has to show no harm. One node alone measures no range to speak of, so only its bearing counts.

Not covered here: packet loss (``scripts/hot_path_release_gate.py``), time per solve
(``scripts/compare_solve_times.py``) and the test suites.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.pair_weight_scenes import LAYOUTS  # noqa: E402
from tests.paired_error_statistics import cluster_bootstrap_picks, mean_difference, percentile_changes, percentile_ratio  # noqa: E402
from tests.recorded_outdoor_noise import CHANNEL_READINGS  # noqa: E402

# ---- limits: the plan's gate, the same for every item --------------------------------------
P90_RATIO_LIMIT = 1.05
# A slice fails if it is worse by this ratio and amount with an interval wholly on the worse side,
PROVEN_SLICE_RATIO = 1.10
# or by this ratio and the same amount whatever the interval.
ANY_SLICE_RATIO = 1.25
SLICE_AMOUNT = {"azimuth_deg": 2.0, "horizontal_m": 2.0}
NETWORK_ONLY_ERROR = "horizontal_m"
SLICE_PERCENTILES = (50, 90)
FAINT_LEVEL = "faint"

SLICE_KEYS = ("source_kind", "layout", "snr_band", "range_band")
SCENE_KEYS = ("layout", "range_band", "snr_band", "seed", "source_kind", "noise_kind", "channel_reading", "setting")
CLUSTER_KEYS = ("recording", "seed")
MINIMUM_PAIRED_SCENES = 10
# A slice that keeps fewer of its calls than this fails: the errors of the few left say nothing about it.
SMALLEST_KEPT_SHARE = 0.5
# Not a limit: worth a person's look, because the interval alone would not show it.
LOST_SHARE_TO_REPORT = 0.10


@dataclass(frozen=True)
class Target:
    kind: str
    limit: float

    @classmethod
    def parse(cls, text: str) -> "Target":
        kind, _, limit = text.partition(":")
        if kind not in ("median", "p90", "localized"):
            raise argparse.ArgumentTypeError(f"unknown target {kind!r}")
        return cls(kind, float(limit))


@dataclass(frozen=True)
class PairedScenes:
    """One path's rows of the two builds, scene by scene."""

    old: list[dict]
    new: list[dict]

    def subset(self, chosen: Callable[[dict], bool]) -> "PairedScenes":
        kept = [index for index, row in enumerate(self.old) if chosen(row)]
        return PairedScenes([self.old[index] for index in kept], [self.new[index] for index in kept])

    def localized(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        return tuple(np.array([key in row for row in rows], dtype=float) for rows in (self.old, self.new))

    def errors(self, key: str) -> tuple[np.ndarray, np.ndarray, list]:
        """Errors and clusters of the scenes both builds place."""
        both = [(old, new) for old, new in zip(self.old, self.new) if key in old and key in new]
        return np.array([old[key] for old, _ in both]), np.array([new[key] for _, new in both]), [cluster(old) for old, _ in both]


def cluster(row: dict) -> tuple:
    """Scenes on one recording are close to one sample."""
    name = next(name for name in CLUSTER_KEYS if row.get(name) is not None)
    return name, row[name]


def paired_scenes(old_rows: list[dict], new_rows: list[dict]) -> dict[str, PairedScenes]:
    """Per path, noise and channel reading. Raises unless both files hold the same scenes with the same audio."""

    def by_scene(rows: list[dict]) -> dict[tuple, dict]:
        scenes = {(row["path"], *(str(row.get(key)) for key in SCENE_KEYS)): row for row in rows}
        if len(scenes) != len(rows):
            raise ValueError("a file holds the same scene twice")
        return scenes

    old, new = by_scene(old_rows), by_scene(new_rows)
    if old.keys() != new.keys():
        raise ValueError(f"the files share {len(old.keys() & new.keys())} of {len(old)} and {len(new)} scenes")
    for scene, row in old.items():
        if row.get("scene_digest") is None or row["scene_digest"] != new[scene].get("scene_digest"):
            raise ValueError(f"different or unnamed audio in {scene}")
    groups: dict[str, list[tuple]] = {}
    for scene, row in old.items():
        groups.setdefault(", ".join(filter(None, (row["path"], row.get("noise_kind"), row.get("channel_reading")))), []).append(scene)
    return {name: PairedScenes([old[scene] for scene in scenes], [new[scene] for scene in scenes]) for name, scenes in groups.items()}


def coverage_problems(rows: list[dict]) -> list[str]:
    """What a file lacks for a verdict; without this, a rule with nothing to judge would pass."""
    problems = [] if any(row.get("snr_band") == FAINT_LEVEL for row in rows) else ["no faint calls"]
    if len({str(row.get("setting")) for row in rows}) > 1:
        problems.append("several solver settings in one file: score with --today-only")
    for noise in dict.fromkeys(row.get("noise_kind") for row in rows if row.get("recording") is not None):
        readings = {row.get("channel_reading") for row in rows if row.get("noise_kind") == noise}
        if readings != set(CHANNEL_READINGS):
            problems.append(f"{noise} noise needs both channel readings, not {sorted(map(str, readings))}")
    return problems


class Verdicts:
    def __init__(self) -> None:
        self.all_pass = True

    def add(self, passes: bool, text: str) -> None:
        self.all_pass &= passes
        print(f"{'PASS' if passes else 'FAIL'}  {text}")


def meets_target(scenes: PairedScenes, key: str, target: Target) -> tuple[bool, str]:
    if target.kind == "localized":
        old, new = scenes.localized(key)
        change = mean_difference(old, new, cluster_bootstrap_picks([cluster(row) for row in scenes.old]))
        return change.low > target.limit, f"change in localized calls {change}, wanted above {target.limit}"
    old, new, clusters = scenes.errors(key)
    ratio = percentile_ratio(old, new, 50 if target.kind == "median" else 90, cluster_bootstrap_picks(clusters))
    return ratio.high < target.limit, f"{target.kind} ratio {ratio}, wanted below {target.limit}"


def judge_target(verdicts: Verdicts, label: str, scenes: PairedScenes, key: str, target: Target) -> None:
    passes, text = meets_target(scenes, key, target)
    verdicts.add(passes, f"{label}: {text}")
    recordings = dict.fromkeys(row["recording"] for row in scenes.old if row.get("recording") is not None)
    if not recordings:
        print(f"      {label}: simulated noise only, no recording to leave out")
        return
    if len(recordings) == 1:
        verdicts.add(False, f"{label}: one recording proves nothing about others")
        return
    failing = [name for name in recordings if not meets_target(scenes.subset(lambda row: row.get("recording") != name), key, target)[0]]  # noqa: B023
    verdicts.add(not failing, f"{label}: the same with any one of {len(recordings)} recordings left out" + (f"; fails without {failing}" if failing else ""))


def judge_slice(old: np.ndarray, new: np.ndarray, clusters: list, key: str) -> list[str]:
    """Reasons why this slice counts as made worse."""
    reasons = []
    changes = percentile_changes(old, new, SLICE_PERCENTILES, cluster_bootstrap_picks(clusters))
    for percentile, (ratio, amount) in zip(SLICE_PERCENTILES, changes):
        if amount.value <= SLICE_AMOUNT[key]:
            continue
        if ratio.value > ANY_SLICE_RATIO or (ratio.value > PROVEN_SLICE_RATIO and ratio.low > 1.0):
            reasons.append(f"p{percentile} {ratio}, {amount.value:+.1f}")
    return reasons


def lost_shares(scenes: PairedScenes, key: str) -> dict:
    """Per recording and source: calls that only the old build places. The interval cannot prove a loss in a few recordings."""
    shares: dict[str, list[bool]] = {}
    for old, new in zip(scenes.old, scenes.new):
        for name in ("recording", "source_kind"):
            if old.get(name) is not None:
                shares.setdefault(f"{name} {old[name]}", []).append(key in old and key not in new)
    return {name: float(np.mean(lost)) for name, lost in shares.items()}


def judge_harm(verdicts: Verdicts, label: str, scenes: PairedScenes, key: str) -> None:
    old, new, clusters = scenes.errors(key)
    if old.size < MINIMUM_PAIRED_SCENES:
        verdicts.add(False, f"{label}: only {old.size} scenes placed by both builds")
        return
    tail = percentile_ratio(old, new, 90, cluster_bootstrap_picks(clusters))
    verdicts.add(tail.value <= P90_RATIO_LIMIT, f"{label}: p90 ratio {tail}, at most {P90_RATIO_LIMIT}")
    worse, thin = [], []
    for name in SLICE_KEYS:
        for value in dict.fromkeys(row.get(name) for row in scenes.old):
            if value is None:
                continue
            members = scenes.subset(lambda row: row.get(name) == value)  # noqa: B023
            chosen, placed_before = members.errors(key), int(members.localized(key)[0].sum())
            if placed_before >= MINIMUM_PAIRED_SCENES and chosen[0].size < SMALLEST_KEPT_SHARE * placed_before:
                worse.append(f"{name} {value}: only {chosen[0].size} of {placed_before} calls are still placed")
            elif chosen[0].size < MINIMUM_PAIRED_SCENES:
                thin.append(f"{value} ({chosen[0].size})")
            else:
                worse += [f"{name} {value}: {reason}" for reason in judge_slice(*chosen, key)]
    verdicts.add(not worse, f"{label}: no source, layout, level or range made worse" + "".join(f"\n        {line}" for line in worse))
    if thin:
        print(f"      too few scenes to judge: {', '.join(thin)}")
    for name, chosen in (("all calls", scenes), ("faint calls", scenes.subset(lambda row: row.get("snr_band") == FAINT_LEVEL))):
        if not chosen.old:
            print(f"      {label}: no {name} in this set")
            continue
        before, after = chosen.localized(key)
        change = mean_difference(before, after, cluster_bootstrap_picks([cluster(row) for row in chosen.old]))
        lost = [name for name, share in lost_shares(chosen, key).items() if share > LOST_SHARE_TO_REPORT]
        if lost:
            print(f"      LOOK: {label}: over {LOST_SHARE_TO_REPORT:.0%} of {name} lost in {lost}")
        verdicts.add(change.high >= 0.0, f"{label}: {name} localized {before.mean():.3f} -> {after.mean():.3f}, change {change}")


def judge(old_rows: list[dict], new_rows: list[dict], target: Target | None, target_error: str = "azimuth_deg") -> bool:
    verdicts, target_judged = Verdicts(), False
    has_recordings = any(row.get("recording") is not None for row in old_rows)
    for name, scenes in paired_scenes(old_rows, new_rows).items():
        is_target_noise = not has_recordings or scenes.old[0].get("recording") is not None
        for key in SLICE_AMOUNT:
            judged = scenes if key != NETWORK_ONLY_ERROR else scenes.subset(lambda row: LAYOUTS[row["layout"]].spread_m > 0.0)
            if not judged.old:
                continue
            label = f"{name}, {key} ({len(judged.old)} scenes)"
            if target is not None and key == target_error and is_target_noise:
                target_judged = True
                judge_target(verdicts, label, judged, key, target)
            judge_harm(verdicts, label, judged, key)
    if target is not None and not target_judged:
        verdicts.add(False, f"no scene measures the target's {target_error}")
    return verdicts.all_pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    goal = parser.add_mutually_exclusive_group(required=True)
    goal.add_argument("--target", type=Target.parse)
    goal.add_argument("--no-target", action="store_true")
    parser.add_argument("--target-error", choices=SLICE_AMOUNT, default="azimuth_deg")
    arguments = parser.parse_args()
    old_rows, new_rows = (json.loads(path.read_text(encoding="utf-8")) for path in (arguments.old, arguments.new))
    problems = coverage_problems(old_rows)
    for problem in problems:
        print(f"FAIL  {problem}")
    passes = judge(old_rows, new_rows, arguments.target, arguments.target_error) and not problems
    print("GATE PASSED" if passes else "GATE FAILED")
    return 0 if passes else 1


if __name__ == "__main__":
    sys.exit(main())
