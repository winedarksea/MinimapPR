"""Paired comparisons of TDOA pair-weight curves, for ``scripts/measure_pair_timing_weights.py``."""

from __future__ import annotations

import csv
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from minimappr.config import Settings
from minimappr.core.range_projection import RANGE_REFINED, normalize_range_mode

TODAY = "today"
HORIZONTAL_CHI2_95 = 5.991
BOOTSTRAP_DRAWS = 1000
MINIMUM_COMPARED_FIXES = 20
# E8 scene properties to split by.
E8_SLICES = ("clocks", "nodes", "hand_measured", "event")


def call_outcome(mode: str | None, range_m: float, settings: Settings) -> str:
    """What fusion makes of a solve: it drops a position past the limit and its bearing with it."""
    if not range_m <= settings.localization_max_range_m:
        return "nothing"
    return "position" if normalize_range_mode(mode) == RANGE_REFINED else "bearing"


def within_gate(row: dict) -> bool:
    """E8's localized gate: a fix within 5 m or 10 % of the aperture."""
    return bool(row.get("fix")) and row["horizontal_m"] <= max(5.0, 0.1 * row["aperture_m"])


def _paired_interval(today: np.ndarray, other: np.ndarray, statistic: Callable[..., np.ndarray]) -> tuple[float, float, float]:
    """``statistic(other) - statistic(today)`` with a paired 95 % bootstrap interval over scenes."""
    picks = np.random.default_rng(0).integers(0, today.size, (BOOTSTRAP_DRAWS, today.size))
    differences = statistic(other[picks], axis=1) - statistic(today[picks], axis=1)
    low, high = np.percentile(differences, (2.5, 97.5))
    return float(statistic(other) - statistic(today)), float(low), float(high)


def _difference_text(today: np.ndarray, other: np.ndarray, statistic: Callable[..., np.ndarray]) -> str:
    difference, low, high = _paired_interval(today, other, statistic)
    flag = "" if low <= 0.0 <= high else (" +" if difference > 0 else " -")
    return f"{statistic(today):.3g} -> {statistic(other):.3g} [{low:+.2g}, {high:+.2g}]{flag}"


def _ratio_text(today: np.ndarray, other: np.ndarray) -> str:
    """Geometric mean of the per-scene error ratio (errors floored at 1 cm)."""
    logs = np.log(np.maximum(other, 0.01) / np.maximum(today, 0.01))
    _, low, high = _paired_interval(np.zeros_like(logs), logs, np.mean)
    return f"{math.exp(logs.mean()):.3f} [{math.exp(low):.3f}, {math.exp(high):.3f}]"


def _p90(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    return np.percentile(values, 90, axis=axis)


def report(rows: list[dict], slices: tuple[str, ...]) -> None:
    """One table per path and curve; a slice is a row key, or several joined by ``+``.
    Position errors are over the scenes both curves gave a position, bearing errors over
    those both reported at all, so read them beside the outcome counts."""
    by_solve: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        by_solve.setdefault((row["path"], row["layout"], row["range_band"], row["snr_band"], row["seed"]), {})[row["curve"]] = row
    curves = [name for name in dict.fromkeys(row["curve"] for row in rows) if name != TODAY]
    for path in dict.fromkeys(row["path"] for row in rows):
        solves = [solve for key, solve in by_solve.items() if key[0] == path]
        for curve in curves:
            print(f"\n### {path}: {curve} against today\n")
            print("| slice | scenes | position / bearing / nothing | in-gate rate | median error m | p90 error m | error ratio | bearing median deg | bearing p90 deg | 95 % coverage |")
            print("|---|---|---|---|---|---|---|---|---|---|")
            for name in ("all", *slices):
                groups = {"": solves} if name == "all" else {}
                if name != "all":
                    for solve in solves:
                        value = ", ".join(str(solve[TODAY][key]) for key in name.split("+"))
                        groups.setdefault(value, []).append(solve)
                for value, group in sorted(groups.items()):
                    pairs = [(solve[TODAY], solve[curve]) for solve in group]
                    print(f"| {name} {value} " + _slice_cells(pairs))


def _slice_cells(pairs: list[tuple[dict, dict]]) -> str:
    fixed = [(a, b) for a, b in pairs if a.get("fix") and b.get("fix")]
    solved = [(a, b) for a, b in pairs if "nothing" not in (a.get("outcome", "nothing"), b.get("outcome", "nothing"))]
    outcomes = [
        " / ".join(str(sum(row.get("outcome", "nothing") == name for row in side)) for name in ("position", "bearing", "nothing"))
        for side in zip(*pairs)
    ]
    in_gate = [np.array([float(within_gate(row)) for row in side]) for side in zip(*pairs)]
    cells = [f"{len(pairs)}", f"{outcomes[0]} -> {outcomes[1]}", _difference_text(*in_gate, np.mean)]
    for chosen, key in ((fixed, "horizontal_m"), (solved, "azimuth_deg")):
        if len(chosen) < MINIMUM_COMPARED_FIXES:
            cells += ["-"] * (3 if key == "horizontal_m" else 2)
            continue
        today, other = (np.array([row[key] for row in side]) for side in zip(*chosen))
        cells += [_difference_text(today, other, np.median), _difference_text(today, other, _p90)]
        if key == "horizontal_m":
            cells.append(_ratio_text(today, other))
    regions = [(a["chi2"], b["chi2"]) for a, b in fixed if a.get("chi2") is not None and b.get("chi2") is not None]
    covered = [np.array([float(chi2 <= HORIZONTAL_CHI2_95) for chi2 in side]) for side in zip(*regions)]
    cells.append(_difference_text(*covered, np.mean) if len(regions) >= MINIMUM_COMPARED_FIXES else "-")
    return "| " + " | ".join(cells) + " |"


def _e8_rows(path: Path) -> dict[tuple[str, str], dict]:
    with path.open(newline="") as handle:
        return {(row["seed"], row["call"]): row for row in csv.DictReader(handle, delimiter="\t")}


def compare_e8_calls(paths: list[Path]) -> None:
    """Today's calls file first: recall over all calls; error and coverage over calls both runs fixed."""
    today_calls = _e8_rows(paths[0])
    for path in paths[1:]:
        other_calls = _e8_rows(path)
        if other_calls.keys() != today_calls.keys():
            raise ValueError(f"{path} and {paths[0]} do not hold the same calls")
        pairs = [(today, other_calls[key]) for key, today in today_calls.items()]
        print(f"\n### {path.stem} against {paths[0].stem}\n")
        print("| slice | calls | fixes | recall | median error m | p90 error m | error ratio | 95 % coverage |")
        print("|---|---|---|---|---|---|---|---|")
        for name in ("all", *E8_SLICES):
            for value in sorted({pair[0].get(name, "") for pair in pairs}):
                print(f"| {name} {value} " + _e8_cells([pair for pair in pairs if pair[0].get(name, "") == value]))


def _e8_cells(pairs: list[tuple[dict, dict]]) -> str:
    fix_counts = [sum(bool(row["horizontal_error_m"]) for row in side) for side in zip(*pairs)]
    localized = [np.array([float(row["localized"] == "true") for row in side]) for side in zip(*pairs)]
    cells = [f"{len(pairs)}", f"{fix_counts[0]} -> {fix_counts[1]}", _difference_text(*localized, np.mean)]
    fixed = [(a, b) for a, b in pairs if a["horizontal_error_m"] and b["horizontal_error_m"]]
    if len(fixed) < MINIMUM_COMPARED_FIXES:
        return "| " + " | ".join([*cells, "-", "-", "-", "-"]) + " |"
    today, other = (np.array([float(row["horizontal_error_m"]) for row in side]) for side in zip(*fixed))
    covered = [np.array([float(row["covered"] == "true") for row in side]) for side in zip(*fixed)]
    cells += [_difference_text(today, other, np.median), _difference_text(today, other, _p90), _ratio_text(today, other)]
    return "| " + " | ".join([*cells, _difference_text(*covered, np.mean)]) + " |"
