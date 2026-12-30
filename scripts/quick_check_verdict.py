"""Better, worse or no proven change, from two builds' results on the same scenes.

Judged apart for scenes inside the network, outside it and of one node. Each measure in each
place is one test; with that many, one would look "proven" by chance every few runs, so the
intervals are widened for the number of tests (Bonferroni): the chance that any test of an
unchanged pair is called is about ``FAMILY_FALSE_ALARM_RATE``. A change must also be large
enough to matter. Layouts and percentiles are listed, not judged.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from scripts.localization_change_gate import PairedScenes
from scripts.measure_pair_timing_weights import score
from tests.paired_error_statistics import cluster_bootstrap_picks

# The nominal rate. Percentile intervals of errors this skewed call somewhat more often than
# nominal, so it is set below the few percent wanted; --self-test measures the real rate.
FAMILY_FALSE_ALARM_RATE = 0.02
BOOTSTRAP_DRAWS = 20_000
NOMINAL_COVERAGE = 0.95
CHI2_95_TWO_AXES = 5.991
MINIMUM_PAIRED_SCENES = 30
SMALLEST_BEARING_ERROR_DEG = 0.5
SMALLEST_POSITION_ERROR_M = 0.1
# Changes smaller than these are not worth a verdict, however certain.
SMALLEST_ERROR_RATIO = 1.03
SMALLEST_SHARE_CHANGE = 0.01
SMALLEST_COVERAGE_CHANGE = 0.02
PLACES = ("inside", "outside", "one node")
BETTER, WORSE, UNPROVEN = "better", "worse", "no proven change"


def scored_rows(scenes: list, results: dict) -> list[dict]:
    """One row per scene, in the scenes' order; a call without a solution is ``outcome: nothing``."""
    rows = []
    for index, scene in enumerate(scenes):
        result = results[f"{index:05d}.pkl"]
        row = {"layout": scene.layout, "condition": scene.condition, "place": scene.place, "cluster": scene.cluster,
               "solver": result.get("solver"), "outcome": "nothing"}
        if "error" not in result:
            row |= score(scene, result["position_m"], result["covariance_m2"], result["mode"])
            if result["covariance_m2"] is not None:
                determinant = float(np.linalg.det(np.asarray(result["covariance_m2"])[:2, :2]))
                row["area_m2"] = math.pi * CHI2_95_TWO_AXES * math.sqrt(max(determinant, 0.0))
        rows.append(row)
    return rows


def _reported(row: dict) -> bool:
    return row["outcome"] != "nothing"


def _position(row: dict) -> bool:
    return row["outcome"] == "position"


def _covered(row: dict) -> bool:
    return row["chi2"] is not None and row["chi2"] <= CHI2_95_TWO_AXES


@dataclass(frozen=True)
class Measure:
    name: str
    # "error" (a ratio, lower is better), "share" (higher is better) or "coverage" (nearer 95 %).
    kind: str
    value: Callable[[dict], float]
    # Both builds' rows must pass for a scene to count.
    counts: Callable[[dict], bool]
    networks_only: bool = False


# The scenes whose nodes are really off their stated positions (``quick_check_scenes``).
POSITION_ERROR_CONDITION = "position error"


MEASURES = (
    Measure("bearing error", "error", lambda row: max(row["azimuth_deg"], SMALLEST_BEARING_ERROR_DEG), _reported),
    Measure("position error", "error", lambda row: max(row["horizontal_m"], SMALLEST_POSITION_ERROR_M), _position, True),
    Measure("calls reported", "share", lambda row: float(_reported(row)), lambda row: True),
    Measure("positions given", "share", lambda row: float(_position(row)), lambda row: True, True),
    Measure("region coverage", "coverage", lambda row: float(_covered(row)), _position, True),
    # Judged on its own as well: among all scenes, a lost position term is mostly diluted away.
    Measure(
        "coverage, moved nodes", "coverage", lambda row: float(_covered(row)),
        lambda row: _position(row) and row["condition"] == POSITION_ERROR_CONDITION, True,
    ),
)


@dataclass(frozen=True)
class Test:
    measure: Measure
    place: str
    old: np.ndarray
    new: np.ndarray
    # Cluster number of each scene, from 0.
    clusters: np.ndarray


def paired_tests(old_rows: list[dict], new_rows: list[dict]) -> list[Test]:
    tests = []
    scenes = PairedScenes(old_rows, new_rows)
    for place in PLACES:
        in_place = scenes.subset(lambda row: row["place"] == place)  # noqa: B023
        for measure in MEASURES:
            if measure.networks_only and place == "one node":
                continue
            pairs = [(old, new) for old, new in zip(in_place.old, in_place.new) if measure.counts(old) and measure.counts(new)]
            if len(pairs) < MINIMUM_PAIRED_SCENES:
                continue
            numbers: dict[tuple, int] = {}
            clusters = np.array([numbers.setdefault(old["cluster"], len(numbers)) for old, _ in pairs])
            old, new = (np.array([measure.value(row) for row in side]) for side in zip(*pairs))
            tests.append(Test(measure, place, old, new, clusters))
    return tests


def _harm(test: Test, level: float) -> tuple[float, float, float]:
    """How much worse the new build is (positive = worse) and its cluster-bootstrap interval."""
    count = int(test.clusters.max()) + 1
    sizes = np.bincount(test.clusters, minlength=count).astype(float)
    # Whole clusters are drawn: each cluster's sum is one sample here.
    picks = np.asarray(cluster_bootstrap_picks(range(count), BOOTSTRAP_DRAWS))
    drawn_sizes = sizes[picks].sum(axis=1)

    def mean(values: np.ndarray) -> tuple[float, np.ndarray]:
        sums = np.bincount(test.clusters, weights=values, minlength=count)
        return float(values.mean()), sums[picks].sum(axis=1) / drawn_sizes

    if test.measure.kind == "coverage":
        (old, old_drawn), (new, new_drawn) = mean(test.old), mean(test.new)
        value = abs(new - NOMINAL_COVERAGE) - abs(old - NOMINAL_COVERAGE)
        drawn = np.abs(new_drawn - NOMINAL_COVERAGE) - np.abs(old_drawn - NOMINAL_COVERAGE)
    elif test.measure.kind == "share":
        value, drawn = mean(test.old - test.new)
    else:
        value, drawn = mean(np.log(test.new / test.old))
    low, high = np.quantile(drawn, (level / 2.0, 1.0 - level / 2.0))
    return value, float(low), float(high)


SMALLEST_HARM = {"error": math.log(SMALLEST_ERROR_RATIO), "share": SMALLEST_SHARE_CHANGE, "coverage": SMALLEST_COVERAGE_CHANGE}


@dataclass(frozen=True)
class Judged:
    test: Test
    value: float
    low: float
    high: float
    verdict: str


def judge(old_rows: list[dict], new_rows: list[dict]) -> tuple[str, list[Judged]]:
    tests = paired_tests(old_rows, new_rows)
    if not tests:
        raise ValueError(f"no measure has {MINIMUM_PAIRED_SCENES} scenes: nothing can be judged")
    level = FAMILY_FALSE_ALARM_RATE / len(tests)
    judged = []
    for test in tests:
        value, low, high = _harm(test, level)
        margin = SMALLEST_HARM[test.measure.kind]
        verdict = WORSE if low > 0.0 and value > margin else BETTER if high < 0.0 and value < -margin else UNPROVEN
        judged.append(Judged(test, value, low, high, verdict))
    verdicts = {item.verdict for item in judged}
    # One proven loss outweighs any gains; the table shows both.
    return (WORSE if WORSE in verdicts else BETTER if BETTER in verdicts else UNPROVEN), judged


def _text(item: Judged) -> str:
    test = item.test
    if test.measure.kind == "error":
        unit = "deg" if test.measure.name.startswith("bearing") else "m"
        before, after = np.median(test.old), np.median(test.new)
        change = f"ratio {math.exp(item.value):.3f} [{math.exp(item.low):.3f}, {math.exp(item.high):.3f}]"
        values = f"median {before:.3g} -> {after:.3g} {unit}, p90 {np.percentile(test.old, 90):.3g} -> {np.percentile(test.new, 90):.3g}"
    else:
        values = f"{test.old.mean():.3f} -> {test.new.mean():.3f}"
        if test.measure.kind == "share":
            change = f"change {-item.value:+.3f} [{-item.high:+.3f}, {-item.low:+.3f}]"
        else:
            change = f"further from {NOMINAL_COVERAGE:.0%} by {item.value:+.3f} [{item.low:+.3f}, {item.high:+.3f}]"
    mark = "" if item.verdict == UNPROVEN else f"  <-- {item.verdict.upper()}"
    return f"  {test.measure.name:21s} {len(test.old):4d}  {values}  {change}{mark}"


def print_report(old_rows: list[dict], new_rows: list[dict], verdict: str, judged: list[Judged]) -> None:
    for place in PLACES:
        lines = [_text(item) for item in judged if item.test.place == place]
        if lines:
            print(f"{place}{'' if place == 'one node' else ' the network'}:")
            print("\n".join(lines))
    print("by layout and place (not judged): calls, bearing median deg, position median m, coverage, median region m2")
    for layout, place in dict.fromkeys((row["layout"], row["place"]) for row in old_rows):
        cells = []
        for rows in (old_rows, new_rows):
            members = [row for row in rows if (row["layout"], row["place"]) == (layout, place)]
            cells.append(_layout_cells(members))
        print(f"  {layout}, {place} ({len(members)}): " + ", ".join(f"{old} -> {new}" for old, new in zip(*cells)))
    print(f"VERDICT: {verdict} ({len(judged)} tests, chance of any false call on an unchanged build about {FAMILY_FALSE_ALARM_RATE:.0%})")


def _layout_cells(rows: list[dict]) -> tuple[str, ...]:
    def median(key: str, chosen: Callable[[dict], bool]) -> str:
        values = [row[key] for row in rows if chosen(row) and key in row]
        return f"{np.median(values):.3g}" if values else "-"

    covered = [_covered(row) for row in rows if _position(row)]
    return (
        median("azimuth_deg", _reported),
        median("horizontal_m", _position),
        f"{np.mean(covered):.2f}" if covered else "-",
        median("area_m2", _position),
    )


def swapped_labels(old_rows: list[dict], new_rows: list[dict], rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    """The same results with old and new exchanged cluster by cluster: a pair with no true difference."""
    swap = {cluster: rng.random() < 0.5 for cluster in dict.fromkeys(row["cluster"] for row in old_rows)}
    first, second = zip(*((new, old) if swap[old["cluster"]] else (old, new) for old, new in zip(old_rows, new_rows, strict=True)))
    return list(first), list(second)


def headline_numbers(rows: list[dict]) -> dict[str, float | None]:
    """The few numbers ``--record`` keeps for one build."""

    def values(place: str, key: str, chosen: Callable[[dict], bool]) -> list[float]:
        return [row[key] for row in rows if row["place"] == place and chosen(row) and row.get(key) is not None]

    def rounded(number: float) -> float:
        return float(f"{number:.3g}")

    numbers: dict[str, float | None] = {"reported_share": rounded(np.mean([_reported(row) for row in rows]))}
    for place in PLACES:
        name = place.replace(" ", "_")
        bearing = values(place, "azimuth_deg", _reported)
        numbers[f"bearing_median_deg_{name}"] = rounded(np.median(bearing)) if bearing else None
    for place in ("inside", "outside"):
        errors = values(place, "horizontal_m", _position)
        chi2 = values(place, "chi2", _position)
        share = [_position(row) for row in rows if row["place"] == place]
        numbers[f"position_median_m_{place}"] = rounded(np.median(errors)) if errors else None
        numbers[f"position_share_{place}"] = rounded(np.mean(share)) if share else None
        numbers[f"coverage_{place}"] = rounded(np.mean([value <= CHI2_95_TWO_AXES for value in chi2])) if chi2 else None
    return numbers
