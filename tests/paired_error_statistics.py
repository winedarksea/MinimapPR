"""Paired comparison of two methods' errors on the same scenes, with intervals that respect clusters.

Scenes made from one recording (or shots fired from one place) are close to one sample. The
bootstrap therefore draws whole clusters first and then scenes inside them; treating every
scene as independent would make the intervals far too narrow.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

BOOTSTRAP_DRAWS = 1000
INTERVAL_PERCENTILES = (2.5, 97.5)
# Errors below this are equal for any purpose; it also keeps ratios finite.
SMALLEST_ERROR = 0.01


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.2f} [{self.low:.2f}, {self.high:.2f}]"


def cluster_bootstrap_picks(clusters: Sequence[Hashable], draws: int = BOOTSTRAP_DRAWS) -> list[np.ndarray]:
    """Scene indices per draw. All scenes in one cluster, or each its own, gives the plain bootstrap."""
    names = list(dict.fromkeys(clusters))
    members = [np.flatnonzero([cluster == name for cluster in clusters]) for name in names]
    rng = np.random.default_rng(0)
    if len(members) == 1 or len(members) == len(clusters):
        return list(rng.integers(0, len(clusters), (draws, len(clusters))))
    return [
        np.concatenate([rng.choice(members[index], members[index].size) for index in rng.integers(0, len(members), len(members))])
        for _ in range(draws)
    ]


def _interval(value: float, drawn: Sequence[float]) -> Estimate:
    low, high = np.percentile(drawn, INTERVAL_PERCENTILES)
    return Estimate(float(value), float(low), float(high))


def percentile_changes(
    old: np.ndarray, new: np.ndarray, percentiles: Sequence[float], picks: Sequence[np.ndarray]
) -> list[tuple[Estimate, Estimate]]:
    """Per percentile: new / old and new - old."""
    old, new = np.maximum(old, SMALLEST_ERROR), np.maximum(new, SMALLEST_ERROR)
    before, after = np.percentile(old, percentiles), np.percentile(new, percentiles)
    drawn = np.array([(np.percentile(old[pick], percentiles), np.percentile(new[pick], percentiles)) for pick in picks])
    ratios, differences = drawn[:, 1] / drawn[:, 0], drawn[:, 1] - drawn[:, 0]
    return [
        (_interval(after[i] / before[i], ratios[:, i]), _interval(after[i] - before[i], differences[:, i]))
        for i in range(len(percentiles))
    ]


def percentile_ratio(old: np.ndarray, new: np.ndarray, percentile: float, picks: Sequence[np.ndarray]) -> Estimate:
    """percentile(new) / percentile(old)."""
    return percentile_changes(old, new, (percentile,), picks)[0][0]


def mean_difference(old: np.ndarray, new: np.ndarray, picks: Sequence[np.ndarray]) -> Estimate:
    """mean(new) - mean(old); for shares, pass zeros and ones."""
    change = np.asarray(new, dtype=float) - np.asarray(old, dtype=float)
    return _interval(change.mean(), [change[pick].mean() for pick in picks])
