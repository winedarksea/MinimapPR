"""Candidate TDOA pair-weight curves, applied by patching, for ``scripts/measure_pair_timing_weights.py``."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from unittest import mock

import numpy as np

from minimappr.config import Settings
from minimappr.core import height_constrained_localization, localization, rust_tdoa_solve, tdoa_measurements
from minimappr.core.pair_timing_uncertainty import inverse_variance_pair_weight, solver_reference_time_std_seconds
from minimappr.core.tdoa_measurements import normalized_pair_quality
from scripts.solver_route import patched_everywhere
from tests.pair_weight_scenes import SAMPLE_RATE_HZ, SOUND_SPEED_MPS

REFERENCE_STD_S = solver_reference_time_std_seconds(SAMPLE_RATE_HZ, Settings().gcc_phat_interp_factor)
# A delay this far off points at a different sound or cycle, not at timing noise.
GROSS_ERROR_S = 1.0e-3
MINIMUM_BIN_COUNT = 50
QUALITY_EDGES = (0.0, 0.52, 0.55, 0.58, 0.61, 0.64, 0.68, 0.72, 0.76, 0.80, 0.85, 0.90, 1.001)


def is_gross_error(row: dict) -> bool:
    return abs(row["error_s"]) > min(GROSS_ERROR_S, 0.5 * row["baseline_m"] / SOUND_SPEED_MPS)


def core_error_std_s(rows: list[dict]) -> float:
    """Robust spread of the errors that are timing noise."""
    return 1.4826 * float(np.median([abs(row["error_s"]) for row in rows if not is_gross_error(row)]))


def capped_rms_error_s(rows: list[dict]) -> float:
    """RMS error, gross errors included at ``GROSS_ERROR_S``."""
    return float(np.sqrt(np.mean([min(abs(row["error_s"]), GROSS_ERROR_S) ** 2 for row in rows])))


# ---- weight curves --------------------------------------------------------------------------

# A curve maps pair quality to the measurement quality handed to
# ``inverse_variance_pair_weight``: reference variance over timing variance. It is
# written as points, {"cross": [[Q, weight], ...], "same": [...]}; "same": null
# keeps today's weight for same-node pairs. Every curve but today's also feeds the
# planar solve, which ignores Q today.
QualityCurve = Callable[[float], float]
# Median quality of cross-node pairs with a clean delay; ``2Q - 1`` is scaled to
# leave their weight as it is.
CLEAN_PAIR_QUALITY = 0.8
MINIMUM_FITTED_WEIGHT = 1.0e-5


def scaled_twice_quality_minus_one() -> list[list[float]]:
    scale = CLEAN_PAIR_QUALITY / (2.0 * CLEAN_PAIR_QUALITY - 1.0)
    floor = tdoa_measurements.MINIMUM_NORMALIZED_PAIR_QUALITY
    return [[float(q), float(np.clip(scale * (2.0 * q - 1.0), floor, 1.0))] for q in np.arange(0.5, 1.001, 0.01)]


def fitted_points(rows: list[dict], error_std_s: Callable[[list[dict]], float]) -> list[list[float]]:
    """Reference variance over error variance per quality bin, never falling as Q rises, at most 1."""
    points = []
    for low, high in zip(QUALITY_EDGES, QUALITY_EDGES[1:]):
        binned = [row for row in rows if low <= row["q"] < high]
        if len(binned) >= MINIMUM_BIN_COUNT:
            weight = (REFERENCE_STD_S / max(error_std_s(binned), REFERENCE_STD_S)) ** 2
            points.append([float(np.median([row["q"] for row in binned])), max(weight, MINIMUM_FITTED_WEIGHT)])
    weights = np.maximum.accumulate([weight for _, weight in points])
    return [[quality, float(weight)] for (quality, _), weight in zip(points, weights)]


def candidate_curves(rows: list[dict]) -> dict[str, dict]:
    """The curves to compare, fitted to the ``pairs`` rows. Same-node errors do not
    depend on Q, so those pairs get one weight, or keep today's."""
    same_node = [row for row in rows if row["same_node"]]
    cross_node = [row for row in rows if not row["same_node"]]
    curves = {"2Q-1": {"cross": scaled_twice_quality_minus_one(), "same": scaled_twice_quality_minus_one()}}
    for label, error_std_s in (("core", core_error_std_s), ("total", capped_rms_error_s)):
        cross_points = fitted_points(cross_node, error_std_s)
        same_weight = (REFERENCE_STD_S / error_std_s(same_node)) ** 2
        curves[f"{label}, one curve"] = {"cross": cross_points, "same": cross_points}
        curves[f"{label}, by pair type"] = {"cross": cross_points, "same": [[0.5, same_weight], [1.0, same_weight]]}
        curves[f"{label}, cross-node only"] = {"cross": cross_points, "same": None}
    return curves


def interpolated(points: list[list[float]] | None) -> QualityCurve:
    """Log-linear between points, constant outside them."""
    if points is None:
        return lambda quality: quality
    qualities, weights = np.asarray(points, dtype=np.float64).T
    return lambda quality: float(np.exp(np.interp(quality, qualities, np.log(weights))))


class CorrelationReplay:
    """Correlates each solve's pairs once: later solves get the same delays back, in call order."""

    def __init__(self) -> None:
        self._correlate = localization.gcc_phat
        self._results: dict[str, list[tuple[float, float]]] = {}
        self.last_quality = 1.0

    @contextmanager
    def for_solve(self, key: str) -> Iterator[None]:
        recorded = self._results.get(key)
        played: list[tuple[float, float]] = []

        def replayed(**kwargs):
            played.append(self._correlate(**kwargs) if recorded is None else recorded[len(played)])
            self.last_quality = played[-1][1]
            return played[-1]

        # Every solver behind the dispatcher, wherever it imported the correlator from.
        with patched_everywhere("minimappr.core.localization", "gcc_phat", lambda _: replayed):
            yield
        self._results[key] = played


@contextmanager
def weight_curve(points: dict | None, replay: CorrelationReplay) -> Iterator[None]:
    """Every solver weights its pairs by the curve; ``None`` is today's weighting, untouched."""
    if points is None or "cross" not in points:
        yield
        return
    cross_node, same_node = interpolated(points["cross"]), interpolated(points["same"])

    def curved(pair_quality: float, timing_uncertainty_seconds: float) -> float:
        # Every scene clock states an uncertainty, so only a same-node pair has none.
        return (cross_node if timing_uncertainty_seconds > 0.0 else same_node)(pair_quality)

    def curved_weight(*, measurement_quality: float, timing_uncertainty_seconds: float, **kwargs) -> float:
        return inverse_variance_pair_weight(
            measurement_quality=curved(measurement_quality, timing_uncertainty_seconds),
            timing_uncertainty_seconds=timing_uncertainty_seconds, **kwargs,
        )

    def curved_planar_weight(*, measurement_quality: float, **kwargs) -> float:
        del measurement_quality  # always 1.0: the planar solve ignores Q today
        return curved_weight(measurement_quality=normalized_pair_quality(replay.last_quality), **kwargs)

    patches = [
        mock.patch.object(tdoa_measurements, "inverse_variance_pair_weight", curved_weight),
        mock.patch.object(rust_tdoa_solve, "inverse_variance_pair_weight", curved_weight),
        mock.patch.object(localization, "inverse_variance_pair_weight", curved_planar_weight),
        # Three point nodes: every pair is cross-node. Only its confidence changes besides the weight.
        mock.patch.object(
            height_constrained_localization, "normalized_pair_quality", lambda peak: cross_node(normalized_pair_quality(peak))
        ),
        mock.patch.object(height_constrained_localization, "MINIMUM_PAIR_MEASUREMENT_QUALITY", MINIMUM_FITTED_WEIGHT),
    ]
    for patch in patches:
        patch.start()
    try:
        yield
    finally:
        for patch in reversed(patches):
            patch.stop()
