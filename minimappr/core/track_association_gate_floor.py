"""Per-category fix-pair gate: keeps neighbouring birds metres apart on separate tracks.

``NearestNeighborAssociator`` admits any fix within ``association_distance_m``
(default 8 m) of a track, and otherwise any fix passing the chi-squared gate
of the combined fix + track covariance. Two birds singing 4 m apart became one
track for two reasons:

1. the second bird's first fix sat inside the first bird's 8 m always-eligible
   radius, so no covariance test ran at all;
2. a one-fix track's filter covariance is the configured uninformed prior
   (``kalman_initial_position_variance``, 4 m^2 per axis), not its creating
   fix's covariance, so even the chi-squared gate admitted a 4 m residual
   (16 / (4 + 0.5) = 3.5 < 9).

For a listed category, against a track whose last fix is younger than
``concurrent_activity_window_seconds``, a fix must additionally be consistent
with being a second fix of the same stationary source: its residual must pass
the chi-squared gate of twice the fix's own covariance (two same-geometry
fixes of one perch differ by covariance 2R). The test is horizontal (2 DOF):
neighbouring perches separate horizontally, while the vertical axis of a fix
from a near-planar array is the noisiest and would only dilute the
discrimination. Inside ``consistency_exempt_radius_m`` (the gate floor) the
check is skipped, so an overconfident reported covariance cannot split a bird
from its own track.

This is an extra *rejection* on top of the legacy gate, never a widening, and
it is deliberately not a smaller always-eligible radius: the legacy 8 m
shortcut also hides the chi-squared gate's ~3 % per-fix miss rate, and
replacing it fragmented a lone bird into 1.2-1.5 tracks per 30 fixes at
0.7-1 m fix noise (the M9 sweep). A converged track's residual covariance (R + P, P < R)
sits well inside 2R, so the extra check rarely costs a same-bird fix.

Why only inside the window: a perched bird that sang moments ago cannot have
hopped yet (the premise of the perched relocation gate's minimum silence), so
an inconsistent fix must be another bird. After a silence the fix may be the
bird having hopped, and the legacy hop-tolerant gate keeps its identity (the
wildlife parity scene ``random_mix/1`` holds a 5.1 m robin hop after 3.75 s on
its track, mirrored by the Rust tracker). Unlisted categories (vehicles,
drones, people, BLE, unlabelled) are untouched.

Settings exposure is pending (hot-file request in the M9 report); until then
these frozen defaults are the configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np

_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class CategoryFixPairGate:
    """One category's fix-pair consistency gate."""

    # Applies only to tracks whose last fix is younger than this (s).
    concurrent_activity_window_seconds: float
    # Fixes this close (m, horizontal) to the track skip the check (the gate floor).
    consistency_exempt_radius_m: float
    # Chi-squared threshold (2 DOF) on the horizontal residual against 2R.
    horizontal_chi2_gate: float

    def __post_init__(self) -> None:
        for name in ("concurrent_activity_window_seconds", "consistency_exempt_radius_m", "horizontal_chi2_gate"):
            value = getattr(self, name)
            if not value > 0.0:
                raise ValueError(f"{name} must be > 0, got {value!r}")


# Mirrors ``tracking_perched_relocation_min_silence_seconds`` (2 s): a hop needs
# at least that much silence, so a fix sooner than this is not the bird moving.
WILDLIFE_CONCURRENT_ACTIVITY_WINDOW_SECONDS = 2.0
# Birds perch metres apart; multi-node fixes of them carry ~0.3-1 m noise.
# 1.5 m stays >= 2.5 m clear of a 4 m neighbour while absorbing a bird's own
# jitter when its reported covariance is overconfident.
WILDLIFE_CONSISTENCY_EXEMPT_RADIUS_M = 1.5
# 99 % of a 2-DOF chi-squared: ~1 % of a bird's second fix is split off its
# one-fix track; converged tracks (residual covariance R + P < 2R) far less.
# Still rejects a 4 m neighbour up to ~0.9 m horizontal fix noise
# (16 / (2 * 0.9^2) = 9.9).
WILDLIFE_HORIZONTAL_CHI2_GATE = 9.21


def _default_gates_by_category() -> Mapping[str, CategoryFixPairGate]:
    return MappingProxyType(
        {
            "wildlife": CategoryFixPairGate(
                concurrent_activity_window_seconds=WILDLIFE_CONCURRENT_ACTIVITY_WINDOW_SECONDS,
                consistency_exempt_radius_m=WILDLIFE_CONSISTENCY_EXEMPT_RADIUS_M,
                horizontal_chi2_gate=WILDLIFE_HORIZONTAL_CHI2_GATE,
            )
        }
    )


@dataclass(frozen=True, slots=True)
class CategoryAssociationGateFloorConfig:
    """Category -> fix-pair gate used by ``NearestNeighborAssociator``."""

    enabled: bool = True
    gates_by_category: Mapping[str, CategoryFixPairGate] = field(default_factory=_default_gates_by_category)

    def __post_init__(self) -> None:
        normalised = {_normalised_category(category): gate for category, gate in self.gates_by_category.items()}
        if "" in normalised or "unknown" in normalised:
            raise ValueError("unknown/empty category carries no information and may not be configured")
        object.__setattr__(self, "gates_by_category", MappingProxyType(normalised))


def fix_pair_gate_rejects(
    config: CategoryAssociationGateFloorConfig,
    *,
    detection_category: str | None,
    timestamp_ns: int,
    track_last_seen_ns: int,
    residual_m: np.ndarray,
    measurement_covariance_m2: np.ndarray | None,
) -> bool:
    """True when the fix may not join the track under its category's fix-pair gate.

    Only the detection's category decides: an ``unknown`` / empty category
    (BLE, category-less callers such as the Rust tracker's association parity
    cases) stays the wildcard it is in the category gate. Without a
    measurement covariance there is no 2R to test, so the legacy gate stands
    alone.
    """
    if not config.enabled or measurement_covariance_m2 is None:
        return False
    gate = config.gates_by_category.get(_normalised_category(detection_category))
    if gate is None:
        return False
    silence_ns = timestamp_ns - track_last_seen_ns
    if silence_ns >= gate.concurrent_activity_window_seconds * _NANOSECONDS_PER_SECOND:
        return False
    horizontal_residual_m = np.asarray(residual_m[:2], dtype=np.float64)
    if float(np.linalg.norm(horizontal_residual_m)) < gate.consistency_exempt_radius_m:
        return False
    # The associator hands over an eigen-clamped (positive-definite) covariance;
    # a direct caller's singular one gives no 2R to test, like a missing one.
    horizontal_pair_covariance_m2 = 2.0 * np.asarray(measurement_covariance_m2, dtype=np.float64)[:2, :2]
    try:
        solved = np.linalg.solve(horizontal_pair_covariance_m2, horizontal_residual_m)
    except np.linalg.LinAlgError:
        return False
    score = float(horizontal_residual_m @ solved)
    return not (np.isfinite(score) and score <= gate.horizontal_chi2_gate)


def _normalised_category(category: str | None) -> str:
    return (category or "").strip().lower()
