"""Propagation-aware timing for multi-node bearing corroboration.

Two nodes hearing one emission receive it up to ``baseline / c`` apart (sound
travels along the baseline when the source is end-fire). A fixed corroboration
window therefore silently stops km-spaced nodes from ever corroborating (1 km
of baseline is 2.9 s of delay). Every window here is the solve window plus that
pairwise propagation bound plus a configurable margin (packet timestamp jitter,
onset-pick scatter), so it widens exactly as far as the geometry needs and no
further.

Retention follows the same rule: a cone must outlive the slowest corroborator
it could still receive, so the store adds the site's largest inter-node
propagation delay on top of the caller's TTL.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from minimappr.core.sound_speed import LEGACY_ROUND_SOUND_SPEED_MPS

NANOSECONDS_PER_SECOND = 1_000_000_000
DEFAULT_SOUND_SPEED_MPS = LEGACY_ROUND_SOUND_SPEED_MPS


@dataclass(frozen=True, slots=True)
class BearingFusionTimingConfig:
    """Tuning for the propagation-scaled corroboration window and emission alignment.

    ``propagation_margin_seconds`` absorbs timestamp jitter and onset-pick scatter
    on top of the physical ``baseline / c`` bound. ``maximum_propagation_window_seconds``
    caps the propagation term so a mis-surveyed node (wrong datum, km off) cannot open
    an unbounded window. ``assumed_source_speed_std_mps`` is the 1-sigma speed of an
    untracked source used to widen each ray by the motion between the emission times
    the different nodes heard (0 disables the widening). ``maximum_emission_spread_seconds``
    is the largest difference between back-propagated emission times of corroborating
    cones that the constant-velocity motion model is trusted to bridge; beyond it the
    cones are treated as unrelated (``stale``).
    """

    propagation_margin_seconds: float = 0.25
    maximum_propagation_window_seconds: float = 30.0
    sound_speed_mps: float = DEFAULT_SOUND_SPEED_MPS
    assumed_source_speed_std_mps: float = 5.0
    maximum_emission_spread_seconds: float = 10.0
    maximum_velocity_extrapolation_seconds: float = 10.0
    # Fixed-point passes of the emission-time / position alignment (contracts at ~|v|/c).
    emission_alignment_iterations: int = 3


def effective_sound_speed_mps(sound_speed_mps: float | None, config: BearingFusionTimingConfig) -> float:
    if sound_speed_mps is not None and math.isfinite(sound_speed_mps) and sound_speed_mps > 0.0:
        return float(sound_speed_mps)
    return float(config.sound_speed_mps)


def propagation_delay_bound_seconds(
    origin_a_m: np.ndarray,
    origin_b_m: np.ndarray,
    *,
    sound_speed_mps: float,
    config: BearingFusionTimingConfig,
) -> float:
    """Largest arrival-time difference of one emission at two nodes (capped)."""

    baseline_m = float(np.linalg.norm(np.asarray(origin_a_m, dtype=np.float64) - np.asarray(origin_b_m, dtype=np.float64)))
    if not math.isfinite(baseline_m):
        return config.maximum_propagation_window_seconds
    return min(baseline_m / sound_speed_mps, config.maximum_propagation_window_seconds)


def pairwise_corroboration_window_seconds(
    origin_a_m: np.ndarray,
    origin_b_m: np.ndarray,
    *,
    base_window_seconds: float,
    sound_speed_mps: float,
    config: BearingFusionTimingConfig,
) -> float:
    """Event-time window within which two nodes' cones may describe one emission."""

    propagation_s = propagation_delay_bound_seconds(
        origin_a_m, origin_b_m, sound_speed_mps=sound_speed_mps, config=config
    )
    return max(base_window_seconds, 0.0) + propagation_s + max(config.propagation_margin_seconds, 0.0)


def site_maximum_propagation_delay_seconds(
    node_origins_m: Iterable[np.ndarray],
    *,
    sound_speed_mps: float,
    config: BearingFusionTimingConfig,
) -> float:
    """Largest pairwise propagation bound across the site (0 with fewer than two nodes)."""

    origins = [np.asarray(origin, dtype=np.float64) for origin in node_origins_m]
    largest_s = 0.0
    for index_a in range(len(origins)):
        for index_b in range(index_a + 1, len(origins)):
            largest_s = max(
                largest_s,
                propagation_delay_bound_seconds(
                    origins[index_a], origins[index_b], sound_speed_mps=sound_speed_mps, config=config
                ),
            )
    return largest_s


def site_corroboration_window_seconds(
    node_origins_m: Iterable[np.ndarray],
    *,
    base_window_seconds: float,
    sound_speed_mps: float,
    config: BearingFusionTimingConfig,
) -> float:
    """Window that admits every node pair of the site (for TTL sizing and reporting)."""

    return (
        max(base_window_seconds, 0.0)
        + site_maximum_propagation_delay_seconds(node_origins_m, sound_speed_mps=sound_speed_mps, config=config)
        + max(config.propagation_margin_seconds, 0.0)
    )
