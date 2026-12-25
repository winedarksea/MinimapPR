"""Two birds calling at once, heard as bearing cones by nodes that cannot tell them apart.

Shared by ``test_multi_node_bearing_fusion.py`` and
``scripts/measure_bearing_fusion_reweighting.py``. Each trial has a *true set*
(every node hears bird one) and a *cross pair* (node a hears bird one, node b
hears bird two, so any fused result is a false range).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from minimappr.core.multi_node_bearing_fusion import BearingObservation

BEARING_NOISE_STD_RAD = float(np.radians(2.0))
# The solve reports an unobservable range at this projection distance.
PRODUCTION_PROJECTION_RANGE_M = 50.0
RECOVERED_RELATIVE_ERROR = 0.25


@dataclass(frozen=True, slots=True)
class ConeStatement:
    """What a node states about its cone. The angular width is always the true noise;
    ``stated_range_m`` only changes the range at which it is expressed."""

    stated_range_m: float = PRODUCTION_PROJECTION_RANGE_M
    confidence: float = 0.8


@dataclass(frozen=True, slots=True)
class TwoBirdTrial:
    center_m: np.ndarray
    bird_one_m: np.ndarray
    true_cones: list[BearingObservation]
    cross_pair: list[BearingObservation]

    def is_recovered(self, position_m: np.ndarray) -> bool:
        error_m = np.linalg.norm(position_m - self.bird_one_m)
        return bool(error_m / np.linalg.norm(self.bird_one_m - self.center_m) < RECOVERED_RELATIVE_ERROR)


def cone_along(node_id, origin, direction, *, lateral_std_m=1.0, range_prior_m=50.0, confidence=0.8) -> BearingObservation:
    """Cone given by an explicit bearing rather than a true source position."""
    unit_direction = np.asarray(direction, dtype=np.float64)
    return BearingObservation(
        node_id=node_id,
        origin_m=np.asarray(origin, dtype=np.float64),
        direction=unit_direction / np.linalg.norm(unit_direction),
        lateral_std_m=lateral_std_m,
        confidence=confidence,
        event_time_ns=0,
        range_prior_m=range_prior_m,
        expiry_ns=10**15,
    )


def two_bird_trials(
    trial_count: int,
    seed: int,
    *,
    bird_distance_range_m: tuple[float, float] = (20.0, 300.0),
    cone_statements: tuple[ConeStatement, ...] = (ConeStatement(), ConeStatement()),
) -> Iterator[TwoBirdTrial]:
    """Two nodes 30-100 m apart (a third completes the triangle when three cones are stated)."""

    rng = np.random.default_rng(seed)

    def noisy_cone(node_id, origin, source, statement):
        true_direction = (source - origin) / np.linalg.norm(source - origin)
        direction = true_direction + rng.normal(0.0, BEARING_NOISE_STD_RAD, 3)
        return cone_along(
            node_id,
            origin,
            direction,
            lateral_std_m=statement.stated_range_m * np.tan(BEARING_NOISE_STD_RAD),
            range_prior_m=statement.stated_range_m,
            confidence=statement.confidence,
        )

    def random_bird(center):
        distance_m, azimuth = rng.uniform(*bird_distance_range_m), rng.uniform(0.0, 2.0 * np.pi)
        return np.array([center[0] + distance_m * np.cos(azimuth), center[1] + distance_m * np.sin(azimuth),
                         rng.uniform(0.0, 25.0)])

    for _ in range(trial_count):
        baseline_m = rng.uniform(30.0, 100.0)
        nodes = [np.array([0.0, 0.0, 1.5]), np.array([baseline_m, 0.0, 1.5]),
                 np.array([baseline_m / 2.0, baseline_m * np.sqrt(3.0) / 2.0, 1.5])][: len(cone_statements)]
        center = np.mean(nodes, axis=0)
        bird_one, bird_two = random_bird(center), random_bird(center)
        true_cones = [
            noisy_cone(node_id, node, bird_one, statement)
            for node_id, node, statement in zip("abc", nodes, cone_statements)
        ]
        cross_pair = [
            noisy_cone("a", nodes[0], bird_one, cone_statements[0]),
            noisy_cone("b", nodes[1], bird_two, cone_statements[1]),
        ]
        yield TwoBirdTrial(center, bird_one, true_cones, cross_pair)
