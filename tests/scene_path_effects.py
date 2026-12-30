"""Errors between source and microphone that ``tests/pair_weight_scenes.py`` adds on request.

Each effect draws from its own random stream (``effect_rng``), so a scene is otherwise the
same with and without it.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import Delaunay

# Arrival-time difference (standard deviation) between two nodes about 10 m apart by day, against
# the distance to the source: docs/localization_research_review.md, test T5. Calculated values,
# good to about a factor of two.
AIR_PAIR_DELAY_STD_S_BY_PATH_M = ((30.0, 0.11e-3), (300.0, 0.32e-3), (1000.0, 0.59e-3))

# Test T4: at one or two nodes a weak or blocked direct sound and a strong late echo.
PARTIAL_ECHO_MOST_NODES = 2
# 6 dB or 12 dB down, or blocked.
PARTIAL_ECHO_DIRECT_GAINS = (10.0 ** (-6.0 / 20.0), 10.0 ** (-12.0 / 20.0), 0.0)
PARTIAL_ECHO_DELAY_S = (0.005, 0.060)
# Echo amplitude against what the node's direct sound would be with nothing in the way.
PARTIAL_ECHO_AMPLITUDE = 0.7


def effect_rng(seed: int, scene_name: str, effect: str) -> np.random.Generator:
    return np.random.default_rng([seed, *map(ord, scene_name + effect)])


def air_delay_std_per_node_s(path_m: float) -> float:
    """One node's share: two independent nodes' delays differ by sqrt(2) times this.

    Log-log interpolation between the table's distances (the spread grows about as the square
    root of the path), continued with the end segments' slopes outside them.
    """
    distances, stds = (np.log(column) for column in zip(*AIR_PAIR_DELAY_STD_S_BY_PATH_M))
    path = math.log(max(path_m, 1.0))
    segment = int(np.clip(np.searchsorted(distances, path) - 1, 0, len(distances) - 2))
    slope = (stds[segment + 1] - stds[segment]) / (distances[segment + 1] - distances[segment])
    return math.exp(stds[segment] + slope * (path - distances[segment])) / math.sqrt(2.0)


def air_movement_delays_s(path_lengths_m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One delay per node (and call), from the source-to-node distance."""
    return np.array([air_delay_std_per_node_s(float(path)) for path in path_lengths_m]) * rng.standard_normal(len(path_lengths_m))


def partial_echoes(
    source_m: np.ndarray, nodes_m: np.ndarray, sound_speed_mps: float, rng: np.random.Generator
) -> dict[int, tuple[float, np.ndarray, float]]:
    """Per affected node: (gain of its direct sound, echo's image position, image amplitude at 1 m).

    The image is a point, so each microphone of the node hears the echo from its true direction.
    At least one node stays clean; a one-node layout has no such echo.
    """
    most = min(PARTIAL_ECHO_MOST_NODES, len(nodes_m) - 1)
    if most < 1:
        return {}
    chosen = rng.choice(len(nodes_m), size=int(rng.integers(1, most + 1)), replace=False)
    echoes = {}
    for node in chosen:
        direct_m = float(np.linalg.norm(source_m - nodes_m[node]))
        image_m = direct_m + float(rng.uniform(*PARTIAL_ECHO_DELAY_S)) * sound_speed_mps
        direction = rng.standard_normal(3)
        amplitude = PARTIAL_ECHO_AMPLITUDE * image_m / max(direct_m, 0.1) * float(rng.choice([-1.0, 1.0]))
        echoes[int(node)] = (
            float(rng.choice(PARTIAL_ECHO_DIRECT_GAINS)),
            nodes_m[node] + image_m * direction / np.linalg.norm(direction),
            amplitude,
        )
    return echoes


def source_inside_network(sensor_positions: dict[str, np.ndarray], sensor_node_ids: dict[str, str], source_m: np.ndarray) -> bool:
    """Is the source horizontally within the convex hull of the nodes? Never for one node (test T8)."""
    by_node: dict[str, list[np.ndarray]] = {}
    for sensor_id, position in sensor_positions.items():
        by_node.setdefault(sensor_node_ids[sensor_id], []).append(position)
    if len(by_node) < 3:
        return False
    nodes_xy = np.array([np.mean(positions, axis=0)[:2] for positions in by_node.values()])
    return bool(Delaunay(nodes_xy).find_simplex(np.asarray(source_m)[:2]) >= 0)
