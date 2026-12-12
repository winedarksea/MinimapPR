"""One consistent read of the registry state a Python-ingest solve needs.

A solve used to read sensor positions, per-sensor position 1-sigma and the
source node's position 1-sigma in separate lock holds. An override swap (or a
KDE spread update) landing between them paired one geometry with another
geometry's accuracy: e.g. a freshly pinned position solved with the stale GPS
spread, or the bearing path splitting off a std the solve never used. Built
under the registry lock, this snapshot is wholly before or wholly after any
swap.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from minimappr.core.reported_position_fix import solve_sensor_positions_excluding_unplaced


@dataclass(frozen=True, slots=True)
class SolveGeometrySnapshot:
    # Sensors usable by a solve from ``source_node_id`` (unplaced placeholders excluded).
    sensor_positions: dict[str, np.ndarray]
    # Every registered sensor's node (also those excluded above).
    sensor_node_ids: dict[str, str]
    # Per-sensor position 1-sigma (m); a node stating no accuracy is absent.
    sensor_position_std_m: dict[str, float]
    # Per-node position 1-sigma (m), same precedence as ``sensor_position_std_m``.
    node_position_std_m: dict[str, float]
    # Operator air temperature (deg C) per node (core/node_temperature_override.py).
    node_temperature_override_c: dict[str, float] = field(default_factory=dict)


def build_solve_geometry_snapshot(
    *,
    sensor_positions_m: Mapping[str, np.ndarray],
    sensor_node_ids: Mapping[str, str],
    unplaced_node_ids: frozenset[str],
    node_position_std_m: Mapping[str, float],
    node_temperature_override_c: Mapping[str, float],
    source_node_id: str,
) -> SolveGeometrySnapshot:
    """Copy the caller's locked registry state into an immutable snapshot."""
    positions = {sensor_id: np.array(position, dtype=np.float64, copy=True) for sensor_id, position in sensor_positions_m.items()}
    if unplaced_node_ids:
        positions = solve_sensor_positions_excluding_unplaced(
            positions, dict(sensor_node_ids), unplaced_node_ids, source_node_id
        )
    return SolveGeometrySnapshot(
        sensor_positions=positions,
        sensor_node_ids=dict(sensor_node_ids),
        sensor_position_std_m={
            sensor_id: node_position_std_m[node_id]
            for sensor_id, node_id in sensor_node_ids.items()
            if node_id in node_position_std_m
        },
        node_position_std_m=dict(node_position_std_m),
        node_temperature_override_c=dict(node_temperature_override_c),
    )


class ReadNodePositionStdFromRegistry:
    """Sentinel: the caller has no solve snapshot (a Rust render), so read the registry now."""


READ_NODE_POSITION_STD_FROM_REGISTRY = ReadNodePositionStdFromRegistry()
