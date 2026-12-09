"""Shared Sirith tetra geometry for node-override and heading-calibration tests."""

from __future__ import annotations

import numpy as np

from minimappr.models import NodeOrientation, NodeSpec, NodeType
from minimappr.core.sensor_world_position import sensor_world_position_m

# Body-frame mic offsets (m) in channel order as the live tetra reports them
# after the ee570036 channel-order fix (ch2 is the apex mic).
TETRA_SENSOR_OFFSETS_M: list[tuple[float, float, float]] = [
    (0.027063, 0.0, -0.010205),
    (-0.016238, 0.025, -0.010205),
    (0.005413, 0.0, 0.030615),
    (-0.016238, -0.025, -0.010205),
]

# The pre-fix order: what a stale reported geometry looks like.
TETRA_SENSOR_OFFSETS_PRE_FIX_M: list[tuple[float, float, float]] = [
    TETRA_SENSOR_OFFSETS_M[1],
    TETRA_SENSOR_OFFSETS_M[0],
    TETRA_SENSOR_OFFSETS_M[3],
    TETRA_SENSOR_OFFSETS_M[2],
]


def tetra_node_spec(
    node_id: str = "tetra-under-test",
    *,
    position_m: tuple[float, float, float] = (5.0, -2.0, 1.0),
    sensor_offsets_m: list[tuple[float, float, float]] | None = None,
) -> NodeSpec:
    return NodeSpec(
        id=node_id,
        node_type=NodeType.SIRITH_TETRA,
        position_m=position_m,
        sensor_offsets_m=list(sensor_offsets_m or TETRA_SENSOR_OFFSETS_PRE_FIX_M),
        capabilities=["audio", "array_localization"],
    )


def expected_sensor_positions(
    node_id: str,
    position_m: tuple[float, float, float],
    yaw_deg: float,
    sensor_offsets_m: list[tuple[float, float, float]],
) -> dict[str, np.ndarray]:
    orientation = NodeOrientation(yaw_deg=yaw_deg)
    return {
        f"{node_id}:ch{index}": sensor_world_position_m(position_m, orientation, offset)
        for index, offset in enumerate(sensor_offsets_m)
    }


def positions_match(actual: dict[str, np.ndarray], expected: dict[str, np.ndarray], atol: float = 1e-9) -> bool:
    return actual.keys() == expected.keys() and all(
        np.allclose(actual[sensor_id], expected[sensor_id], atol=atol) for sensor_id in expected
    )
