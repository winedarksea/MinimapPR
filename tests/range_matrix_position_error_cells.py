"""Extra range-matrix cells whose nodes really stand off their stated positions.

GPS clocks, so the position error is the only cross-node error left. The curvature guard knows the
clocks but not the position errors; these cells show whether it then keeps a false near fix. They
are not part of the 64 cells (``tests/range_matrix_cells.py``), whose table and limits stay as they are.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from minimappr.core.geo import LocalCoordinateFrame
from tests.acoustic_scene_synthesis import scene_node_near_enu
from tests.range_matrix_cells import (
    AIR_ABSORPTION_DB_PER_M,
    CLOCK_GPS_LOCKED,
    COORDINATE_MODE,
    LAYOUT_FOUR_NODE_SPREAD,
    LAYOUT_FOUR_NODE_WIDE,
    POSITION_GPS,
    SITE_ORIGIN,
    RangeMatrixCell,
    RealizedCell,
    realize_cell,
)
from tests.realistic_capture_synthesis import spreading_gains_relative_to_nearest

STATED_POSITION_STDS_M = (1.5, 3.0)
POSITION_ERROR_RANGES_M = (10.0, 100.0, 1000.0)
POSITION_ERROR_LAYOUTS = (LAYOUT_FOUR_NODE_SPREAD, LAYOUT_FOUR_NODE_WIDE)
# Keeps these draws apart from the noise drawn from the same seed.
POSITION_DRAW_STREAM = 0x9051


def _position_source(stated_std_m: float) -> str:
    return f"nodes_off_{stated_std_m}m"


_STATED_STD_BY_SOURCE = {_position_source(std_m): std_m for std_m in STATED_POSITION_STDS_M}


def position_error_cells() -> list[RangeMatrixCell]:
    return [
        RangeMatrixCell(range_m, layout, CLOCK_GPS_LOCKED, _position_source(std_m))
        for range_m in POSITION_ERROR_RANGES_M
        for layout in POSITION_ERROR_LAYOUTS
        for std_m in STATED_POSITION_STDS_M
    ]


def realize_position_error_cell(cell: RangeMatrixCell, seed: int) -> RealizedCell:
    """The operator entered the nominal positions; each node truly stands one random draw away.

    The source keeps its place relative to the nominal layout, so a seed changes only the nodes.
    """
    stated_std_m = _STATED_STD_BY_SOURCE[cell.position_source]
    nominal = realize_cell(replace(cell, position_source=POSITION_GPS))
    frame = LocalCoordinateFrame(origin=SITE_ORIGIN, mode=COORDINATE_MODE)
    draws = np.random.default_rng([POSITION_DRAW_STREAM, seed])
    true_nodes, reported_nodes = [], []
    for reported in nominal.reported_nodes:
        node = reported.scene_node
        entered_m = nominal.scene.node_position_enu_m(node.node_id)
        true_node = scene_node_near_enu(
            frame,
            node_id=node.node_id,
            node_type=node.node_type,
            approximate_position_enu_m=tuple(entered_m + stated_std_m * draws.standard_normal(3)),
            sensor_offsets_body_m=node.sensor_offsets_body_m,
        )
        true_nodes.append(true_node)
        reported_nodes.append(replace(
            reported,
            scene_node=true_node,
            entered_position_enu_m=tuple(float(axis) for axis in entered_m),
            stated_position_std_m=stated_std_m,
        ))
    scene = replace(nominal.scene, nodes=tuple(true_nodes))
    return RealizedCell(
        cell=cell,
        scene=scene,
        reported_nodes=tuple(reported_nodes),
        sensor_gain_relative_to_nearest=spreading_gains_relative_to_nearest(scene, AIR_ABSORPTION_DB_PER_M),
        observer_position_m=np.mean(np.stack(list(scene.sensor_positions_enu_m().values())), axis=0),
    )
