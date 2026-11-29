"""Capsule geometry and site pose of the node a recording was captured on.

The extractor steers from node-local capsule offsets and the trajectory
provider needs the node's site pose. Both come from the registered node row;
when the row is missing or does not match the capture, the documented Sirith
tetra default geometry is used and that choice is recorded
(``microphone_geometry_source``) so the manifest shows it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.models import NodeOrientation
from minimappr.object_render.listener_frame_trajectories import NodePose
from minimappr.recording_render.sensor_identifiers import _node_id_from_sensor_id
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M

logger = logging.getLogger(__name__)

GEOMETRY_SOURCE_REGISTERED = "registered_sensor_offsets"
GEOMETRY_SOURCE_SIRITH_DEFAULT_NODE_UNKNOWN = "sirith_default:node_not_registered"
GEOMETRY_SOURCE_SIRITH_DEFAULT_OFFSET_MISMATCH = "sirith_default:sensor_offsets_do_not_match_channels"
POSITION_DIMENSIONS = 3


@dataclass(frozen=True, slots=True, eq=False)
class NodeRenderGeometry:
    node_id: str
    microphone_positions_node_local_m: NDArray[np.float64]
    microphone_geometry_source: str
    node_pose: NodePose | None


async def resolve_node_render_geometry(
    db_storage: Any, stream_key: str, channel_count: int
) -> NodeRenderGeometry:
    node_id = _node_id_from_sensor_id(stream_key)
    node = await db_storage.get_node_by_id(node_id) if db_storage is not None else None
    if not isinstance(node, dict):
        return NodeRenderGeometry(
            node_id, _sirith_default(channel_count), GEOMETRY_SOURCE_SIRITH_DEFAULT_NODE_UNKNOWN, None
        )
    positions, geometry_source = _registered_positions(node.get("sensor_offsets_m"), channel_count)
    return NodeRenderGeometry(node_id, positions, geometry_source, _node_pose(node_id, node))


def _registered_positions(offsets: Any, channel_count: int) -> tuple[NDArray[np.float64], str]:
    try:
        positions = np.asarray(offsets, dtype=np.float64)
    except (TypeError, ValueError):
        positions = np.zeros((0, POSITION_DIMENSIONS))
    if positions.ndim == 2 and positions.shape == (channel_count, POSITION_DIMENSIONS):
        return positions, GEOMETRY_SOURCE_REGISTERED
    return _sirith_default(channel_count), GEOMETRY_SOURCE_SIRITH_DEFAULT_OFFSET_MISMATCH


def _sirith_default(channel_count: int) -> NDArray[np.float64]:
    if channel_count != SIRITH_MIC_POSITIONS_M.shape[0]:
        raise ValueError(
            f"capture has {channel_count} channels but no registered geometry; "
            f"the Sirith default covers {SIRITH_MIC_POSITIONS_M.shape[0]}"
        )
    return np.asarray(SIRITH_MIC_POSITIONS_M, dtype=np.float64)


def _node_pose(node_id: str, node: dict[str, Any]) -> NodePose | None:
    position = node.get("position_m")
    if not isinstance(position, (list, tuple)) or len(position) != POSITION_DIMENSIONS:
        return None
    if any(value is None for value in position):
        return None
    orientation_payload = node.get("orientation") or {}
    try:
        orientation = NodeOrientation(**orientation_payload) if isinstance(orientation_payload, dict) else None
    except ValueError as exc:
        logger.warning("node %s has an invalid orientation (%s); pose unavailable", node_id, exc)
        return None
    return NodePose(
        node_id=node_id,
        position_site_m=(float(position[0]), float(position[1]), float(position[2])),
        orientation=orientation,
    )
