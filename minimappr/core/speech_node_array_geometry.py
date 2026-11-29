"""Node array geometry for speech attribution and beam extraction (S5).

The node-local frame is the R5 recording frame (``object_render``): origin at
the capsule centroid of the node's sensors (site ENU), axes rotated by the
node's ``NodeOrientation``; azimuth counter-clockwise from body +X, elevation
up (AmbiX convention, ``polar_from_cartesian``). Bearings stored on a
``TrackAttribution`` are in this frame, so the beam extractors steer with the
same numbers the attributor wrote.

Microphone positions are returned in the caller's ``sensor_ids`` order, which
is the clip's channel order (``SpeechClipAudio.channels`` rows).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.listener_frame_trajectories import (
    NodePose,
    polar_from_cartesian,
    site_position_to_node_local,
)

Vector3 = tuple[float, float, float]


class SpeechNodeGeometryUnavailableError(RuntimeError):
    """The node (or one of the requested sensors) has no registered position."""


@dataclass(frozen=True, slots=True)
class NodeLocalPolarDirection:
    azimuth_deg: float
    elevation_deg: float
    distance_m: float


@dataclass(frozen=True, slots=True, eq=False)
class SpeechNodeArrayGeometry:
    node_id: str
    # Position = capsule centroid in site ENU (so node-local == centroid-relative).
    node_pose: NodePose
    sensor_ids: tuple[str, ...]
    # (M, 3) node-local capsule positions in ``sensor_ids`` order.
    microphone_positions_node_local_m: NDArray[np.float64]

    @property
    def position_site_m(self) -> Vector3:
        return self.node_pose.position_site_m

    def node_local_direction_of_site_position(self, position_site_m: Sequence[float]) -> NodeLocalPolarDirection:
        """Raises ``ValueError`` when the position coincides with the capsule centroid."""
        azimuth_deg, elevation_deg, distance_m = polar_from_cartesian(
            site_position_to_node_local(position_site_m, self.node_pose)
        )
        return NodeLocalPolarDirection(azimuth_deg, elevation_deg, distance_m)


class RegistrySpeechNodeArrayGeometryProvider:
    """Builds geometry from the live ``NodeRegistry`` (sensor positions are site ENU)."""

    def __init__(self, *, registry: Any) -> None:
        self._registry = registry

    async def geometry_for(self, node_id: str, sensor_ids: Sequence[str] | None = None) -> SpeechNodeArrayGeometry:
        descriptors = await self._registry.sensors_for_node(node_id)
        if not descriptors:
            raise SpeechNodeGeometryUnavailableError(f"node {node_id!r} has no registered sensors")
        positions_by_sensor_id = {
            descriptor.sensor_id: np.asarray(descriptor.position_m, dtype=np.float64) for descriptor in descriptors
        }
        ordered_sensor_ids = tuple(sensor_ids) if sensor_ids is not None else tuple(sorted(positions_by_sensor_id))
        missing = [sensor_id for sensor_id in ordered_sensor_ids if sensor_id not in positions_by_sensor_id]
        if missing:
            raise SpeechNodeGeometryUnavailableError(f"node {node_id!r}: no position for sensors {missing}")
        site_positions = np.stack([positions_by_sensor_id[sensor_id] for sensor_id in ordered_sensor_ids])
        orientation = await self._node_orientation(node_id)
        centroid = site_positions.mean(axis=0)
        node_pose = NodePose(
            node_id=node_id,
            position_site_m=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
            orientation=orientation,
        )
        local_positions = np.stack([site_position_to_node_local(position, node_pose) for position in site_positions])
        return SpeechNodeArrayGeometry(
            node_id=node_id,
            node_pose=node_pose,
            sensor_ids=ordered_sensor_ids,
            microphone_positions_node_local_m=local_positions,
        )

    async def _node_orientation(self, node_id: str):
        for runtime in await self._registry.list_nodes():
            if runtime.spec.id == node_id:
                return runtime.spec.orientation
        raise SpeechNodeGeometryUnavailableError(f"node {node_id!r} has sensors but no registered node spec")
