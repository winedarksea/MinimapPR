"""In-memory node and sensor metadata registry."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

import numpy as np
from pydantic import ValidationError

from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.pair_timing_uncertainty import (
    ClockUncertaintyPolicy,
    NodeClockEvidence,
    node_timing_uncertainty_seconds,
)
from minimappr.core.reported_position_fix import solve_sensor_positions_excluding_unplaced
from minimappr.core.sensor_world_position import sensor_world_position_m
from minimappr.models import NodeOverrides, NodeSpec, SyncGrade, Vec3

logger = logging.getLogger(__name__)


def operator_override_position_m(
    override: NodeOverrides,
    coordinate_frame: LocalCoordinateFrame | None,
) -> Vec3 | None:
    """Site-frame position an operator pinned, or None if position is not overridden.

    A local ``position_m`` wins when both are entered. A ``position_geo``-only
    override is projected into the site frame: leaving ``position_m`` at the
    reported GPS value would place the node somewhere the operator did not say.
    """
    if override.position_m is not None:
        return (float(override.position_m[0]), float(override.position_m[1]), float(override.position_m[2]))
    if override.position_geo is None:
        return None
    if coordinate_frame is None:
        raise ValueError("a position_geo override needs the site coordinate frame to map it to position_m")
    return coordinate_frame.geo_to_local(override.position_geo)


# Accuracy assumed for an operator-entered position with no stated accuracy: a
# tape- or laser-measured placement is good to about a decimetre. Operators
# with a survey-grade or phone-GPS placement enter position_std_m explicitly.
DEFAULT_OPERATOR_PLACEMENT_POSITION_STD_M = 0.1


def operator_override_position_std_m(override: NodeOverrides) -> float | None:
    """1-sigma accuracy of an operator-pinned position; None when position is not pinned.

    The same value the geometry push sends the sidecar, so both ingest paths
    widen a hand-measured node's solves alike.
    """
    if override.position_m is None and override.position_geo is None:
        return None
    if override.position_std_m is not None:
        return float(override.position_std_m)
    return DEFAULT_OPERATOR_PLACEMENT_POSITION_STD_M


@dataclass(slots=True)
class SensorDescriptor:
    sensor_id: str
    node_id: str
    channel_index: int
    position_m: np.ndarray
    effective_sync_grade: SyncGrade = field(default=SyncGrade.FREE)
    cluster_id: str | None = field(default=None)


@dataclass(slots=True)
class NodeRuntime:
    spec: NodeSpec
    sensor_ids: list[str]
    last_seen_ns: int
    last_sequence_seen: int | None = None
    boot_session: str | None = None


class NodeRegistry:
    def __init__(self, coordinate_frame: LocalCoordinateFrame | None = None) -> None:
        # Needed only to map position_geo-only overrides; rebound on site-origin change.
        self._coordinate_frame = coordinate_frame
        self._nodes: dict[str, NodeRuntime] = {}
        self._sensors: dict[str, SensorDescriptor] = {}
        self._latest_observations: dict[str, str] = {}
        # Per-node position 1σ (m) from the stationary KDE estimate (the value
        # the geometry push sends as a stationary_estimate's position_std_m).
        self._node_position_std_m: dict[str, float] = {}
        # Latest clock report per node; the cross-node TDOA pair weights derive
        # from it (core/pair_timing_uncertainty.py).
        self._node_clock_evidence: dict[str, NodeClockEvidence] = {}
        self._overrides: dict[str, NodeOverrides] = {}
        # Nodes whose placement authority resolved to untrusted (plan 4I): their
        # registration position is a placeholder no cross-node solve may use.
        self._unplaced_node_ids: set[str] = set()
        self._lock = asyncio.Lock()

    def set_coordinate_frame(self, coordinate_frame: LocalCoordinateFrame) -> None:
        """Adopt a new site frame; nodes re-register in it on their next upsert."""
        self._coordinate_frame = coordinate_frame

    async def upsert(self, spec: NodeSpec, last_seen_ns: int) -> NodeRuntime:
        override = self._overrides.get(spec.id)
        if override is not None:
            update: dict[str, object] = {}
            override_position_m = operator_override_position_m(override, self._coordinate_frame)
            if override_position_m is not None:
                update["position_m"] = override_position_m
            if override.position_geo is not None:
                update["position_geo"] = override.position_geo
            if override.orientation is not None:
                update["orientation"] = override.orientation
            if override.sensor_offsets_m is not None:
                if len(override.sensor_offsets_m) == len(spec.sensor_offsets_m):
                    update["sensor_offsets_m"] = list(override.sensor_offsets_m)
                else:
                    logger.warning(
                        "Ignoring sensor_offsets_m override for node %s: %d offsets for %d reported channels",
                        spec.id,
                        len(override.sensor_offsets_m),
                        len(spec.sensor_offsets_m),
                    )
            if override.mobility is not None:
                update["mobility"] = override.mobility
            if override.capabilities is not None:
                update["capabilities"] = override.capabilities
            if update:
                spec = spec.model_copy(update=update)
        if spec.position_m is None:
            raise ValueError("NodeSpec.position_m must be present for runtime registration")
        base = np.asarray(spec.position_m, dtype=np.float64)
        sensor_ids: list[str] = []
        sensor_descriptors: dict[str, SensorDescriptor] = {}

        for index, offset in enumerate(spec.sensor_offsets_m):
            sensor_id = f"{spec.id}:ch{index}"
            sensor_ids.append(sensor_id)
            sensor_descriptors[sensor_id] = SensorDescriptor(
                sensor_id=sensor_id,
                node_id=spec.id,
                channel_index=index,
                position_m=sensor_world_position_m(base, spec.orientation, offset),
            )

        async with self._lock:
            existing = self._nodes.get(spec.id)
            if existing is not None and last_seen_ns < existing.last_seen_ns:
                return existing
            for sensor_id, descriptor in sensor_descriptors.items():
                existing_descriptor = self._sensors.get(sensor_id)
                if existing_descriptor is not None:
                    descriptor.effective_sync_grade = existing_descriptor.effective_sync_grade
                    descriptor.cluster_id = existing_descriptor.cluster_id
            runtime = NodeRuntime(
                spec=spec,
                sensor_ids=sensor_ids,
                last_seen_ns=last_seen_ns,
                last_sequence_seen=existing.last_sequence_seen if existing is not None else None,
                boot_session=existing.boot_session if existing is not None else None,
            )
            self._nodes[spec.id] = runtime
            for sensor_id, descriptor in sensor_descriptors.items():
                self._sensors[sensor_id] = descriptor
        return runtime

    async def load_overrides(self, overrides_by_node_id: dict[str, dict]) -> None:
        parsed: dict[str, NodeOverrides] = {}
        for node_id, payload in overrides_by_node_id.items():
            if not isinstance(payload, dict) or not payload:
                continue
            try:
                parsed[node_id] = NodeOverrides.model_validate(payload)
            except ValidationError as exc:
                # A row stored before overrides were validated (e.g. a NaN
                # position) must not stop every other node from loading.
                logger.warning("Ignoring unusable stored overrides for node %s: %s", node_id, exc)
        async with self._lock:
            self._overrides = parsed

    async def set_overrides(self, node_id: str, overrides: NodeOverrides | dict) -> None:
        parsed = overrides if isinstance(overrides, NodeOverrides) else NodeOverrides.model_validate(overrides)
        async with self._lock:
            if parsed.model_dump(exclude_none=True):
                self._overrides[node_id] = parsed
            else:
                self._overrides.pop(node_id, None)

    def position_policy_for(self, node_id: str, reported_mobility: str) -> tuple[str, str]:
        """Return operator-effective mobility and position filter without I/O.

        This is deliberately available before ingest normalization: applying the
        override only in ``upsert`` is too late to affect GPS processing.
        """
        override = self._overrides.get(node_id)
        mobility = override.mobility if override and override.mobility else reported_mobility
        mobility = "mobile" if mobility == "mobile" else "stationary"
        explicit_filter = override.position_filter if override else None
        return mobility, explicit_filter or ("kalman" if mobility == "mobile" else "kde")

    def has_operator_position_override(self, node_id: str) -> bool:
        """Whether an operator pinned this node's position (no I/O; read before normalization)."""
        override = self._overrides.get(node_id)
        return override is not None and (override.position_m is not None or override.position_geo is not None)

    def has_operator_orientation_override(self, node_id: str) -> bool:
        override = self._overrides.get(node_id)
        return override is not None and override.orientation is not None

    async def set_node_unplaced(self, node_id: str, unplaced: bool) -> None:
        async with self._lock:
            if unplaced:
                self._unplaced_node_ids.add(node_id)
            else:
                self._unplaced_node_ids.discard(node_id)

    async def solve_sensor_positions(self, source_node_id: str) -> dict[str, np.ndarray]:
        """``sensor_positions`` without unplaced nodes' placeholders (an unplaced source keeps its own array)."""
        async with self._lock:
            positions = {sensor_id: descriptor.position_m.copy() for sensor_id, descriptor in self._sensors.items()}
            if not self._unplaced_node_ids:
                return positions
            return solve_sensor_positions_excluding_unplaced(
                positions,
                {sensor_id: descriptor.node_id for sensor_id, descriptor in self._sensors.items()},
                frozenset(self._unplaced_node_ids),
                source_node_id,
            )

    async def delete_node(self, node_id: str) -> None:
        """Drop a node and its sensors from the in-memory registry.

        Used after a node is deleted from storage so a stale entry cannot be
        re-served. A live node simply re-registers on its next ingest frame.
        """
        async with self._lock:
            self._nodes.pop(node_id, None)
            self._node_clock_evidence.pop(node_id, None)
            self._unplaced_node_ids.discard(node_id)
            stale_sensor_ids = [
                sensor_id
                for sensor_id, descriptor in self._sensors.items()
                if descriptor.node_id == node_id
            ]
            for sensor_id in stale_sensor_ids:
                self._sensors.pop(sensor_id, None)
                self._latest_observations.pop(sensor_id, None)

    async def list_nodes(self) -> list[NodeRuntime]:
        async with self._lock:
            return list(self._nodes.values())

    async def sensor_positions(self) -> dict[str, np.ndarray]:
        async with self._lock:
            return {sensor_id: descriptor.position_m.copy() for sensor_id, descriptor in self._sensors.items()}

    async def set_node_position_std_m(self, node_id: str, position_std_m: float) -> None:
        """Record a node's position 1σ (m), e.g. from the ingest position-Kalman P."""
        async with self._lock:
            self._node_position_std_m[node_id] = max(float(position_std_m), 0.0)

    async def sensor_position_std_m(self) -> dict[str, float]:
        """Per-sensor position 1σ (m), inherited from the sensor's node.

        Same precedence as the sidecar geometry push: an operator-pinned
        position's accuracy, else the stationary estimate's spread. A node with
        neither is absent (states no accuracy), so it adds nothing to the solve
        covariance (``core/node_position_covariance.py``).
        """
        async with self._lock:
            node_position_std_m = self._node_position_std_m_locked()
            return {
                sensor_id: node_position_std_m[descriptor.node_id]
                for sensor_id, descriptor in self._sensors.items()
                if descriptor.node_id in node_position_std_m
            }

    async def node_position_std_m(self, node_id: str) -> float | None:
        """One node's position 1σ (m), same precedence as ``sensor_position_std_m``."""
        async with self._lock:
            return self._node_position_std_m_locked().get(node_id)

    def _node_position_std_m_locked(self) -> dict[str, float]:
        node_position_std_m: dict[str, float] = dict(self._node_position_std_m)
        for node_id, override in self._overrides.items():
            override_std_m = operator_override_position_std_m(override)
            if override_std_m is not None:
                node_position_std_m[node_id] = override_std_m
        return node_position_std_m

    async def record_node_clock_evidence(self, node_id: str, evidence: NodeClockEvidence) -> None:
        async with self._lock:
            self._node_clock_evidence[node_id] = evidence

    async def sensor_timing_uncertainty_seconds(self, policy: ClockUncertaintyPolicy) -> dict[str, float]:
        """Per-sensor clock 1σ (s), inherited from the sensor's node.

        A node that has not reported a clock yet takes the policy's unknown
        uncertainty: it is admitted, with a wide error, never excluded.
        """
        async with self._lock:
            return {
                sensor_id: node_timing_uncertainty_seconds(self._node_clock_evidence.get(descriptor.node_id), policy)
                for sensor_id, descriptor in self._sensors.items()
            }

    async def cross_node_untrusted_sensor_ids(self) -> frozenset[str]:
        """Sensors whose node's latest frame was FREE_RUNNING and skewed past
        trust: excluded from cross-node TDOA pairs (core/cross_node_timing_trust.py)."""
        async with self._lock:
            return frozenset(
                sensor_id
                for sensor_id, descriptor in self._sensors.items()
                if (evidence := self._node_clock_evidence.get(descriptor.node_id)) is not None
                and evidence.cross_node_timing_untrusted
            )

    async def sensor_node_ids(
        self,
        sensor_ids: list[str] | None = None,
    ) -> dict[str, str]:
        async with self._lock:
            selected_ids = sensor_ids if sensor_ids is not None else list(self._sensors)
            return {
                sensor_id: self._sensors[sensor_id].node_id
                for sensor_id in selected_ids
                if sensor_id in self._sensors
            }

    async def node_half_space(self, node_id: str) -> str | None:
        """Coplanar array up/down constraint (D7) for the given node, or None
        if the node doesn't declare one (e.g. non-coplanar arrays)."""
        async with self._lock:
            runtime = self._nodes.get(node_id)
            if runtime is None:
                return None
            return runtime.spec.half_space

    async def sensors_for_node(self, node_id: str) -> list[SensorDescriptor]:
        async with self._lock:
            return [descriptor for descriptor in self._sensors.values() if descriptor.node_id == node_id]

    async def record_observation(self, sensor_id: str, observation_id: str) -> None:
        async with self._lock:
            self._latest_observations[sensor_id] = observation_id

    async def record_frame_sequence(
        self,
        *,
        node_id: str,
        boot_session: str,
        frame_sequence: int | None,
    ) -> int:
        if frame_sequence is None:
            return 0
        normalized_boot_session = boot_session or None
        async with self._lock:
            runtime = self._nodes.get(node_id)
            if runtime is None:
                return 0
            if runtime.boot_session != normalized_boot_session:
                runtime.boot_session = normalized_boot_session
                runtime.last_sequence_seen = frame_sequence
                return 0
            last_sequence_seen = runtime.last_sequence_seen
            gap_size = 0
            if last_sequence_seen is not None and frame_sequence > last_sequence_seen + 1:
                gap_size = frame_sequence - (last_sequence_seen + 1)
            if last_sequence_seen is None or frame_sequence > last_sequence_seen:
                runtime.last_sequence_seen = frame_sequence
            return gap_size

    async def latest_observation_ids(self, sensor_ids: list[str]) -> list[str]:
        async with self._lock:
            values = [self._latest_observations.get(sensor_id) for sensor_id in sensor_ids]
        return [value for value in values if value is not None]

    async def node_id_for_sensor(self, sensor_id: str) -> str | None:
        async with self._lock:
            descriptor = self._sensors.get(sensor_id)
            if descriptor is None:
                return None
            return descriptor.node_id

    async def update_sensor_sync_grade(self, sensor_id: str, grade: SyncGrade) -> None:
        async with self._lock:
            descriptor = self._sensors.get(sensor_id)
            if descriptor is not None:
                descriptor.effective_sync_grade = grade

    async def update_node_sensor_sync_grade(
        self,
        node_id: str,
        grade: SyncGrade,
    ) -> None:
        async with self._lock:
            for descriptor in self._sensors.values():
                if descriptor.node_id == node_id:
                    descriptor.effective_sync_grade = grade

    async def update_node_cluster(self, node_id: str, cluster_id: str | None) -> None:
        async with self._lock:
            for descriptor in self._sensors.values():
                if descriptor.node_id == node_id:
                    descriptor.cluster_id = cluster_id

    async def sensor_sync_grades(self) -> dict[str, SyncGrade]:
        async with self._lock:
            return {sid: d.effective_sync_grade for sid, d in self._sensors.items()}

    async def gain_offset_db_for_sensor(self, sensor_id: str) -> float:
        async with self._lock:
            return self._gain_offset_db_for_sensor_unlocked(sensor_id)

    async def sensor_gain_offsets_db(
        self,
        sensor_ids: list[str],
    ) -> dict[str, float]:
        async with self._lock:
            return {
                sensor_id: self._gain_offset_db_for_sensor_unlocked(sensor_id)
                for sensor_id in sensor_ids
                if sensor_id in self._sensors
            }

    def _gain_offset_db_for_sensor_unlocked(self, sensor_id: str) -> float:
        descriptor = self._sensors.get(sensor_id)
        if descriptor is None:
            return 0.0
        runtime = self._nodes.get(descriptor.node_id)
        if runtime is None:
            return 0.0
        properties = runtime.spec.properties if isinstance(runtime.spec.properties, dict) else {}
        raw = properties.get("gain_offset_db")
        if raw is None and isinstance(properties.get("audio"), dict):
            raw = properties["audio"].get("gain_offset_db")
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.0
