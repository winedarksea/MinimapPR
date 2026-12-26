"""In-memory node and sensor metadata registry."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

import numpy as np
from pydantic import ValidationError

from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.planar_half_space import resolve_node_half_space
from minimappr.core.node_override_application import (
    DEFAULT_OPERATOR_PLACEMENT_POSITION_STD_M,
    applicable_sensor_polarity_override,
    effective_node_spec,
    operator_override_position_m,
    operator_override_position_std_m,
)
from minimappr.core.cross_node_timing_trust import CrossNodeExcludedSensorIds
from minimappr.core.node_latest_clock_quality import NodeLatestClockQuality
from minimappr.core.pair_timing_uncertainty import (
    ClockUncertaintyPolicy,
    NodeClockEvidence,
    node_timing_uncertainty_seconds,
)
from minimappr.core.node_registry_solve_snapshot import SolveGeometrySnapshot, build_solve_geometry_snapshot
from minimappr.core.sensor_world_position import sensor_world_position_m
from minimappr.models import NodeOverrides, NodeSpec, SyncGrade

logger = logging.getLogger(__name__)


class _BakedHeadingNotReported:
    """Sentinel: this report carries no 0x0080 section (JSON heartbeat descriptors never do)."""


BAKED_HEADING_NOT_REPORTED = _BakedHeadingNotReported()

# Re-exported: callers import the override helpers from the registry module.
__all__ = [
    "BAKED_HEADING_NOT_REPORTED",
    "DEFAULT_OPERATOR_PLACEMENT_POSITION_STD_M",
    "NodeRegistry",
    "NodeRuntime",
    "SensorDescriptor",
    "operator_override_position_m",
    "operator_override_position_std_m",
]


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
    # The spec as reported, before operator overrides: an override change
    # re-derives the geometry from it at once instead of on the next frame.
    reported_spec: NodeSpec | None = None
    # Heading the firmware baked into the reported offsets (undone under an
    # orientation override; see effective_node_spec).
    baked_heading_deg: float | None = None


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
        # What single-node detections report (the omni scan has no frame of its own).
        self.latest_clock_quality = NodeLatestClockQuality()
        self._overrides: dict[str, NodeOverrides] = {}
        # Nodes whose placement authority resolved to untrusted (plan 4I): their
        # registration position is a placeholder no cross-node solve may use.
        self._unplaced_node_ids: set[str] = set()
        self._lock = asyncio.Lock()

    def set_coordinate_frame(self, coordinate_frame: LocalCoordinateFrame) -> None:
        """Adopt a new site frame; nodes re-register in it on their next upsert."""
        self._coordinate_frame = coordinate_frame

    async def upsert(
        self,
        spec: NodeSpec,
        last_seen_ns: int,
        *,
        baked_heading_deg: float | None | _BakedHeadingNotReported = BAKED_HEADING_NOT_REPORTED,
    ) -> NodeRuntime:
        """Register ``spec`` as reported (raw offsets); overrides apply here, not upstream.

        ``baked_heading_deg``: the heading the firmware baked into the offsets
        (None = none baked). A report without the position-fix section (the default)
        passes ``BAKED_HEADING_NOT_REPORTED`` to keep the node's last known baked
        heading while its reported offsets are unchanged: the binary frame path
        carries the section, the JSON heartbeat path never does, and dropping it
        there would flip an overridden node between de-rotated and baked geometry.
        """
        # Overrides are read and applied under the lock: geometry derived from
        # overrides that a concurrent swap just replaced can never be stored.
        async with self._lock:
            existing = self._nodes.get(spec.id)
            if existing is not None and last_seen_ns < existing.last_seen_ns:
                return existing
            if isinstance(baked_heading_deg, _BakedHeadingNotReported):
                same_offsets = (
                    existing is not None
                    and existing.reported_spec is not None
                    and existing.reported_spec.sensor_offsets_m == spec.sensor_offsets_m
                )
                baked_heading_deg = existing.baked_heading_deg if same_offsets else None
            return self._register_locked(spec, last_seen_ns, existing, baked_heading_deg)

    def _register_locked(
        self,
        reported_spec: NodeSpec,
        last_seen_ns: int,
        existing: NodeRuntime | None,
        baked_heading_deg: float | None,
    ) -> NodeRuntime:
        """Derive the node's sensors from ``reported_spec`` + current overrides and store them.

        Every descriptor is built before any is stored, so a reader holding the
        lock sees either the whole old geometry or the whole new one (never old
        offsets with a new yaw).
        """
        spec = effective_node_spec(
            reported_spec, self._overrides.get(reported_spec.id), self._coordinate_frame, baked_heading_deg
        )
        if spec.position_m is None:
            raise ValueError("NodeSpec.position_m must be present for runtime registration")
        base = np.asarray(spec.position_m, dtype=np.float64)
        sensor_ids: list[str] = []
        sensor_descriptors: dict[str, SensorDescriptor] = {}
        for index, offset in enumerate(spec.sensor_offsets_m):
            sensor_id = f"{spec.id}:ch{index}"
            sensor_ids.append(sensor_id)
            descriptor = SensorDescriptor(
                sensor_id=sensor_id,
                node_id=spec.id,
                channel_index=index,
                position_m=sensor_world_position_m(base, spec.orientation, offset),
            )
            existing_descriptor = self._sensors.get(sensor_id)
            if existing_descriptor is not None:
                descriptor.effective_sync_grade = existing_descriptor.effective_sync_grade
                descriptor.cluster_id = existing_descriptor.cluster_id
            sensor_descriptors[sensor_id] = descriptor
        runtime = NodeRuntime(
            spec=spec,
            sensor_ids=sensor_ids,
            last_seen_ns=last_seen_ns,
            last_sequence_seen=existing.last_sequence_seen if existing is not None else None,
            boot_session=existing.boot_session if existing is not None else None,
            reported_spec=reported_spec,
            baked_heading_deg=baked_heading_deg,
        )
        self._nodes[spec.id] = runtime
        if existing is not None:
            # A re-registration with fewer channels must retire the dropped
            # channels, or solvers keep pairing against sensors that no longer exist.
            for stale_sensor_id in set(existing.sensor_ids) - sensor_descriptors.keys():
                self._sensors.pop(stale_sensor_id, None)
        self._sensors.update(sensor_descriptors)
        return runtime

    async def load_overrides(self, overrides_by_node_id: dict[str, dict]) -> list[str]:
        """Replace every node's overrides; return the registered nodes whose geometry was re-derived."""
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
            return self._swap_overrides_locked(parsed)

    async def set_overrides(self, node_id: str, overrides: NodeOverrides | dict) -> list[str]:
        parsed = overrides if isinstance(overrides, NodeOverrides) else NodeOverrides.model_validate(overrides)
        async with self._lock:
            replacement = dict(self._overrides)
            if parsed.model_dump(exclude_none=True):
                replacement[node_id] = parsed
            else:
                replacement.pop(node_id, None)
            return self._swap_overrides_locked(replacement)

    def _swap_overrides_locked(self, replacement: dict[str, NodeOverrides]) -> list[str]:
        """Adopt ``replacement`` and re-derive registered nodes whose overrides changed.

        Runs in one lock hold, so an in-flight solve's position snapshot is taken
        wholly before or wholly after the swap.
        """
        previous = self._overrides
        self._overrides = replacement
        changed_node_ids = sorted(
            node_id
            for node_id in previous.keys() | replacement.keys()
            if previous.get(node_id) != replacement.get(node_id)
        )
        rederived_node_ids: list[str] = []
        for node_id in changed_node_ids:
            existing = self._nodes.get(node_id)
            if existing is None or existing.reported_spec is None:
                continue
            try:
                self._register_locked(
                    existing.reported_spec, existing.last_seen_ns, existing, existing.baked_heading_deg
                )
            except ValueError as exc:
                # The node keeps its previous geometry (and its unplaced flag);
                # its next frame's upsert raises the same error on the ingest path.
                logger.warning("Could not apply changed overrides to node %s: %s", node_id, exc)
                continue
            # A newly pinned position places a node its last frame left unplaced,
            # but only once that position actually took effect; the reverse
            # waits for the next frame's placement decision.
            replacement_override = replacement.get(node_id)
            if replacement_override is not None and (
                replacement_override.position_m is not None or replacement_override.position_geo is not None
            ):
                self._unplaced_node_ids.discard(node_id)
            rederived_node_ids.append(node_id)
        return rederived_node_ids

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

    def operator_overrides_for(self, node_id: str) -> NodeOverrides | None:
        """The node's current operator overrides (no I/O; swapped whole, so a read is consistent)."""
        return self._overrides.get(node_id)

    def sensor_flipped_by_operator(self, sensor_id: str) -> bool:
        """Whether ingest negates this sensor (an applicable ``sensor_polarity`` -1; no I/O)."""
        descriptor = self._sensors.get(sensor_id)
        runtime = self._nodes.get(descriptor.node_id) if descriptor is not None else None
        if runtime is None or runtime.reported_spec is None:
            return False
        signs = applicable_sensor_polarity_override(
            self._overrides.get(runtime.spec.id), len(runtime.reported_spec.sensor_offsets_m)
        )
        return signs is not None and signs[descriptor.channel_index] == -1

    async def set_node_unplaced(self, node_id: str, unplaced: bool) -> None:
        async with self._lock:
            if unplaced:
                self._unplaced_node_ids.add(node_id)
            else:
                self._unplaced_node_ids.discard(node_id)

    async def solve_sensor_positions(self, source_node_id: str) -> dict[str, np.ndarray]:
        """``sensor_positions`` without unplaced nodes' placeholders (an unplaced source keeps its own array)."""
        return (await self.solve_geometry_snapshot(source_node_id)).sensor_positions

    async def solve_geometry_snapshot(self, source_node_id: str) -> SolveGeometrySnapshot:
        """Solve positions, position 1σ and temperature overrides from one lock hold."""
        async with self._lock:
            return build_solve_geometry_snapshot(
                sensor_positions_m={sensor_id: descriptor.position_m for sensor_id, descriptor in self._sensors.items()},
                sensor_node_ids={sensor_id: descriptor.node_id for sensor_id, descriptor in self._sensors.items()},
                unplaced_node_ids=frozenset(self._unplaced_node_ids),
                node_position_std_m=self._node_position_std_m_locked(),
                node_temperature_override_c={
                    node_id: override.temperature_c
                    for node_id, override in self._overrides.items()
                    if override.temperature_c is not None
                },
                source_node_id=source_node_id,
            )

    async def delete_node(self, node_id: str) -> None:
        """Drop a node and its sensors from the in-memory registry.

        Used after a node is deleted from storage (API delete; in split mode the
        ingest process via core/node_override_storage_sync.py) so a stale entry
        cannot be re-served. A live node simply re-registers on its next frame.
        """
        async with self._lock:
            self._nodes.pop(node_id, None)
            self._node_clock_evidence.pop(node_id, None)
            self.latest_clock_quality.forget(node_id)
            self._node_position_std_m.pop(node_id, None)
            self._unplaced_node_ids.discard(node_id)
            # The overrides lived on the deleted row; a returning node starts unpinned.
            self._overrides = {other_id: override for other_id, override in self._overrides.items() if other_id != node_id}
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
        """Per-sensor position 1σ (m) from the sensor's node: the pinned position's
        accuracy, else the stationary estimate's spread (as the sidecar geometry push).
        A node with neither is absent and adds nothing to the solve covariance."""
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

    async def cross_node_untrusted_sensor_ids(self) -> CrossNodeExcludedSensorIds:
        """Sensors excluded from cross-node TDOA pairs: their node's latest
        frame was FREE_RUNNING and skewed past trust, or (C3) its timeline
        residual is gated; the set remembers which (core/cross_node_timing_trust.py)."""
        async with self._lock:
            evidence_by_sensor = [
                (sensor_id, self._node_clock_evidence.get(descriptor.node_id))
                for sensor_id, descriptor in self._sensors.items()
            ]
        return CrossNodeExcludedSensorIds(
            (sensor_id for sensor_id, evidence in evidence_by_sensor if evidence and evidence.cross_node_timing_untrusted),
            (
                sensor_id
                for sensor_id, evidence in evidence_by_sensor
                if evidence and evidence.cross_node_timeline_residual_gated
            ),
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

    async def node_half_space(self, node_id: str, planar_default: str) -> str | None:
        """Coplanar array up/down constraint (D7) for the given node: its own
        declaration, else ``planar_default`` for a planar node, else "none";
        None for an unknown node."""
        async with self._lock:
            runtime = self._nodes.get(node_id)
            if runtime is None:
                return None
            return resolve_node_half_space(runtime.spec, planar_default)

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
