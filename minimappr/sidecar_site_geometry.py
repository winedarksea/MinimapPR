"""Build the site-geometry snapshot Python pushes to the Rust sidecar.

Wire shape: ``SiteGeometryPush`` in ``docs/localization_solve_contract.md``
section 10. The snapshot is the solve geometry Rust uses ahead of raw packet GPS:

- operator position overrides (``operator_override``), with the entered
  accuracy as ``position_std_m``;
- the filtered KDE estimate of every stationary node without an override
  (``stationary_estimate``), so per-packet GPS jitter never becomes solve
  geometry;
- an orientation-only entry (no ``position_m``) for a node whose operator
  pinned only its mount orientation: Rust keeps its raw GPS position and
  applies this rotation, which the packet itself never carries;
- the operator's array overrides on whichever entry the node gets (or on an
  entry of their own): ``sensor_offsets_m`` replaces the packet's body
  offsets, ``sensor_polarity`` flips inverted channels at ingest. Both are
  sent only when they cover every reported channel, the rule the Python
  registry applies (``node_override_application``), so both paths solve on
  the same array. A node without them gets the same wire entry as before.
- the operator's ``mount_height`` of a planar node, on the same terms: on the
  entry the node gets, or on one of its own;
- ``node_temperature_overrides_c``: each node's operator air temperature
  (``NodeOverrides.temperature_c``), independent of placement, for the shared
  per-solve rule (``core/node_temperature_override.py``,
  ``minimappr_core::node_temperature_override``).

Inputs are storage rows (node rows and estimator checkpoints), not in-memory
estimator state, so the same builder serves the combined process and the
split-mode API process that owns the sidecar but not the estimator.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.node_override_application import (
    applicable_sensor_offsets_override,
    applicable_sensor_polarity_override,
)
from minimappr.core.localization_provenance import (
    contract_projection_for_coordinate_frame_mode,
    site_frame_id_for_coordinate_frame,
)
from minimappr.core.node_position_estimator import checkpointed_stationary_estimate
from minimappr.core.node_registry import (
    DEFAULT_OPERATOR_PLACEMENT_POSITION_STD_M,  # noqa: F401  re-exported: the push's default accuracy
    operator_override_position_m,
    operator_override_position_std_m,
)
from minimappr.core.planar_half_space import applicable_mount_height
from minimappr.core.sensor_world_position import (
    IDENTITY_BODY_TO_WORLD_QUATERNION_WXYZ,
    body_to_world_quaternion_wxyz,
)
from minimappr.models import GeoPoint, NodeOrientation, NodeOverrides

logger = logging.getLogger(__name__)

PLACEMENT_SOURCE_OPERATOR_OVERRIDE = "operator_override"
PLACEMENT_SOURCE_STATIONARY_ESTIMATE = "stationary_estimate"


def contract_projection_for(coordinate_frame: LocalCoordinateFrame) -> str:
    """Contract projection name of the frame Python actually uses."""
    return str(contract_projection_for_coordinate_frame_mode(coordinate_frame.mode))


@dataclass(frozen=True, slots=True)
class SiteNodePlacement:
    # None (with position_std_m None) = orientation-only placement.
    position_m: tuple[float, float, float] | None
    position_std_m: float | None
    placement_source: str
    body_to_world_quaternion_wxyz: tuple[float, float, float, float] | None
    # The rotation is an operator orientation override (not the node's own
    # report): the sidecar then undoes the heading firmware baked into the
    # packet's offsets so it is not applied twice (plan 4I).
    operator_orientation_override: bool = False
    # Operator body-frame offsets in channel order; None keeps the packet's.
    sensor_offsets_m: tuple[tuple[float, float, float], ...] | None = None
    # Per-channel +1 / -1 with at least one -1; None leaves the audio as sent.
    sensor_polarity: tuple[int, ...] | None = None
    # Operator placement of a planar array (near_ground / elevated); None keeps
    # the node's own half_space, else the site default.
    mount_height: str | None = None

    def to_wire(self) -> dict[str, object]:
        wire: dict[str, object] = {"placement_source": self.placement_source}
        if self.position_m is not None:
            wire["position_m"] = list(self.position_m)
            wire["position_std_m"] = self.position_std_m
        # Keys omitted mean no rotation pinned and not an override in the contract.
        if self.body_to_world_quaternion_wxyz is not None:
            wire["body_to_world_quaternion_wxyz"] = list(self.body_to_world_quaternion_wxyz)
        if self.operator_orientation_override:
            wire["operator_orientation_override"] = True
            # An override of zero is a rotation too: sidecars that see only the flag
            # keep the packet's orientation, or refuse the entry as empty.
            wire.setdefault("body_to_world_quaternion_wxyz", list(IDENTITY_BODY_TO_WORLD_QUATERNION_WXYZ))
        # Keys omitted mean the packet's offsets and unflipped audio.
        if self.sensor_offsets_m is not None:
            wire["sensor_offsets_m"] = [list(offset) for offset in self.sensor_offsets_m]
        if self.sensor_polarity is not None:
            wire["sensor_polarity"] = list(self.sensor_polarity)
        if self.mount_height is not None:
            wire["mount_height"] = self.mount_height
            if not self._has_content_older_sidecars_know():
                # A sidecar built before mount_height refuses an entry it reads as
                # empty, and at launch that refusal stops it. One +1 is a no-op.
                wire["sensor_polarity"] = [1]
        return wire

    def _has_content_older_sidecars_know(self) -> bool:
        return any(
            value is not None
            for value in (self.position_m, self.body_to_world_quaternion_wxyz, self.sensor_offsets_m, self.sensor_polarity)
        ) or self.operator_orientation_override


@dataclass(frozen=True, slots=True)
class SiteGeometrySnapshot:
    """One full geometry snapshot, without its revision (assigned on adoption)."""

    site_frame_id: str
    site_origin: GeoPoint
    projection: str
    node_placements: Mapping[str, SiteNodePlacement]
    # A factory: Python 3.11 rejects an unhashable mappingproxy as a plain default.
    node_temperature_overrides_c: Mapping[str, float] = dataclasses.field(default_factory=lambda: MappingProxyType({}))

    def to_push_body(self, geometry_push_revision: int) -> dict[str, object]:
        body: dict[str, object] = {
            "site_frame_id": self.site_frame_id,
            "geometry_push_revision": geometry_push_revision,
            "site_origin": {
                "lat": self.site_origin.lat,
                "lon": self.site_origin.lon,
                "alt_m": self.site_origin.alt_m,
            },
            "projection": self.projection,
            "node_placements": {
                node_id: self.node_placements[node_id].to_wire() for node_id in sorted(self.node_placements)
            },
        }
        # Key omitted means none in the contract, so a push without overrides is unchanged on the wire.
        if self.node_temperature_overrides_c:
            body["node_temperature_overrides_c"] = {
                node_id: self.node_temperature_overrides_c[node_id] for node_id in sorted(self.node_temperature_overrides_c)
            }
        return body

    def differs_beyond_estimate_drift(
        self,
        previous: "SiteGeometrySnapshot | None",
        *,
        estimate_move_threshold_m: float,
    ) -> bool:
        """Whether this snapshot should replace ``previous`` in the sidecar.

        Any change of frame, node set, placement source, operator placement or
        orientation counts. A stationary estimate counts only once it has moved
        more than the threshold: the KDE re-evaluates continually, and pushing
        every centimetre of re-estimation would churn the sidecar's layout
        revision without improving any solve.
        """
        if previous is None:
            return True
        if (
            self.site_frame_id != previous.site_frame_id
            or self.projection != previous.projection
            or self.site_origin != previous.site_origin
            or set(self.node_placements) != set(previous.node_placements)
            or dict(self.node_temperature_overrides_c) != dict(previous.node_temperature_overrides_c)
        ):
            return True
        for node_id, placement in self.node_placements.items():
            previous_placement = previous.node_placements[node_id]
            if (
                placement.placement_source != previous_placement.placement_source
                or placement.body_to_world_quaternion_wxyz != previous_placement.body_to_world_quaternion_wxyz
                or placement.operator_orientation_override != previous_placement.operator_orientation_override
                or placement.sensor_offsets_m != previous_placement.sensor_offsets_m
                or placement.sensor_polarity != previous_placement.sensor_polarity
                or placement.mount_height != previous_placement.mount_height
            ):
                return True
            if placement.placement_source == PLACEMENT_SOURCE_OPERATOR_OVERRIDE or placement.position_m is None:
                if placement != previous_placement:
                    return True
                continue
            moved_m = float(
                np.linalg.norm(np.subtract(placement.position_m, previous_placement.position_m))
            )
            if moved_m > estimate_move_threshold_m:
                return True
        return False


def _orientation_quaternion(node_row: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    # The row's orientation is already effective (override, else reported); an
    # empty dict means no orientation is known, which the contract spells as identity.
    raw_orientation = node_row.get("orientation")
    if not isinstance(raw_orientation, dict) or not raw_orientation:
        return None
    return body_to_world_quaternion_wxyz(NodeOrientation.model_validate(raw_orientation))


def _node_overrides(node_row: Mapping[str, Any]) -> NodeOverrides | None:
    raw_overrides = node_row.get("overrides")
    if not isinstance(raw_overrides, dict) or not raw_overrides:
        return None
    return NodeOverrides.model_validate(raw_overrides)


def _has_operator_orientation_override(node_row: Mapping[str, Any]) -> bool:
    overrides = _node_overrides(node_row)
    return overrides is not None and overrides.orientation is not None


def _operator_placement(
    node_row: Mapping[str, Any],
    coordinate_frame: LocalCoordinateFrame,
) -> SiteNodePlacement | None:
    overrides = _node_overrides(node_row)
    if overrides is None:
        return None
    position_m = operator_override_position_m(overrides, coordinate_frame)
    if position_m is None:
        return None
    return SiteNodePlacement(
        position_m=position_m,
        position_std_m=operator_override_position_std_m(overrides),
        placement_source=PLACEMENT_SOURCE_OPERATOR_OVERRIDE,
        body_to_world_quaternion_wxyz=_orientation_quaternion(node_row),
        operator_orientation_override=overrides.orientation is not None,
    )


def _stationary_estimate_placement(
    node_row: Mapping[str, Any],
    estimator_checkpoint: object,
    coordinate_frame: LocalCoordinateFrame,
) -> SiteNodePlacement | None:
    # A node switched to mobile or Kalman keeps its stale KDE checkpoint in
    # storage; that geometry no longer describes where the node is.
    if node_row.get("mobility") != "stationary" or node_row.get("effective_position_filter") != "kde":
        return None
    estimate = checkpointed_stationary_estimate(estimator_checkpoint)
    if estimate is None:
        return None
    position_m = coordinate_frame.geo_to_local(estimate.estimate_geo)
    if not all(math.isfinite(axis) for axis in position_m):
        return None
    return SiteNodePlacement(
        position_m=position_m,
        position_std_m=estimate.horizontal_std_m,
        placement_source=PLACEMENT_SOURCE_STATIONARY_ESTIMATE,
        body_to_world_quaternion_wxyz=_orientation_quaternion(node_row),
        operator_orientation_override=_has_operator_orientation_override(node_row),
    )


def _orientation_only_placement(node_row: Mapping[str, Any]) -> SiteNodePlacement | None:
    """An operator orientation override on a node with no pushed position."""
    overrides = _node_overrides(node_row)
    if overrides is None or overrides.orientation is None:
        return None
    return SiteNodePlacement(
        position_m=None,
        position_std_m=None,
        placement_source=PLACEMENT_SOURCE_OPERATOR_OVERRIDE,
        body_to_world_quaternion_wxyz=body_to_world_quaternion_wxyz(overrides.orientation),
        operator_orientation_override=True,
    )


def _applicable_channel_overrides(
    node_id: object, overrides: NodeOverrides, reported_channel_count: int
) -> dict[str, Any]:
    """The offset and polarity overrides that cover every reported channel."""
    for name, entered in (("sensor_offsets_m", overrides.sensor_offsets_m), ("sensor_polarity", overrides.sensor_polarity)):
        if entered is not None and len(entered) != reported_channel_count:
            logger.warning(
                "Site geometry: not pushing %s override for node %s: %d entries for %d reported channels",
                name,
                node_id,
                len(entered),
                reported_channel_count,
            )
    offsets = applicable_sensor_offsets_override(overrides, reported_channel_count)
    polarity = applicable_sensor_polarity_override(overrides, reported_channel_count)
    applicable: dict[str, Any] = {}
    if offsets is not None:
        applicable["sensor_offsets_m"] = tuple(offsets)
    if polarity is not None:
        applicable["sensor_polarity"] = polarity
    return applicable


def _with_array_overrides(
    node_row: Mapping[str, Any], placement: SiteNodePlacement | None
) -> SiteNodePlacement | None:
    """``placement`` carrying the node's applicable offset, polarity and mount-height overrides.

    A node with array overrides but no placement gets an entry of its own
    (no position, no rotation): Rust keeps its GPS and reported orientation.
    """
    overrides = _node_overrides(node_row)
    reported_offsets = node_row.get("reported_sensor_offsets_m")
    if overrides is None:
        return placement
    array_overrides: dict[str, Any] = {}
    # Placement says nothing about channels, so it needs no reported count.
    mount_height = applicable_mount_height(overrides, node_row.get("node_type"))
    if mount_height is not None:
        array_overrides["mount_height"] = mount_height
    if isinstance(reported_offsets, list):
        array_overrides.update(_applicable_channel_overrides(node_row.get("id"), overrides, len(reported_offsets)))
    if not array_overrides:
        return placement
    if placement is None:
        return SiteNodePlacement(
            position_m=None,
            position_std_m=None,
            placement_source=PLACEMENT_SOURCE_OPERATOR_OVERRIDE,
            body_to_world_quaternion_wxyz=None,
            **array_overrides,
        )
    return dataclasses.replace(placement, **array_overrides)


def _placement_is_finite(placement: SiteNodePlacement) -> bool:
    # Rust rejects a push holding any non-finite number, and at launch that
    # refusal stops the sidecar, so one bad node must not reach the body.
    numbers = [
        *(placement.position_m or ()),
        *(() if placement.position_std_m is None else (placement.position_std_m,)),
        *(placement.body_to_world_quaternion_wxyz or ()),
        *(axis for offset in placement.sensor_offsets_m or () for axis in offset),
    ]
    return all(math.isfinite(value) for value in numbers)


def build_site_geometry_snapshot(
    *,
    node_rows: list[Mapping[str, Any]],
    estimator_states_by_node_id: Mapping[str, Mapping[str, Any]],
    coordinate_frame: LocalCoordinateFrame,
) -> SiteGeometrySnapshot:
    """Snapshot from storage rows (``Storage.list_nodes`` and
    ``Storage.list_node_position_estimator_states``) in the current site frame.

    Nodes with neither an override nor a settled stationary estimate are left
    out: Rust then uses their raw GPS, or keeps them node-local when untrusted.
    An orientation override alone gives an orientation-only entry.
    """
    placements: dict[str, SiteNodePlacement] = {}
    temperature_overrides_c: dict[str, float] = {}
    for node_row in node_rows:
        node_id = str(node_row["id"])
        try:
            overrides = _node_overrides(node_row)
            if overrides is not None and overrides.temperature_c is not None:
                temperature_overrides_c[node_id] = float(overrides.temperature_c)
            placement = _operator_placement(node_row, coordinate_frame)
            if placement is None:
                estimator_row = estimator_states_by_node_id.get(node_id) or {}
                placement = _stationary_estimate_placement(node_row, estimator_row.get("state"), coordinate_frame)
            if placement is None:
                placement = _orientation_only_placement(node_row)
            placement = _with_array_overrides(node_row, placement)
        except ValueError as exc:
            # One malformed stored row must not withhold every other node's
            # geometry; the node simply stays on raw GPS until it is fixed.
            logger.warning("Site geometry: skipping node %s with unusable placement data: %s", node_id, exc)
            continue
        if placement is None:
            continue
        if not _placement_is_finite(placement):
            logger.warning("Site geometry: skipping node %s with a non-finite placement: %s", node_id, placement)
            continue
        placements[node_id] = placement
    return SiteGeometrySnapshot(
        site_frame_id=site_frame_id_for_coordinate_frame(coordinate_frame),
        site_origin=coordinate_frame.origin,
        projection=contract_projection_for(coordinate_frame),
        node_placements=MappingProxyType(placements),
        node_temperature_overrides_c=MappingProxyType(temperature_overrides_c),
    )
