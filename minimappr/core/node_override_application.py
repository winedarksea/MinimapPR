"""Apply operator node overrides to a node's reported spec (pure, no I/O)."""

from __future__ import annotations

import logging

from collections.abc import Mapping
from typing import Any

import numpy as np

from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.planar_half_space import HALF_SPACE_BY_MOUNT_HEIGHT, applicable_mount_height
from minimappr.core.reported_position_fix import derotate_sensor_offsets_by_baked_heading
from minimappr.models import NodeOrientation, NodeOverrides, NodeSpec, Vec3

logger = logging.getLogger(__name__)

# Accuracy assumed for an operator-entered position with no stated accuracy: a
# tape- or laser-measured placement is good to about a decimetre. Operators
# with a survey-grade or phone-GPS placement enter position_std_m explicitly.
DEFAULT_OPERATOR_PLACEMENT_POSITION_STD_M = 0.1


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


def applicable_sensor_offsets_override(
    override: NodeOverrides | None, reported_channel_count: int
) -> list[Vec3] | None:
    """The operator's body-frame offsets when they cover every reported channel, else None.

    One rule for both ingest paths: the registry's effective spec and the
    sidecar geometry push (``sidecar_site_geometry``).
    """
    if override is None or override.sensor_offsets_m is None:
        return None
    if len(override.sensor_offsets_m) != reported_channel_count:
        return None
    return [(float(x), float(y), float(z)) for x, y, z in override.sensor_offsets_m]


def applicable_sensor_polarity_override(
    override: NodeOverrides | None, reported_channel_count: int
) -> tuple[int, ...] | None:
    """Per-channel signs when the override inverts at least one channel and
    covers every reported channel; None otherwise.

    An all-+1 override is a no-op and reads as absent, so it never changes
    the audio or the sidecar push.
    """
    if override is None or override.sensor_polarity is None:
        return None
    if len(override.sensor_polarity) != reported_channel_count or all(sign == 1 for sign in override.sensor_polarity):
        return None
    return tuple(int(sign) for sign in override.sensor_polarity)


_warned_polarity_count_mismatch: set[tuple[str, int, int]] = set()


def sensor_polarity_signs_for_frame(
    node_id: str, override: NodeOverrides | None, channel_count: int
) -> np.ndarray | None:
    """Float32 per-channel signs to multiply a channels-first frame by, or None.

    A count mismatch (firmware changed its channel count under a stored
    override) leaves the audio untouched, with one warning per shape.
    """
    signs = applicable_sensor_polarity_override(override, channel_count)
    if signs is None:
        if override is not None and override.sensor_polarity is not None:
            key = (node_id, len(override.sensor_polarity), channel_count)
            if len(override.sensor_polarity) != channel_count and key not in _warned_polarity_count_mismatch:
                _warned_polarity_count_mismatch.add(key)
                logger.warning(
                    "Ignoring sensor_polarity override for node %s: %d signs for %d channels",
                    node_id,
                    len(override.sensor_polarity),
                    channel_count,
                )
        return None
    return np.asarray(signs, dtype=np.float32)


def effective_node_spec(
    reported_spec: NodeSpec,
    override: NodeOverrides | None,
    coordinate_frame: LocalCoordinateFrame | None,
    baked_heading_deg: float | None = None,
) -> NodeSpec:
    """The spec the solver uses: the reported spec with every operator override applied.

    ``baked_heading_deg`` is the heading the firmware already rotated its reported
    offsets by (0x0080 position_fix section). Under an orientation override the
    offsets are de-rotated first so the heading is not applied twice. It is done
    here, not at ingest, so an override swap re-derives from the raw report.
    """
    if override is None:
        return reported_spec
    update: dict[str, object] = {}
    applicable_offsets = applicable_sensor_offsets_override(override, len(reported_spec.sensor_offsets_m))
    offsets_override_applies = applicable_offsets is not None
    if override.orientation is not None and baked_heading_deg is not None and not offsets_override_applies:
        update["sensor_offsets_m"] = derotate_sensor_offsets_by_baked_heading(
            reported_spec.sensor_offsets_m, baked_heading_deg
        )
    override_position_m = operator_override_position_m(override, coordinate_frame)
    if override_position_m is not None:
        update["position_m"] = override_position_m
    if override.position_geo is not None:
        update["position_geo"] = override.position_geo
    if override.orientation is not None:
        update["orientation"] = override.orientation
    if override.sensor_offsets_m is not None:
        if applicable_offsets is not None:
            update["sensor_offsets_m"] = applicable_offsets
        else:
            logger.warning(
                "Ignoring sensor_offsets_m override for node %s: %d offsets for %d reported channels",
                reported_spec.id,
                len(override.sensor_offsets_m),
                len(reported_spec.sensor_offsets_m),
            )
    mount_height = applicable_mount_height(override, reported_spec.node_type)
    if mount_height is not None:
        update["half_space"] = HALF_SPACE_BY_MOUNT_HEIGHT[mount_height]
    if override.mobility is not None:
        update["mobility"] = override.mobility
    if override.capabilities is not None:
        update["capabilities"] = override.capabilities
    return reported_spec.model_copy(update=update) if update else reported_spec


def merged_orientation_override(
    stored_override: Mapping[str, Any] | None,
    reported_orientation: Mapping[str, Any] | None,
    patched_fields: Mapping[str, Any],
) -> dict[str, float]:
    """A complete orientation override from a PATCH that may set only some angles.

    Angles the PATCH leaves out keep the stored override's value, else the
    node's reported value: a yaw-only re-fit must not zero a pitch/roll override.
    """
    base = stored_override if stored_override else (reported_orientation or {})
    merged = {**NodeOrientation.model_validate(base).model_dump(), **patched_fields}
    return NodeOrientation.model_validate(merged).model_dump()
