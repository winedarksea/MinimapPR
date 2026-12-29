"""What a bundle recorded about each node's geometry, in the live server's own inputs.

A capture stores the geometry the live solve used and where each part came from
(``calibration/node_placement_record.py``, ``calibration/node_report_record.py``).
This module turns that back into what the live code takes: operator overrides,
a position accuracy, the packet's GPS label and position-fix section. The live
code then applies its own rules to them; none of those rules is repeated here.

- The recorded position, orientation and mic offsets are the effective ones, so
  neither the firmware's baked heading nor an offsets override is replayed.
- Polarity is never replayed: the WAV holds the already inverted channels.
- A bundle without a recorded ``position_source`` says nothing about where its
  positions came from and is replayed as before that key existed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from minimappr.api.binary_ingest_sections import (
    POSITION_FIX_HAS_ALTITUDE_FLAG,
    POSITION_FIX_HAS_FIX_FLAG,
    POSITION_FIX_HAS_HORIZONTAL_ACCURACY_FLAG,
    ReportedPositionFix,
)
from minimappr.api.rust_localization_solve_contract import SensorPositionSource
from minimappr.calibration.node_placement_record import NodeOrientationSource
from minimappr.core.captured_node_report import CaptureIngestPath
from minimappr.core.node_registry import NodeRegistry
from minimappr.models import NodeOrientation, NodeOverrides, Vec3


def recorded_position_source(node: Mapping[str, Any]) -> SensorPositionSource | None:
    source = node.get("position_source")
    return None if source is None else SensorPositionSource(source)


def recorded_position_std_m(node: Mapping[str, Any]) -> float | None:
    std_m = node.get("position_std_m")
    return None if std_m is None else float(std_m)


def recorded_sensor_offsets_m(node: Mapping[str, Any]) -> list[Vec3]:
    """Body-frame offsets the live solves used; the stored row's in bundles that lack them."""
    offsets = node.get("effective_sensor_offsets_m") or node.get("sensor_offsets_m") or []
    return [(float(x), float(y), float(z)) for x, y, z in offsets]


def _recorded_orientation_override(node: Mapping[str, Any]) -> NodeOrientation | None:
    """Any recorded rotation, whoever stated it: a binary upload cannot carry one."""
    recorded = node.get("orientation")
    if not recorded:
        return None
    orientation = NodeOrientation.model_validate(recorded)
    entered = node.get("orientation_source") == NodeOrientationSource.OPERATOR_OVERRIDE.value
    return orientation if entered or orientation != NodeOrientation() else None


def recorded_operator_overrides(node: Mapping[str, Any]) -> NodeOverrides | None:
    """The overrides that put the node back where the live solve had it; None when there are none."""
    pinned = node.get("position_source") == SensorPositionSource.OPERATOR_OVERRIDE.value
    overrides = NodeOverrides(
        position_m=node.get("position_m") if pinned else None,
        position_std_m=recorded_position_std_m(node) if pinned else None,
        orientation=_recorded_orientation_override(node),
        mount_height=node.get("mount_height"),
        temperature_c=node.get("temperature_override_c"),
    )
    return overrides if overrides.model_dump(exclude_none=True) else None


def _live_sidecar_kept_node_local(node: Mapping[str, Any]) -> bool:
    """The sidecar solves an unplaced node alone; Python ingest uses its fallback position."""
    ingest_path = (node.get("audio_processing") or {}).get("ingest_path")
    return (
        node.get("position_source") == SensorPositionSource.FALLBACK_STATIC.value
        and ingest_path == CaptureIngestPath.RUST_SIDECAR.value
    )


async def apply_recorded_position_accuracy(registry: NodeRegistry, nodes: Iterable[Mapping[str, Any]]) -> None:
    """Accuracy of every node whose position is not pinned (a pinned one's is in its override)."""
    for node in nodes:
        std_m = recorded_position_std_m(node)
        if std_m is not None and node.get("position_source") != SensorPositionSource.OPERATOR_OVERRIDE.value:
            await registry.set_node_position_std_m(node["node_id"], std_m)


async def apply_recorded_node_geometry(registry: NodeRegistry, nodes: Iterable[Mapping[str, Any]]) -> None:
    """Give an in-process replay's registry what the live server knew beside the packets."""
    nodes = list(nodes)
    for node in nodes:
        overrides = recorded_operator_overrides(node)
        if overrides is not None:
            await registry.set_overrides(node["node_id"], overrides)
        if _live_sidecar_kept_node_local(node):
            await registry.set_node_unplaced(node["node_id"], True)
    await apply_recorded_position_accuracy(registry, nodes)


def recorded_position_fix_section(node: Mapping[str, Any]) -> ReportedPositionFix | None:
    """The position section a GPS-placed node's upload carries: the position and accuracy the solve used.

    The accuracy already is the larger of the receiver's own and its HDOP
    figure, so it is sent as the receiver's and HDOP is left out.
    """
    position_geo = node.get("position_geo")
    std_m = recorded_position_std_m(node)
    if (
        node.get("position_source") != SensorPositionSource.REPORTED_GPS.value
        or position_geo is None
        or std_m is None
    ):
        return None
    return ReportedPositionFix(
        flags=POSITION_FIX_HAS_FIX_FLAG | POSITION_FIX_HAS_ALTITUDE_FLAG | POSITION_FIX_HAS_HORIZONTAL_ACCURACY_FLAG,
        latitude_deg=float(position_geo["lat"]),
        longitude_deg=float(position_geo["lon"]),
        altitude_msl_m=float(position_geo.get("alt_m") or 0.0),
        hdop=None,
        horizontal_accuracy_m=std_m,
        satellites_used=None,
        gga_fix_quality=None,
        baked_heading_deg=None,
    )
