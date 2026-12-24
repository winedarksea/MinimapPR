"""Bundle replay rebuilds each node as it was: its type, and its Placement."""

from __future__ import annotations

import pytest

from minimappr.calibration.node_placement_record import calibration_node_placement_record
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.node_registry import NodeRegistry
from minimappr.models import GeoPoint, NodeType
from minimappr.sim.replay import _node_spec_from_manifest
from tests.planar_mount_scene import PLANAR_OFFSETS_M

SITE_FRAME = LocalCoordinateFrame(origin=GeoPoint(lat=45.0, lon=-93.0, alt_m=250.0), mode="flat")


def _manifest_node(channel_count: int, **fields) -> dict:
    return {
        "node_id": "n",
        "channel_sensor_ids": [f"n:ch{index}" for index in range(channel_count)],
        "position_m": [0.0, 0.0, 1.0],
        "sensor_offsets_m": [[0.01 * index, 0.01 * (index % 2), 0.0] for index in range(channel_count)],
        "orientation": {},
        **fields,
    }


@pytest.mark.parametrize("node_type", list(NodeType))
def test_the_recorded_node_type_is_replayed_whatever_the_channel_count(node_type) -> None:
    assert _node_spec_from_manifest(_manifest_node(5, node_type=node_type.value)).node_type == node_type


@pytest.mark.parametrize(
    ("channel_count", "expected"),
    [(1, NodeType.POINT), (4, NodeType.SIRITH_TETRA), (5, NodeType.ARRAY), (2, NodeType.ARRAY)],
)
@pytest.mark.parametrize("recorded", [{}, {"node_type": None}], ids=["no_key", "null"])
def test_a_bundle_without_a_node_type_still_loads(channel_count, expected, recorded) -> None:
    spec = _node_spec_from_manifest(_manifest_node(channel_count, **recorded))
    assert (spec.node_type, spec.half_space) == (expected, "none")


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [({"mount_height": "elevated"}, "lower"), ({"mount_height": "near_ground"}, "upper"), ({"mount_height": None}, "lower"), ({}, "lower")],
    ids=["elevated", "near_ground", "unset", "older_bundle"],
)
async def test_replay_solves_on_the_recorded_side_else_the_site_default(recorded, expected) -> None:
    registry = NodeRegistry(coordinate_frame=SITE_FRAME)
    await registry.upsert(_node_spec_from_manifest(_manifest_node(5, node_type="sirith_planar", **recorded)), last_seen_ns=1)
    assert await registry.node_half_space("n", "lower") == expected


@pytest.mark.parametrize("overrides", [{}, {"position_m": [1.0, 2.0, 3.0]}], ids=["gps", "pinned"])
@pytest.mark.parametrize(
    ("node_type", "mount_height", "recorded"),
    [
        ("sirith_planar", "elevated", "elevated"),
        ("sirith_planar", None, None),
        # Not used by a tetra's solves, so not claimed by its record.
        ("sirith_tetra", "elevated", None),
    ],
)
def test_the_capture_records_the_placement_the_solves_used(overrides, node_type, mount_height, recorded) -> None:
    if mount_height is not None:
        overrides = {**overrides, "mount_height": mount_height}
    row = {
        "id": "n",
        "node_type": node_type,
        "position_m": [0.0, 0.0, 1.0],
        "orientation": {},
        "overrides": overrides,
        "metadata": {},
        "mobility": "stationary",
        "effective_position_filter": "kde",
        "reported_sensor_offsets_m": [list(offset) for offset in PLANAR_OFFSETS_M],
    }
    assert calibration_node_placement_record(row, None, SITE_FRAME).manifest_fields()["mount_height"] == recorded


def test_an_unknown_node_records_no_placement() -> None:
    assert calibration_node_placement_record(None, None, SITE_FRAME).manifest_fields()["mount_height"] is None
