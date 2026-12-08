"""The JSON heartbeat path must keep the frame path's baked-heading de-rotation.

Binary frames carry the 0x0080 position_fix section (with the heading the
firmware baked into the offsets); JSON heartbeat descriptors never do. Under an
orientation override, losing the baked heading on each heartbeat would flip the
node between de-rotated and baked geometry.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.fusion_node import FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationEngine
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import GeoPoint
from tests.tetra_geometry_fixtures import (
    TETRA_SENSOR_OFFSETS_M,
    expected_sensor_positions,
    positions_match,
    tetra_node_spec,
)

NODE_ID = "tetra-baked"
NODE_POSITION_M = (1.0, 2.0, 1.0)
BAKED_HEADING_DEG = 90.0
OVERRIDE_YAW_DEG = 30.0


@pytest.mark.asyncio
async def test_a_heartbeat_keeps_the_frame_paths_baked_heading(tmp_path: Path, temp_storage) -> None:
    settings = Settings(db_path=tmp_path / "unused.db", snippet_dir=tmp_path / "snippets", reported_position_fix_enabled=True)
    registry = NodeRegistry()
    fusion = FusionNode(
        settings=settings,
        registry=registry,
        buffer=MultiSensorBuffer(max_duration_seconds=1.0),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=temp_storage,
        live_callback=_ignore_live_event,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=temp_storage),
    )
    await registry.load_overrides({NODE_ID: {"orientation": {"yaw_deg": OVERRIDE_YAW_DEG}}})
    spec = tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M, sensor_offsets_m=TETRA_SENSOR_OFFSETS_M)
    # The binary frame path registers with the section's baked heading.
    await registry.upsert(spec, last_seen_ns=1, baked_heading_deg=BAKED_HEADING_DEG)
    derotated = expected_sensor_positions(
        NODE_ID, NODE_POSITION_M, OVERRIDE_YAW_DEG - BAKED_HEADING_DEG, TETRA_SENSOR_OFFSETS_M
    )
    assert positions_match(await registry.sensor_positions(), derotated)

    await fusion.refresh_live_node(spec, last_seen_ns=2)

    assert positions_match(await registry.sensor_positions(), derotated)
    assert (await registry.list_nodes())[0].last_seen_ns == 2


@pytest.mark.asyncio
async def test_changed_reported_offsets_drop_the_stale_baked_heading() -> None:
    registry = NodeRegistry()
    await registry.load_overrides({NODE_ID: {"orientation": {"yaw_deg": OVERRIDE_YAW_DEG}}})
    await registry.upsert(
        tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M, sensor_offsets_m=TETRA_SENSOR_OFFSETS_M),
        last_seen_ns=1,
        baked_heading_deg=BAKED_HEADING_DEG,
    )
    moved_offsets = [(x * 1.1, y * 1.1, z) for x, y, z in TETRA_SENSOR_OFFSETS_M]

    await registry.upsert(tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M, sensor_offsets_m=moved_offsets), 2)

    assert positions_match(
        await registry.sensor_positions(),
        expected_sensor_positions(NODE_ID, NODE_POSITION_M, OVERRIDE_YAW_DEG, moved_offsets),
    )


async def _ignore_live_event(payload: dict) -> None:
    _ = payload
