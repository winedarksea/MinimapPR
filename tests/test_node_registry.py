from __future__ import annotations

import pytest

from minimappr.core.node_registry import NodeRegistry
from minimappr.models import NodeSpec, NodeType


@pytest.mark.asyncio
async def test_node_registry_ignores_stale_runtime_updates() -> None:
    registry = NodeRegistry()
    newer_spec = NodeSpec(
        id="node-registry-1",
        node_type=NodeType.POINT,
        position_m=(9.0, 0.0, 0.0),
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
        capabilities=["audio"],
    )
    stale_spec = NodeSpec(
        id="node-registry-1",
        node_type=NodeType.POINT,
        position_m=(0.0, 0.0, 0.0),
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
        capabilities=["audio"],
    )

    runtime_new = await registry.upsert(newer_spec, last_seen_ns=200)
    runtime_stale = await registry.upsert(stale_spec, last_seen_ns=100)

    assert runtime_new.last_seen_ns == 200
    assert runtime_stale.last_seen_ns == 200
    positions = await registry.sensor_positions()
    assert float(positions["node-registry-1:ch0"][0]) == pytest.approx(9.0, abs=1e-9)


@pytest.mark.asyncio
async def test_node_registry_applies_pinned_position_overrides() -> None:
    registry = NodeRegistry()
    await registry.load_overrides(
        {
            "node-registry-override": {
                "position_m": [10.0, 20.0, 30.0],
                "capabilities": ["audio"],
            }
        }
    )
    spec = NodeSpec(
        id="node-registry-override",
        node_type=NodeType.POINT,
        position_m=(0.0, 0.0, 0.0),
        sensor_offsets_m=[(1.0, 0.0, 0.0)],
        capabilities=["audio"],
    )

    runtime = await registry.upsert(spec, last_seen_ns=1)
    positions = await registry.sensor_positions()

    assert runtime.spec.position_m == (10.0, 20.0, 30.0)
    assert positions["node-registry-override:ch0"].tolist() == [11.0, 20.0, 30.0]


@pytest.mark.asyncio
async def test_stored_non_finite_override_is_ignored_without_blocking_other_nodes() -> None:
    registry = NodeRegistry()
    await registry.load_overrides(
        {
            "node-nan-override": {"position_m": [float("nan"), 0.0, 0.0]},
            "node-registry-override": {"position_m": [10.0, 20.0, 30.0]},
        }
    )
    spec = NodeSpec(id="node-registry-override", node_type=NodeType.POINT, position_m=(0.0, 0.0, 0.0))

    runtime = await registry.upsert(spec, last_seen_ns=1)

    assert runtime.spec.position_m == (10.0, 20.0, 30.0)


def test_node_spec_strips_unknown_capabilities_into_metadata() -> None:
    spec = NodeSpec(
        id="node-capabilities",
        node_type=NodeType.POINT,
        position_m=(0.0, 0.0, 0.0),
        capabilities=["gps_optional", "ble_rssi", "bogus"],
    )

    assert [capability.value for capability in spec.capabilities] == ["gps_optional", "ble_rssi"]
    assert spec.metadata["unrecognized_capabilities"] == ["bogus"]


@pytest.mark.asyncio
async def test_sensor_offset_override_reorders_channels_and_ignores_count_mismatch() -> None:
    # A live sweep test found the tetra's channels in the order (1, 0, 3, 2)
    # relative to the reported geometry; the override corrects it without a reflash.
    reported = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    corrected = [reported[1], reported[0], reported[3], reported[2]]
    registry = NodeRegistry()
    await registry.load_overrides(
        {
            "tetra": {"sensor_offsets_m": [list(offset) for offset in corrected]},
            "tetra-wrong-count": {"sensor_offsets_m": [[5.0, 5.0, 5.0]]},
        }
    )

    await registry.upsert(
        NodeSpec(id="tetra", node_type=NodeType.SIRITH_TETRA, position_m=(0.0, 0.0, 0.0), sensor_offsets_m=reported),
        last_seen_ns=1,
    )
    await registry.upsert(
        NodeSpec(
            id="tetra-wrong-count",
            node_type=NodeType.SIRITH_TETRA,
            position_m=(0.0, 0.0, 0.0),
            sensor_offsets_m=reported,
        ),
        last_seen_ns=1,
    )
    positions = await registry.sensor_positions()

    assert positions["tetra:ch0"].tolist() == [0.0, 1.0, 0.0]
    assert positions["tetra:ch2"].tolist() == [0.0, 0.0, 1.0]
    assert positions["tetra-wrong-count:ch0"].tolist() == [1.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_node_registry_prunes_channels_dropped_on_reregistration() -> None:
    registry = NodeRegistry()
    four_channel = NodeSpec(
        id="node-shrinks",
        node_type=NodeType.POINT,
        position_m=(0.0, 0.0, 0.0),
        sensor_offsets_m=[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)],
        capabilities=["audio"],
    )
    two_channel = four_channel.model_copy(update={"sensor_offsets_m": [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)]})

    await registry.upsert(four_channel, last_seen_ns=1)
    await registry.upsert(two_channel, last_seen_ns=2)

    positions = await registry.sensor_positions()
    assert sorted(sensor_id for sensor_id in positions if sensor_id.startswith("node-shrinks:")) == [
        "node-shrinks:ch0",
        "node-shrinks:ch1",
    ]
    descriptors = await registry.sensors_for_node("node-shrinks")
    assert len(descriptors) == 2
