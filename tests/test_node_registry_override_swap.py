"""NodeRegistry override swaps: immediate re-derivation and all-or-nothing geometry."""

from __future__ import annotations

import asyncio

import pytest

from minimappr.core.node_registry import NodeRegistry
from tests.tetra_geometry_fixtures import (
    TETRA_SENSOR_OFFSETS_M,
    TETRA_SENSOR_OFFSETS_PRE_FIX_M,
    expected_sensor_positions,
    positions_match,
    tetra_node_spec,
)

NODE_ID = "tetra-under-test"
NODE_POSITION_M = (5.0, -2.0, 1.0)
REPORTED_GEOMETRY = expected_sensor_positions(NODE_ID, NODE_POSITION_M, 0.0, TETRA_SENSOR_OFFSETS_PRE_FIX_M)
FIXED_GEOMETRY = expected_sensor_positions(NODE_ID, NODE_POSITION_M, 104.0, TETRA_SENSOR_OFFSETS_M)
FIXED_OVERRIDES = {
    NODE_ID: {
        "orientation": {"yaw_deg": 104.0},
        "sensor_offsets_m": [list(offset) for offset in TETRA_SENSOR_OFFSETS_M],
    }
}


async def _registered_registry() -> NodeRegistry:
    registry = NodeRegistry()
    await registry.upsert(tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M), last_seen_ns=1)
    return registry


@pytest.mark.asyncio
async def test_override_change_rederives_a_registered_node_without_waiting_for_a_frame() -> None:
    registry = await _registered_registry()
    assert positions_match(await registry.sensor_positions(), REPORTED_GEOMETRY)

    rederived = await registry.load_overrides(FIXED_OVERRIDES)

    assert rederived == [NODE_ID]
    assert positions_match(await registry.sensor_positions(), FIXED_GEOMETRY)
    runtime = (await registry.list_nodes())[0]
    assert runtime.spec.orientation.yaw_deg == 104.0
    assert runtime.last_seen_ns == 1


@pytest.mark.asyncio
async def test_clearing_overrides_restores_the_reported_geometry() -> None:
    registry = await _registered_registry()
    await registry.load_overrides(FIXED_OVERRIDES)

    rederived = await registry.set_overrides(NODE_ID, {})

    assert rederived == [NODE_ID]
    assert positions_match(await registry.sensor_positions(), REPORTED_GEOMETRY)


@pytest.mark.asyncio
async def test_unchanged_overrides_rederive_nothing() -> None:
    registry = await _registered_registry()
    await registry.load_overrides(FIXED_OVERRIDES)

    assert await registry.load_overrides(FIXED_OVERRIDES) == []


@pytest.mark.asyncio
async def test_rederivation_keeps_sync_grade_and_cluster() -> None:
    registry = await _registered_registry()
    await registry.update_node_cluster(NODE_ID, "cluster-a")

    await registry.load_overrides(FIXED_OVERRIDES)

    descriptors = await registry.sensors_for_node(NODE_ID)
    assert {descriptor.cluster_id for descriptor in descriptors} == {"cluster-a"}


@pytest.mark.asyncio
async def test_solve_snapshots_never_mix_old_offsets_with_a_new_yaw() -> None:
    """Snapshots taken while overrides flip must each be wholly old or wholly new geometry."""
    registry = await _registered_registry()
    snapshots: list[dict] = []
    stop = asyncio.Event()

    async def solve_reader() -> None:
        while not stop.is_set():
            snapshots.append(await registry.solve_sensor_positions(NODE_ID))
            await asyncio.sleep(0)

    async def operator_flipping_overrides() -> None:
        for _ in range(50):
            await registry.load_overrides(FIXED_OVERRIDES)
            await asyncio.sleep(0)
            await registry.load_overrides({})
            await asyncio.sleep(0)
        stop.set()

    await asyncio.gather(solve_reader(), solve_reader(), operator_flipping_overrides())

    assert len(snapshots) > 50
    for snapshot in snapshots:
        assert positions_match(snapshot, REPORTED_GEOMETRY) or positions_match(snapshot, FIXED_GEOMETRY)


@pytest.mark.asyncio
async def test_a_frame_upsert_racing_an_override_swap_cannot_restore_the_old_geometry() -> None:
    """The frame's upsert queues for the lock before the swap; the swap must still win."""
    registry = await _registered_registry()
    await registry._lock.acquire()
    frame_upsert = asyncio.create_task(
        registry.upsert(tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M), last_seen_ns=2)
    )
    await asyncio.sleep(0)
    override_swap = asyncio.create_task(registry.load_overrides(FIXED_OVERRIDES))
    await asyncio.sleep(0)
    registry._lock.release()

    await asyncio.gather(frame_upsert, override_swap)

    assert positions_match(await registry.sensor_positions(), FIXED_GEOMETRY)


@pytest.mark.asyncio
async def test_a_swapped_orientation_override_undoes_the_baked_heading_from_the_raw_report() -> None:
    """Firmware-baked offsets are stored raw; the swap de-rotates them and a clear restores them."""
    baked_heading_deg = 90.0
    registry = NodeRegistry()
    await registry.upsert(
        tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M, sensor_offsets_m=TETRA_SENSOR_OFFSETS_M),
        last_seen_ns=1,
        baked_heading_deg=baked_heading_deg,
    )
    baked_geometry = expected_sensor_positions(NODE_ID, NODE_POSITION_M, 0.0, TETRA_SENSOR_OFFSETS_M)
    assert positions_match(await registry.sensor_positions(), baked_geometry)

    await registry.load_overrides({NODE_ID: {"orientation": {"yaw_deg": 30.0}}})
    # Body offsets are the baked ones rotated back by the baked heading; yaw 30 then applies.
    assert positions_match(
        await registry.sensor_positions(),
        expected_sensor_positions(NODE_ID, NODE_POSITION_M, 30.0 - baked_heading_deg, TETRA_SENSOR_OFFSETS_M),
    )

    await registry.load_overrides({})
    assert positions_match(await registry.sensor_positions(), baked_geometry)


@pytest.mark.asyncio
async def test_a_swapped_position_override_places_an_unplaced_node() -> None:
    registry = await _registered_registry()
    other_node_id = "other-node"
    await registry.upsert(tetra_node_spec(other_node_id, position_m=(0.0, 0.0, 0.0)), last_seen_ns=1)
    await registry.set_node_unplaced(NODE_ID, True)
    assert not any(sensor_id.startswith(NODE_ID) for sensor_id in await registry.solve_sensor_positions(other_node_id))

    await registry.load_overrides({NODE_ID: {"position_m": [1.0, 2.0, 0.5]}})

    assert any(sensor_id.startswith(NODE_ID) for sensor_id in await registry.solve_sensor_positions(other_node_id))


@pytest.mark.asyncio
async def test_a_position_override_that_cannot_apply_keeps_the_node_unplaced() -> None:
    """A position_geo override before the site frame exists fails to apply; the node must stay out of solves."""
    registry = await _registered_registry()  # no coordinate frame
    other_node_id = "other-node"
    await registry.upsert(tetra_node_spec(other_node_id, position_m=(0.0, 0.0, 0.0)), last_seen_ns=1)
    await registry.set_node_unplaced(NODE_ID, True)

    rederived = await registry.load_overrides({NODE_ID: {"position_geo": {"lat": 47.6, "lon": -122.3, "alt_m": 0.0}}})

    assert rederived == []
    assert not any(sensor_id.startswith(NODE_ID) for sensor_id in await registry.solve_sensor_positions(other_node_id))


PINNED_POSITION_M = (9.0, 4.0, 1.5)
PINNED_POSITION_STD_M = 0.25
PINNED_OVERRIDES = {NODE_ID: {"position_m": list(PINNED_POSITION_M), "position_std_m": PINNED_POSITION_STD_M}}
PINNED_GEOMETRY = expected_sensor_positions(NODE_ID, PINNED_POSITION_M, 0.0, TETRA_SENSOR_OFFSETS_PRE_FIX_M)


@pytest.mark.asyncio
async def test_solve_geometry_snapshot_pairs_positions_with_their_own_accuracy() -> None:
    """A pinned position always comes with its stated 1σ, never the other geometry's."""
    registry = await _registered_registry()
    snapshots = []
    stop = asyncio.Event()

    async def solve_reader() -> None:
        while not stop.is_set():
            snapshots.append(await registry.solve_geometry_snapshot(NODE_ID))
            await asyncio.sleep(0)

    async def operator_flipping_overrides() -> None:
        for _ in range(50):
            await registry.load_overrides(PINNED_OVERRIDES)
            await asyncio.sleep(0)
            await registry.load_overrides({})
            await asyncio.sleep(0)
        stop.set()

    await asyncio.gather(solve_reader(), solve_reader(), operator_flipping_overrides())

    assert len(snapshots) > 50
    for snapshot in snapshots:
        if positions_match(snapshot.sensor_positions, PINNED_GEOMETRY):
            assert set(snapshot.sensor_position_std_m.values()) == {PINNED_POSITION_STD_M}
            assert snapshot.node_position_std_m[NODE_ID] == PINNED_POSITION_STD_M
        else:
            assert positions_match(snapshot.sensor_positions, REPORTED_GEOMETRY)
            assert snapshot.sensor_position_std_m == {}
            assert NODE_ID not in snapshot.node_position_std_m


@pytest.mark.asyncio
async def test_snapshot_carries_temperature_overrides_and_matches_the_single_reads() -> None:
    registry = await _registered_registry()
    await registry.load_overrides({NODE_ID: {"temperature_c": 21.5, "position_std_m": 0.1}})

    snapshot = await registry.solve_geometry_snapshot(NODE_ID)

    assert snapshot.node_temperature_override_c == {NODE_ID: 21.5}
    assert snapshot.sensor_position_std_m == await registry.sensor_position_std_m()
    assert positions_match(snapshot.sensor_positions, await registry.solve_sensor_positions(NODE_ID))
    assert set(snapshot.sensor_node_ids.values()) == {NODE_ID}


@pytest.mark.asyncio
async def test_delete_node_drops_its_overrides_and_position_std() -> None:
    registry = await _registered_registry()
    await registry.load_overrides(PINNED_OVERRIDES)
    await registry.set_node_position_std_m(NODE_ID, 3.0)

    await registry.delete_node(NODE_ID)
    await registry.upsert(tetra_node_spec(NODE_ID, position_m=NODE_POSITION_M), last_seen_ns=2)

    assert positions_match(await registry.sensor_positions(), REPORTED_GEOMETRY)
    assert await registry.node_position_std_m(NODE_ID) is None
