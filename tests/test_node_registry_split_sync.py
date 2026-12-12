"""Split-mode registry sync beyond overrides: API deletes and estimator resets reach the ingest process."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from minimappr.config import Settings
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.ingest import IngestProcessor
from minimappr.core.live_ingest_state import LiveIngestState
from minimappr.core.node_override_storage_sync import NodeOverrideStorageSync
from minimappr.core.node_position_estimator import StationaryKdeState
from minimappr.core.node_registry import NodeRegistry
from minimappr.models import GeoPoint
from minimappr.storage.db import Storage
from minimappr.storage.node_registry_sync_queries import NodeRegistrySyncRow
from tests.node_registry_sync_fixtures import RecordingNodeLifecycle
from tests.tetra_geometry_fixtures import tetra_node_spec

PERSISTED_NODE_ID = "persisted-node"
UNPERSISTED_NODE_ID = "registered-not-yet-persisted"


class _RowSource:
    def __init__(self) -> None:
        self.rows: dict[str, NodeRegistrySyncRow] = {}

    async def list_node_registry_sync_rows(self) -> dict[str, NodeRegistrySyncRow]:
        return dict(self.rows)


async def _registry_with(*node_ids: str) -> NodeRegistry:
    registry = NodeRegistry()
    for index, node_id in enumerate(node_ids):
        await registry.upsert(tetra_node_spec(node_id, position_m=(float(index), 0.0, 1.0)), last_seen_ns=1)
    return registry


def _sync(source: _RowSource, registry: NodeRegistry) -> tuple[NodeOverrideStorageSync, RecordingNodeLifecycle]:
    lifecycle = RecordingNodeLifecycle(registry)
    return (
        NodeOverrideStorageSync(storage=source, registry=registry, node_lifecycle=lifecycle, poll_interval_seconds=1.0),
        lifecycle,
    )


async def _registered_node_ids(registry: NodeRegistry) -> set[str]:
    return {runtime.spec.id for runtime in await registry.list_nodes()}


async def test_a_deleted_row_leaves_the_registry_but_an_unpersisted_node_stays() -> None:
    registry = await _registry_with(PERSISTED_NODE_ID, UNPERSISTED_NODE_ID)
    source = _RowSource()
    source.rows = {PERSISTED_NODE_ID: NodeRegistrySyncRow()}
    sync, lifecycle = _sync(source, registry)
    await sync.sync_once()
    await sync.sync_once()
    assert lifecycle.forgotten_node_ids == []

    source.rows = {}
    await sync.sync_once()

    assert lifecycle.forgotten_node_ids == [PERSISTED_NODE_ID]
    assert await _registered_node_ids(registry) == {UNPERSISTED_NODE_ID}


async def test_the_first_poll_is_a_baseline_and_never_deletes_or_resets() -> None:
    registry = await _registry_with(PERSISTED_NODE_ID)
    source = _RowSource()
    source.rows = {PERSISTED_NODE_ID: NodeRegistrySyncRow(position_estimator_reset_epoch=7)}
    sync, lifecycle = _sync(source, registry)

    await sync.sync_once()

    assert lifecycle.forgotten_node_ids == [] and lifecycle.reset_node_ids == []


async def test_a_bumped_reset_epoch_resets_the_in_memory_estimator_once() -> None:
    registry = await _registry_with(PERSISTED_NODE_ID)
    source = _RowSource()
    source.rows = {PERSISTED_NODE_ID: NodeRegistrySyncRow()}
    sync, lifecycle = _sync(source, registry)
    await sync.sync_once()

    source.rows = {PERSISTED_NODE_ID: NodeRegistrySyncRow(position_estimator_reset_epoch=1)}
    await sync.sync_once()
    await sync.sync_once()

    assert lifecycle.reset_node_ids == [PERSISTED_NODE_ID]


async def test_a_failed_action_is_retried_on_the_next_poll() -> None:
    registry = await _registry_with(PERSISTED_NODE_ID)
    source = _RowSource()
    source.rows = {PERSISTED_NODE_ID: NodeRegistrySyncRow()}
    sync, lifecycle = _sync(source, registry)
    await sync.sync_once()
    source.rows = {PERSISTED_NODE_ID: NodeRegistrySyncRow(position_estimator_reset_epoch=1)}
    calls = {"count": 0}

    async def flaky_reset(node_id: str) -> None:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("database is locked")
        lifecycle.reset_node_ids.append(node_id)

    lifecycle.reset_node_position_estimator = flaky_reset  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        await sync.sync_once()
    await sync.sync_once()

    assert lifecycle.reset_node_ids == [PERSISTED_NODE_ID]


# --- storage: the epoch column and the two checkpoint deletes ---


async def _storage_with_node(tmp_path: Path) -> Storage:
    storage = Storage(tmp_path / "sync.db")
    await storage.initialize()
    await storage.insert_node_registration(tetra_node_spec(PERSISTED_NODE_ID, position_m=(0.0, 0.0, 1.0)))
    await storage.upsert_node_position_estimator_state(PERSISTED_NODE_ID, {"format": "test"})
    return storage


async def test_operator_reset_bumps_the_epoch_and_ingest_discard_does_not(tmp_path: Path) -> None:
    storage = await _storage_with_node(tmp_path)
    try:
        assert (await storage.list_node_registry_sync_rows())[PERSISTED_NODE_ID].position_estimator_reset_epoch == 0

        await storage.discard_node_position_estimator_checkpoint(PERSISTED_NODE_ID)
        assert await storage.list_node_position_estimator_states() == {}
        assert (await storage.list_node_registry_sync_rows())[PERSISTED_NODE_ID].position_estimator_reset_epoch == 0

        await storage.upsert_node_position_estimator_state(PERSISTED_NODE_ID, {"format": "test"})
        await storage.delete_node_position_estimator_state(PERSISTED_NODE_ID)
        assert await storage.list_node_position_estimator_states() == {}
        assert (await storage.list_node_registry_sync_rows())[PERSISTED_NODE_ID].position_estimator_reset_epoch == 1
    finally:
        await storage.close()


async def test_an_ingest_heartbeat_upsert_keeps_the_reset_epoch(tmp_path: Path) -> None:
    """The ingest row upsert must not rewrite the epoch, or every heartbeat would look like a reset."""
    storage = await _storage_with_node(tmp_path)
    try:
        await storage.delete_node_position_estimator_state(PERSISTED_NODE_ID)
        await storage.upsert_node(
            spec=tetra_node_spec(PERSISTED_NODE_ID, position_m=(0.0, 0.0, 1.0)), last_seen_ns=5, position_geo=None
        )
        assert (await storage.list_node_registry_sync_rows())[PERSISTED_NODE_ID].position_estimator_reset_epoch == 1
    finally:
        await storage.close()


async def test_real_storage_delete_and_reset_reach_the_sync(tmp_path: Path) -> None:
    storage = await _storage_with_node(tmp_path)
    try:
        await storage.set_node_overrides(PERSISTED_NODE_ID, {"temperature_c": 18.0})
        registry = await _registry_with(PERSISTED_NODE_ID, UNPERSISTED_NODE_ID)
        lifecycle = RecordingNodeLifecycle(registry)
        sync = NodeOverrideStorageSync(
            storage=storage, registry=registry, node_lifecycle=lifecycle, poll_interval_seconds=1.0
        )
        await sync.sync_once()
        assert (await registry.solve_geometry_snapshot(PERSISTED_NODE_ID)).node_temperature_override_c == {
            PERSISTED_NODE_ID: 18.0
        }

        await storage.delete_node_position_estimator_state(PERSISTED_NODE_ID)
        await sync.sync_once()
        assert lifecycle.reset_node_ids == [PERSISTED_NODE_ID]

        assert await storage.delete_node(PERSISTED_NODE_ID)
        await sync.sync_once()
        assert lifecycle.forgotten_node_ids == [PERSISTED_NODE_ID]
        assert await _registered_node_ids(registry) == {UNPERSISTED_NODE_ID}
        assert (await registry.solve_geometry_snapshot(UNPERSISTED_NODE_ID)).node_temperature_override_c == {}
    finally:
        await storage.close()


# --- ingest-side forget ---


class _DiscardRecordingStorage:
    def __init__(self) -> None:
        self.discarded_node_ids: list[str] = []

    async def discard_node_position_estimator_checkpoint(self, node_id: str) -> None:
        self.discarded_node_ids.append(node_id)


async def test_ingest_forget_clears_the_persisted_row_memo_and_estimator() -> None:
    settings = Settings()
    registry = await _registry_with(PERSISTED_NODE_ID)
    storage = _DiscardRecordingStorage()
    live_state = LiveIngestState()
    processor = IngestProcessor(
        localization_config=settings.localization_config(),
        fusion_config=settings.fusion_config(),
        registry=registry,
        buffer=SimpleNamespace(),
        storage=storage,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=47.62, lon=-122.35, alt_m=40.0)),
        preprocessor_factory=SimpleNamespace(),
        live_ingest_state=live_state,
    )
    spec = tetra_node_spec(PERSISTED_NODE_ID, position_m=(0.0, 0.0, 1.0))
    assert await live_state.should_persist_node_row(spec, now_ns=1)
    assert not await live_state.should_persist_node_row(spec, now_ns=2)
    processor._persisted_node_ids.add(PERSISTED_NODE_ID)
    processor._position_kde[PERSISTED_NODE_ID] = StationaryKdeState()

    await processor.forget_deleted_node(PERSISTED_NODE_ID, [f"{PERSISTED_NODE_ID}:ch0"])

    assert PERSISTED_NODE_ID not in processor._persisted_node_ids
    assert PERSISTED_NODE_ID not in processor._position_kde
    assert storage.discarded_node_ids == [PERSISTED_NODE_ID]
    # The returning node writes a fresh row at once instead of waiting out the liveness interval.
    assert await live_state.should_persist_node_row(spec, now_ns=3)


async def test_a_rolled_back_batch_insert_is_never_seen_so_never_deleted(tmp_path: Path) -> None:
    """The poll waits for an open batch; a node whose first insert rolls back was never persisted."""
    import asyncio

    storage = Storage(tmp_path / "rollback.db")
    await storage.initialize()
    try:
        registry = await _registry_with(UNPERSISTED_NODE_ID)
        lifecycle = RecordingNodeLifecycle(registry)
        sync = NodeOverrideStorageSync(
            storage=storage, registry=registry, node_lifecycle=lifecycle, poll_interval_seconds=1.0
        )
        await sync.sync_once()
        inserted = asyncio.Event()
        release = asyncio.Event()

        async def batch_that_rolls_back() -> None:
            with pytest.raises(RuntimeError):
                async with storage.begin_batch():
                    await storage.upsert_node(
                        spec=tetra_node_spec(UNPERSISTED_NODE_ID, position_m=(0.0, 0.0, 1.0)),
                        last_seen_ns=1,
                        position_geo=None,
                    )
                    inserted.set()
                    await release.wait()
                    raise RuntimeError("frame failed after the node insert")

        batch = asyncio.create_task(batch_that_rolls_back())
        await inserted.wait()
        poll = asyncio.create_task(sync.sync_once())
        await asyncio.sleep(0.05)
        assert not poll.done(), "the poll must wait for the open batch"
        release.set()
        await batch
        await poll
        await sync.sync_once()

        assert lifecycle.forgotten_node_ids == []
        assert await _registered_node_ids(registry) == {UNPERSISTED_NODE_ID}
    finally:
        await storage.close()
