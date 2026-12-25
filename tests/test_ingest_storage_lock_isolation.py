"""Frame intake never waits on the storage write lock for routine metadata.

Housekeeping held that lock for over a second while the node buffers 0.93 s, so
every frame that opened a storage batch (all of them) was at risk of being lost.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.ingest import IngestProcessor
from minimappr.core.ingest_metadata_writer import IngestMetadataWriter
from minimappr.core.live_ingest_state import LiveIngestState
from minimappr.core.node_position_estimator import StationaryKdeState
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.preprocessing import NodePreprocessorFactory
from minimappr.models import GeoPoint, IngestFrameRequest, NodeSpec, NodeType
from minimappr.utils.audio import encode_pcm16le_b64

FRAME_ACCEPT_BUDGET_SECONDS = 2.0
SETTLE_SECONDS = 5.0
NODE_ID = "lock-node"
FRAME_SAMPLES = 256
SAMPLE_RATE_HZ = 16_000
FIRST_FRAME_NS = 1_739_810_500_000_000_000
MINUTE_NS = 60_000_000_000


def _request(sequence: int, *, temperature_c: float | None = None, start_time_ns: int | None = None) -> IngestFrameRequest:
    metadata = {} if temperature_c is None else {"environment": {"temperature_c": temperature_c}}
    return IngestFrameRequest(
        node=NodeSpec(
            id=NODE_ID,
            node_type=NodeType.POINT,
            position_m=(float(sequence), 0.0, 0.0),
            sensor_offsets_m=[(0.0, 0.0, 0.0)],
            capabilities=["audio"],
            metadata=metadata,
        ),
        frame={
            "start_time_ns": start_time_ns or FIRST_FRAME_NS + sequence * 16_000_000,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "channels": 1,
            "encoding": "pcm16le",
            "samples_b64": encode_pcm16le_b64(np.zeros((1, FRAME_SAMPLES), dtype=np.float32)),
            "sequence": sequence,
        },
    )


def _processor(storage, *, liveness_interval_s: float = 0.0, **kwargs) -> IngestProcessor:
    """``liveness_interval_s=0``: every frame has a node refresh due."""
    settings = Settings()
    return IngestProcessor(
        localization_config=settings.localization_config(),
        fusion_config=settings.fusion_config(),
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=2.0),
        storage=storage,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        preprocessor_factory=NodePreprocessorFactory(settings),
        live_ingest_state=LiveIngestState(node_liveness_persistence_interval_seconds=liveness_interval_s),
        persist_observations_on_ingest=kwargs.pop("persist_observations_on_ingest", False),
        **kwargs,
    )


async def _ingest(processor: IngestProcessor, storage, request: IngestFrameRequest):
    return await asyncio.wait_for(
        processor.process_frame(request, storage_batch_ctx=storage.begin_batch), timeout=FRAME_ACCEPT_BUDGET_SECONDS
    )


@asynccontextmanager
async def _write_lock_held_by_another_task(storage):
    holding, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        async with storage.begin_batch():
            holding.set()
            await release.wait()

    holder = asyncio.create_task(hold())
    await holding.wait()
    try:
        yield
    finally:
        release.set()
        await holder


async def test_frames_are_accepted_while_another_task_holds_the_write_lock(temp_storage) -> None:
    processor = _processor(temp_storage)
    await _ingest(processor, temp_storage, _request(0))

    async with _write_lock_held_by_another_task(temp_storage):
        tasks_before = len(asyncio.all_tasks())
        for sequence in range(1, 61):
            result = await _ingest(
                processor,
                temp_storage,
                _request(sequence, temperature_c=float(sequence), start_time_ns=FIRST_FRAME_NS + sequence * MINUTE_NS),
            )
            assert result.response.accepted and not result.response.duplicate
        # 60 due refreshes and 60 due environment entries, one writer.
        assert len(asyncio.all_tasks()) - tasks_before <= 1
        # What a reader in this process sees does not wait for the row.
        (live_node,) = await processor._registry.list_nodes()
        assert live_node.spec.position_m[0] == pytest.approx(60.0)

    assert await processor.drain_background_writes(SETTLE_SECONDS)
    (row,) = await temp_storage.list_nodes()
    assert row["position_m"][0] == pytest.approx(60.0)
    # Latest wins: one entry, not a backlog of 60.
    (environment_row,) = await temp_storage.list_environment()
    assert environment_row["temperature_c"] == pytest.approx(60.0)


async def test_frame_with_nothing_to_save_opens_no_storage_batch(temp_storage) -> None:
    processor = _processor(temp_storage, liveness_interval_s=3600.0)
    batches = 0

    @asynccontextmanager
    async def counting_batch():
        nonlocal batches
        batches += 1
        async with temp_storage.begin_batch():
            yield

    for sequence in range(5):
        await processor.process_frame(_request(sequence), storage_batch_ctx=counting_batch)
    assert batches == 1  # the first registration


async def test_first_registration_is_saved_before_the_frame_is_acknowledged(temp_storage) -> None:
    processor = _processor(temp_storage)
    await _ingest(processor, temp_storage, _request(0))
    assert [row["id"] for row in await temp_storage.list_nodes()] == [NODE_ID]


async def test_a_refresh_saved_with_observations_stays_in_their_batch(temp_storage) -> None:
    """The observation rows need the node row; a node deleted meanwhile comes back with them."""
    processor = _processor(temp_storage, persist_observations_on_ingest=True)
    await _ingest(processor, temp_storage, _request(0))
    await temp_storage.delete_node(NODE_ID)
    result = await _ingest(processor, temp_storage, _request(1))
    assert len(result.observation_ids) == 1
    assert [row["id"] for row in await temp_storage.list_nodes()] == [NODE_ID]


class _RecordingStorage:
    def __init__(self) -> None:
        self.node_writes: list[int] = []
        self.failures_left = 0

    @asynccontextmanager
    async def begin_batch(self):
        if self.failures_left:
            self.failures_left -= 1
            raise RuntimeError("database is locked")
        yield

    async def upsert_node(self, *, spec, last_seen_ns, position_geo) -> None:
        self.node_writes.append(last_seen_ns)


def _spec(node_id: str = NODE_ID) -> NodeSpec:
    return NodeSpec(id=node_id, node_type=NodeType.POINT, position_m=(0.0, 0.0, 0.0))


async def test_failed_background_write_is_logged_and_the_writer_keeps_working(caplog) -> None:
    storage = _RecordingStorage()
    storage.failures_left = 1
    writer = IngestMetadataWriter(storage)
    with caplog.at_level(logging.WARNING):
        writer.queue_node_refresh(_spec(), last_seen_ns=1, position_geo=None)
        assert await writer.drain(SETTLE_SECONDS)
    assert "database is locked" in caplog.text and NODE_ID in caplog.text
    assert writer.snapshot()["failed_writes"] == 1

    writer.queue_node_refresh(_spec(), last_seen_ns=2, position_geo=None)
    assert await writer.drain(SETTLE_SECONDS)
    assert storage.node_writes == [2]


async def test_an_older_refresh_never_replaces_a_newer_pending_one() -> None:
    storage = _RecordingStorage()
    writer = IngestMetadataWriter(storage)
    writer.queue_node_refresh(_spec(), last_seen_ns=5, position_geo=None)
    writer.queue_node_refresh(_spec(), last_seen_ns=3, position_geo=None)
    assert await writer.drain(SETTLE_SECONDS)
    assert storage.node_writes == [5]


async def test_deleted_node_is_not_recreated_by_a_waiting_refresh(temp_storage) -> None:
    processor = _processor(temp_storage)
    await _ingest(processor, temp_storage, _request(0))
    async with _write_lock_held_by_another_task(temp_storage):
        await _ingest(processor, temp_storage, _request(1))
        await asyncio.sleep(0)  # the writer is now waiting for the lock
        forget = asyncio.create_task(processor.forget_deleted_node(NODE_ID, [f"{NODE_ID}:0"]))
        await asyncio.sleep(0)
    await forget
    await temp_storage.delete_node(NODE_ID)
    assert await processor.drain_background_writes(SETTLE_SECONDS)
    assert await temp_storage.list_nodes() == []


async def test_drain_gives_up_and_reports_when_storage_stays_blocked(temp_storage, caplog) -> None:
    writer = IngestMetadataWriter(temp_storage)
    async with _write_lock_held_by_another_task(temp_storage):
        writer.queue_node_refresh(_spec(), last_seen_ns=1, position_geo=GeoPoint(lat=1.0, lon=1.0, alt_m=0.0))
        with caplog.at_level(logging.WARNING):
            assert not await writer.drain(0.05)
        assert "1 node" in caplog.text
        assert writer.snapshot()["pending_nodes"] == 0


async def test_position_checkpoints_do_not_pile_up_while_storage_is_blocked() -> None:
    release = asyncio.Event()
    calls = 0

    class _BlockedStorage:
        async def upsert_node_position_estimator_state(self, node_id, state) -> None:
            nonlocal calls
            calls += 1
            await release.wait()

    processor = _processor(_BlockedStorage())
    processor._persisted_node_ids.add(NODE_ID)
    tasks_before = len(asyncio.all_tasks())
    for tick in range(20):
        processor._maybe_checkpoint_kde(NODE_ID, StationaryKdeState(), float(tick), force=True)
    assert len(asyncio.all_tasks()) - tasks_before == 1
    release.set()
    await asyncio.gather(*processor._kde_checkpoint_tasks.values())
    assert calls == 1
    # The next checkpoint is written again.
    processor._maybe_checkpoint_kde(NODE_ID, StationaryKdeState(), 21.0, force=True)
    await asyncio.gather(*processor._kde_checkpoint_tasks.values())
    assert calls == 2
