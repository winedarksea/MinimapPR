"""A cancelled ingest request must release its frame reservation, or every
retransmit of that frame waits out the in-flight budget and 503s forever."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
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
from minimappr.models import GeoPoint, IngestFrameRequest, NodeSpec, NodeType
from minimappr.storage.db import Storage
from minimappr.utils.audio import encode_pcm16le_b64


@pytest.mark.parametrize("failure", ["cancelled", "raised"])
async def test_reservation_is_released_when_metadata_await_is_interrupted(tmp_path: Path, failure: str) -> None:
    settings = Settings(
        db_path=tmp_path / "reservation.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        trigger_rms=1.0,
        localization_window_seconds=0.04,
        classification_window_seconds=0.0,
        max_sensor_buffer_seconds=2.0,
        fusion_worker_count=1,
        stt_enabled=False,
    )
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(settings.db_path)
    await storage.initialize()
    fusion = FusionNode(
        settings=settings,
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=lambda payload: asyncio.sleep(0),
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    await fusion.start()
    live_ingest_state = fusion._live_ingest_state
    real_should_persist_node_row = live_ingest_state.should_persist_node_row
    blocked = asyncio.Event()
    calls = 0

    async def interrupted_once(node, *, now_ns):
        nonlocal calls
        calls += 1
        if calls == 1:
            blocked.set()
            if failure == "raised":
                raise RuntimeError("metadata bookkeeping failed")
            await asyncio.Event().wait()  # until cancelled
        return await real_should_persist_node_row(node, now_ns=now_ns)

    live_ingest_state.should_persist_node_row = interrupted_once  # type: ignore[method-assign]
    request = IngestFrameRequest(
        node=NodeSpec(
            id="reservation-node",
            node_type=NodeType.POINT,
            position_m=(0.0, 0.0, 0.0),
            sensor_offsets_m=[(0.0, 0.0, 0.0)],
            capabilities=["audio"],
        ),
        frame={
            "start_time_ns": 1_739_810_500_000_000_000,
            "sample_rate_hz": 16_000,
            "channels": 1,
            "encoding": "pcm16le",
            "samples_b64": encode_pcm16le_b64(np.zeros((1, 1024), dtype=np.float32)),
            "sequence": 1,
        },
    )

    try:
        original = asyncio.create_task(fusion.ingest(request))
        await blocked.wait()
        if failure == "cancelled":
            original.cancel()
            with pytest.raises(asyncio.CancelledError):
                await original
        else:
            with pytest.raises(RuntimeError):
                await original

        # The retransmit is processed at once (not held behind a stranded reservation).
        retransmit = await asyncio.wait_for(fusion.ingest(request), timeout=1.0)
        assert retransmit.accepted is True and not retransmit.duplicate
        assert live_ingest_state.retransmits_waited_on_in_flight_original == 0
    finally:
        await fusion.stop()
        await storage.close()
