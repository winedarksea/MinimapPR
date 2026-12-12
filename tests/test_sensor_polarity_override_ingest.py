"""``overrides.sensor_polarity`` flips inverted mics at Python ingest, before
preprocessing and the per-sensor buffers (the sidecar flips at the same point:
``dsp_manifest_buffering.rs``, tested in ``dsp_geometry_config_array_overrides_tests.rs``)."""

from __future__ import annotations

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

TETRA_OFFSETS_M = [(-0.02, -0.01, 0.0), (0.02, -0.01, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.03)]
INVERTED_CHANNEL = 2


async def _noop_live(payload: dict) -> None:
    del payload


@pytest.mark.asyncio
async def test_polarity_override_flips_only_the_overridden_channel(tmp_path: Path) -> None:
    settings = Settings(
        db_path=tmp_path / "fusion.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        trigger_rms=10.0,
        localization_window_seconds=0.04,
        classification_window_seconds=0.0,
        max_sensor_buffer_seconds=2.0,
        fusion_worker_count=1,
        fusion_event_queue_size=8,
    )
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(settings.db_path)
    await storage.initialize()
    registry = NodeRegistry()
    buffer = MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds)
    fusion = FusionNode(
        settings=settings,
        registry=registry,
        buffer=buffer,
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=_noop_live,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    await registry.set_overrides("flipped", {"sensor_polarity": [1, 1, -1, 1]})
    channels_first = np.random.default_rng(5).normal(0.0, 0.2, size=(4, 1024)).astype(np.float32)
    try:
        for node_id in ("plain", "flipped"):
            response = await fusion.ingest(
                IngestFrameRequest(
                    node=NodeSpec(
                        id=node_id,
                        node_type=NodeType.SIRITH_TETRA,
                        position_m=(1.0, 2.0, 3.0),
                        sensor_offsets_m=TETRA_OFFSETS_M,
                        capabilities=["audio"],
                        metadata={},
                    ),
                    frame={
                        "start_time_ns": 1_739_810_000_000_000_000,
                        "sample_rate_hz": 16000,
                        "channels": 4,
                        "encoding": "pcm16le",
                        "samples_b64": encode_pcm16le_b64(channels_first),
                        "sequence": 1,
                        "time_quality": "gps_locked",
                    },
                )
            )
            assert response.accepted is True
        windows = {}
        for node_id in ("plain", "flipped"):
            recent = await buffer.get_recent_window_for_sensors([f"{node_id}:ch{index}" for index in range(4)], 0.05)
            assert recent is not None
            windows[node_id] = recent[0]
        for index in range(4):
            plain = windows["plain"][f"plain:ch{index}"]
            flipped = windows["flipped"][f"flipped:ch{index}"]
            assert np.any(plain != 0.0)
            expected = -plain if index == INVERTED_CHANNEL else plain
            np.testing.assert_allclose(flipped, expected, rtol=0.0, atol=1e-6)
    finally:
        await fusion.stop()
        await storage.close()
