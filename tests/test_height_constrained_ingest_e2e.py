"""Python direct ingest, three point nodes: with
``localization_height_constrained_enabled`` FusionNode's 2d tier takes the
height-constrained solve and the stored detection publishes its height band
as an assumption; off, the legacy ``localize_2d`` result is unchanged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.fusion_node import EventCandidate, FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.height_constrained_localization import HEIGHT_CONSTRAINED_ALGORITHM, HEIGHT_CONSTRAINED_FEATURE_KEY
from minimappr.core.localization import LocalizationEngine
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.pair_timing_uncertainty import NodeClockEvidence
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import DetectionEvent, GeoPoint, NodeSpec, NodeType, TimeQuality
from minimappr.storage.db import Storage
from tests.helpers import synthesize_cross_node_scene

SAMPLE_RATE_HZ = 16_000
START_TIME_NS = 1_000_000_000
NODES_M = {"pa": (0.0, 0.0, 1.5), "pb": (30.0, 0.0, 1.0), "pc": (12.0, 25.0, 2.0)}
SOURCE_M = (14.0, 9.0, 1.2)
SURVEYED_POSITION_STD_M = 0.05


async def _localized_three_point_nodes(tmp_path: Path, *, enabled: bool):
    settings = Settings(
        db_path=tmp_path / "three_point.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        trigger_rms=0.001,
        trigger_cooldown_seconds=0.0,
        localization_window_seconds=0.25,
        classification_window_seconds=0.25,
        max_sensor_buffer_seconds=2.0,
        min_sensors_for_3d=4,
        min_sensors_for_2d=3,
        fusion_worker_count=1,
        localization_height_constrained_enabled=enabled,
        localization_height_constrained_source_z_min_m=0.0,
        localization_height_constrained_source_z_max_m=3.0,
    )
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(settings.db_path)
    await storage.initialize()
    registry = NodeRegistry()
    buffer = MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds)

    async def _live(payload: dict) -> None:
        del payload

    fusion = FusionNode(
        settings=settings,
        registry=registry,
        buffer=buffer,
        localizer=LocalizationEngine(max_tau_s=0.1),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=_live,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    scene = synthesize_cross_node_scene(
        source_position_m=SOURCE_M, node_origins_m=NODES_M, sample_rate_hz=SAMPLE_RATE_HZ, duration_seconds=0.5
    )
    for node_id, position_m in NODES_M.items():
        await registry.upsert(
            NodeSpec(id=node_id, node_type=NodeType.POINT, position_m=position_m, sensor_offsets_m=[(0.0, 0.0, 0.0)]),
            last_seen_ns=START_TIME_NS,
        )
        await registry.record_node_clock_evidence(node_id, NodeClockEvidence(TimeQuality.GPS_LOCKED.value))
        await registry.set_node_position_std_m(node_id, SURVEYED_POSITION_STD_M)
    for sensor_id, window in scene.sensor_windows.items():
        await buffer.append(
            sensor_id=sensor_id, sample_rate_hz=SAMPLE_RATE_HZ, start_time_ns=START_TIME_NS, samples=window
        )
    window_samples = next(iter(scene.sensor_windows.values())).size
    localized = await fusion._localize_candidate(
        EventCandidate(
            id="evt-three-point",
            source_node_id="pa",
            event_time_ns=START_TIME_NS + int(window_samples / SAMPLE_RATE_HZ / 2 * 1e9),
            sample_rate_hz=SAMPLE_RATE_HZ,
            source_type="raw_sensor",
            time_quality=TimeQuality.GPS_LOCKED,
            source_observation_ids=[],
        )
    )
    return fusion, storage, localized


@pytest.mark.asyncio
async def test_three_point_nodes_store_a_height_constrained_detection_when_enabled(tmp_path: Path) -> None:
    fusion, storage, localized = await _localized_three_point_nodes(tmp_path, enabled=True)
    try:
        assert localized is not None and localized.localization_branch is not None
        branch = localized.localization_branch
        assert branch.localization_method == HEIGHT_CONSTRAINED_ALGORITHM
        assert np.hypot(branch.localization_position_m[0] - SOURCE_M[0], branch.localization_position_m[1] - SOURCE_M[1]) < 1.0
        # The plane is the band's middle, published as an assumption.
        assert branch.localization_position_m[2] == pytest.approx(1.5)
        record = localized.extra_classification_features[HEIGHT_CONSTRAINED_FEATURE_KEY]
        assert record["outcome"] == "horizontal_position"
        assert fusion._metrics.localization_height_constrained_solved_count == 1
        # The stored detection's feature summary carries the record; the model
        # lifts it into typed fields on every read.
        detection = DetectionEvent(
            id="det-1", timestamp_ns=1, position_m=branch.localization_position_m, confidence=0.5, gdop=1.0,
            label="x", label_confidence=0.5, reference_sensor="pa:ch0",
            feature_summary={HEIGHT_CONSTRAINED_FEATURE_KEY: record},
        )
        await storage.insert_detection(detection, snippet_path=None, snippet_expires_ns=None)
        # What GET /api/v1/detections serves (rows round-trip through DetectionEvent).
        stored = (await storage.list_detections(limit=1))[0]
        assert stored["height_assumption"]["reference"] == "site_frame_z"
        assert (stored["height_assumption"]["source_z_min_m"], stored["height_assumption"]["source_z_max_m"]) == (0.0, 3.0)
        assert stored["horizontal_outcome"] == "horizontal_position"
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_three_point_nodes_keep_the_legacy_2d_solve_when_disabled(tmp_path: Path) -> None:
    fusion, storage, localized = await _localized_three_point_nodes(tmp_path, enabled=False)
    try:
        assert localized is not None
        assert HEIGHT_CONSTRAINED_FEATURE_KEY not in localized.extra_classification_features
        if localized.localization_branch is not None:
            assert localized.localization_branch.localization_method != HEIGHT_CONSTRAINED_ALGORITHM
        assert fusion._metrics.localization_height_constrained_solved_count == 0
        assert fusion._metrics.localization_tier_2d_count == 1
    finally:
        await storage.close()
