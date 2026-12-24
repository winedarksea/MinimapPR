"""Speech known only by direction, through a real ``FusionNode``: a single array's far-field
solve (``range_asymptotic``, which starts no track) must steer the capture policy.

The solve reaches the server on both paths: from the Rust sidecar (render and event-only
manifests) and from the Python localization worker's product.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from minimappr.api.rust_dsp_manifests import load_localized_render_manifest_bundle
from minimappr.api.rust_event_localization_manifest import load_event_localization_request
from minimappr.classifiers.base import AudioClassifier
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.fusion_node import EventCandidate, FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationEngine
from minimappr.core.localization_provenance import site_frame_id_for_coordinate_frame
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.speech_contracts import TranscriptQuery
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import ClassificationResult, GeoPoint, NodeSpec
from minimappr.storage.db import Storage
from tests.localization_solve_manifest_fixtures import (
    MIXED_SAMPLE_RATE_HZ,
    MIXED_WINDOW_CENTER_TIME_NS,
    PLANAR_BODY_OFFSETS_M,
    PLANAR_NODE_ID,
    PLANAR_NODE_POSITION_M,
    classifier_render_manifest,
    mixed_cluster_solve_localization_payload,
    planar_node_payload,
)
from tests.speech_attribution_test_helpers import propagate_point_source
from tests.speech_pipeline_test_helpers import StubSpeechToTextEngine, make_utterance

NS_PER_SECOND = 1_000_000_000
SENSOR_IDS = tuple(f"{PLANAR_NODE_ID}:ch{index}" for index in range(len(PLANAR_BODY_OFFSETS_M)))
TALKER_DISTANCE_M = 150.0
NORTH, SOUTH = (0.0, 1.0), (0.0, -1.0)
UTTERANCE_START_NS = MIXED_WINDOW_CENTER_TIME_NS - NS_PER_SECOND // 2
RENDER_ONLY_MANIFEST_KEYS = frozenset({"classifier_render", "raw_render_bytes", "derived_handle"})


class _SpeechClassifier(AudioClassifier):
    def classify(self, samples, sample_rate_hz):
        return ClassificationResult(label="speech", confidence=0.9, scores={"speech": 0.9})


def _microphones_m() -> np.ndarray:
    return np.asarray(PLANAR_NODE_POSITION_M) + np.asarray(PLANAR_BODY_OFFSETS_M)


def _talker_m(direction) -> tuple[float, float, float]:
    x, y, z = PLANAR_NODE_POSITION_M
    return (x + TALKER_DISTANCE_M * direction[0], y + TALKER_DISTANCE_M * direction[1], z)


@pytest.fixture
async def fusion(tmp_path: Path, monkeypatch):
    """Zone "restroom" is 5 to 8 m north of the array and deny-listed."""
    monkeypatch.setattr(
        "minimappr.classifiers.speech_to_text_engines.build_speech_to_text_engine_from_config",
        lambda speech_config, *, local_files_only=False: StubSpeechToTextEngine(),
    )
    settings = Settings(
        db_path=tmp_path / "speech_direction.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        stt_enabled=True,
        speech_capture_deny_zone_ids="restroom",
    )
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(settings.db_path)
    await storage.initialize()
    node = FusionNode(
        settings=settings,
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=_SpeechClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=lambda payload: asyncio.sleep(0, result=None),
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    await node.registry.upsert(NodeSpec.model_validate(planar_node_payload()), last_seen_ns=UTTERANCE_START_NS)
    x, y, _ = PLANAR_NODE_POSITION_M
    corners = [node.coordinate_frame.local_to_geo((x + dx, y + dy, 0.0)) for dx, dy in ((-1, 5), (1, 5), (1, 8), (-1, 8))]
    await storage.upsert_zone(
        zone_id="restroom", name="restroom", zone_type="interest_zone",
        polygon_geo=[[corner.lat, corner.lon] for corner in corners], properties={}, created_ns=1,
    )
    yield node
    await storage.close()


async def _hear_talker(fusion: FusionNode, direction) -> None:
    """Two seconds of the talker's voice band around the utterance, on every microphone."""
    source = np.random.default_rng(3).normal(0.0, 1.0, 2 * MIXED_SAMPLE_RATE_HZ)
    channels = propagate_point_source(source, MIXED_SAMPLE_RATE_HZ, _talker_m(direction), _microphones_m())
    channels *= 0.2 / np.max(np.abs(channels))
    for sensor_id, samples in zip(SENSOR_IDS, channels):
        await fusion.buffer.append(
            sensor_id=sensor_id, sample_rate_hz=MIXED_SAMPLE_RATE_HZ,
            start_time_ns=MIXED_WINDOW_CENTER_TIME_NS - NS_PER_SECOND, samples=samples,
        )


def _render_manifest(fusion: FusionNode, direction) -> dict:
    localization = mixed_cluster_solve_localization_payload(
        arrival_order=(PLANAR_NODE_ID,),
        source_position_m=_talker_m(direction),
        frame_id=site_frame_id_for_coordinate_frame(fusion.coordinate_frame),
        reporting_node_id=PLANAR_NODE_ID,
        solve_id="solve-single-array",
    )
    localization["steering_direction"] = [direction[0], direction[1], 0.0]
    return classifier_render_manifest(
        node_payload=planar_node_payload(), localization=localization, toa_ns=MIXED_WINDOW_CENTER_TIME_NS
    )


async def _deliver_rust_render(fusion: FusionNode, direction) -> None:
    request = load_localized_render_manifest_bundle(manifest_payload=_render_manifest(fusion, direction)).request
    await fusion.ingest_localized_render(request)


async def _deliver_rust_event_solve(fusion: FusionNode, direction) -> None:
    manifest = {key: value for key, value in _render_manifest(fusion, direction).items() if key not in RENDER_ONLY_MANIFEST_KEYS}
    manifest |= {"manifest_type": "localization_result", "manifest_id": "event-1"}
    await fusion.observe_event_localization(load_event_localization_request(manifest))


async def _deliver_python_solve(fusion: FusionNode, direction) -> None:
    product = await fusion._localize_candidate(
        EventCandidate(
            id="evt-python", source_node_id=PLANAR_NODE_ID, event_time_ns=MIXED_WINDOW_CENTER_TIME_NS,
            sample_rate_hz=MIXED_SAMPLE_RATE_HZ, source_type="raw_sensor", time_quality="gps_locked", source_observation_ids=[],
        )
    )
    (product,) = product if isinstance(product, list) else [product]
    assert product.localization_branch is not None
    await fusion._localization_seam_collaborators.position_observation_sink.observe_localized_solve(
        localized_product=product, reporting_modality="localized", solve_origin="python_ingest"
    )


DELIVERIES = [
    pytest.param(_deliver_rust_render, id="rust_render"),
    pytest.param(_deliver_rust_event_solve, id="rust_event_only"),
    pytest.param(_deliver_python_solve, id="python_worker"),
]


async def _transcribed_rows(fusion: FusionNode) -> int:
    await fusion.speech_pipeline.process_utterance_rows(
        make_utterance(node_id=PLANAR_NODE_ID, sensor_ids=SENSOR_IDS, start_ns=UTTERANCE_START_NS)
    )
    return len((await fusion.storage.query_transcripts(TranscriptQuery())).rows)


@pytest.mark.parametrize("deliver_solve", DELIVERIES)
async def test_far_talker_towards_a_deny_zone_is_not_recorded(fusion, deliver_solve):
    await _hear_talker(fusion, NORTH)
    await deliver_solve(fusion, NORTH)
    assert fusion._metrics.position_observations_not_tracker_eligible == 1  # bearing only: no track exists
    assert await fusion.tracker.snapshot() == []
    assert await _transcribed_rows(fusion) == 0
    assert fusion.speech_pipeline.counters()["policy_skip_bearing_touches_deny_zone"] == 1


@pytest.mark.parametrize("deliver_solve", DELIVERIES)
async def test_far_talker_away_from_the_deny_zone_is_recorded(fusion, deliver_solve):
    await _hear_talker(fusion, SOUTH)
    await deliver_solve(fusion, SOUTH)
    assert fusion._metrics.position_observations_not_tracker_eligible == 1
    assert await _transcribed_rows(fusion) == 1


async def test_speech_without_any_solve_is_not_recorded_near_a_deny_zone(fusion):
    await _hear_talker(fusion, NORTH)
    assert await _transcribed_rows(fusion) == 0
    assert fusion.speech_pipeline.counters()["policy_skip_unknown_direction_near_deny_zone"] == 1
    fusion.settings.speech_capture_bearing_range_m = 4.0  # the zone starts 5 m away
    assert await _transcribed_rows(fusion) == 1
