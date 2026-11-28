"""A sidecar survey render's time-bound labels reach its onset clusters (plan 1F).

Two onset-cluster event solves, then a survey render whose BirdNET segment rows
put one species in each cluster's span. With ``onset_attribution_enabled`` the
render yields one detection per cluster, each at its cluster's solve; with the
flag off it yields today's single detection at the render's own solve.
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import numpy as np

from minimappr.api.rust_dsp_manifests import load_localized_render_manifest_bundle
from minimappr.api.rust_event_localization_manifest import load_event_localization_request
from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.fusion_node import FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationEngine
from minimappr.core.localization_provenance import site_frame_id_for_coordinate_frame
from minimappr.core.localized_render_reporting import CLASSIFIER_CLIP_KIND_FEATURE_KEY
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.sidecar_onset_cluster_attribution import (
    ONSET_CLUSTER_FEATURE_KEY,
    REPORT_WINDOW_DISCRIMINATOR_FEATURE_KEY,
)
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import GeoPoint
from minimappr.storage.db import Storage
from tests.localization_solve_manifest_fixtures import MIXED_SAMPLE_RATE_HZ
from tests.onset_cluster_manifest_fixtures import (
    SURVEY_CLIP_SECONDS,
    onset_cluster_event_manifest,
    onset_cluster_provenance,
    segment_row,
    survey_render_manifest,
)

ROBIN = "American Robin"
WREN = "Carolina Wren"
CLUSTER_A_POSITION_M = (44.0, 37.0, 6.0)
CLUSTER_B_POSITION_M = (20.0, 48.0, 5.0)
RENDER_SOLVE_POSITION_M = (36.0, 30.0, 5.0)
POSITION_TOLERANCE_M = 1.0
TONE_BURST_SECONDS = 0.3
TONE_BURST_HZ = 3000.0


async def _started_fusion(tmp_path: Path, *, attribution_enabled: bool) -> tuple[FusionNode, Storage]:
    settings = Settings(
        db_path=tmp_path / "fanout.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        fusion_worker_count=1,
        fusion_event_queue_size=8,
        localization_single_node_solver="python_cartesian",
        onset_attribution_enabled=attribution_enabled,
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
        live_callback=lambda payload: asyncio.sleep(0, result=None),
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    await fusion.start()
    return fusion, storage


async def _replay(
    tmp_path: Path, *, attribution_enabled: bool, segment_rows, clip_kind=None, chirp_onsets_s=(), metrics_out=None
) -> list[dict]:
    fusion, storage = await _started_fusion(tmp_path, attribution_enabled=attribution_enabled)
    try:
        frame_id = site_frame_id_for_coordinate_frame(fusion.coordinate_frame)
        for solve_id, index, onset_s, position in (
            ("solve-cluster-a", 0, 1.0, CLUSTER_A_POSITION_M),
            ("solve-cluster-b", 1, 4.5, CLUSTER_B_POSITION_M),
        ):
            manifest = onset_cluster_event_manifest(
                frame_id=frame_id,
                source_position_m=position,
                solve_id=solve_id,
                onset_cluster=onset_cluster_provenance(cluster_index=index, onset_offset_seconds=onset_s),
            )
            await fusion.observe_event_localization(load_event_localization_request(manifest))
        render = survey_render_manifest(
            frame_id=frame_id,
            source_position_m=RENDER_SOLVE_POSITION_M,
            label=ROBIN,
            confidence=0.8,
            segment_rows=segment_rows,
            clip_kind=clip_kind,
        )
        if chirp_onsets_s:
            render["raw_render_bytes"] = _noise_with_tone_bursts(chirp_onsets_s)
        await fusion.ingest_localized_render(load_localized_render_manifest_bundle(manifest_payload=render).request)
        if metrics_out is not None:
            metrics_out.append(fusion._metrics)
        return await storage.list_detections(limit=20)
    finally:
        await fusion.stop()
        await storage.close()


def _noise_with_tone_bursts(onsets_s) -> str:
    """Quiet noise with a loud in-band tone burst at each onset, as inline PCM."""
    sample_count = int(SURVEY_CLIP_SECONDS * MIXED_SAMPLE_RATE_HZ)
    audio = np.random.default_rng(3).normal(0.0, 0.01, size=sample_count)
    burst = np.arange(int(TONE_BURST_SECONDS * MIXED_SAMPLE_RATE_HZ))
    for onset_s in onsets_s:
        start = int(onset_s * MIXED_SAMPLE_RATE_HZ)
        audio[start : start + burst.size] += 0.5 * np.sin(2 * np.pi * TONE_BURST_HZ * burst / MIXED_SAMPLE_RATE_HZ)
    pcm = (audio.clip(-1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    return base64.b64encode(pcm).decode("ascii")


def _position(detection: dict) -> np.ndarray:
    position = detection["position_m"]
    if isinstance(position, dict):
        return np.array([position["x"], position["y"], position["z"]])
    return np.asarray(position, dtype=float)


TWO_SPECIES_ROWS = [segment_row(ROBIN, 0.8, 0.0, 3.0), segment_row(WREN, 0.7, 3.0, 6.0)]


async def test_flag_on_render_yields_one_detection_per_cluster_at_its_solve(tmp_path: Path) -> None:
    detections = await _replay(tmp_path, attribution_enabled=True, segment_rows=TWO_SPECIES_ROWS)

    by_label = {detection["label"]: detection for detection in detections}
    assert set(by_label) == {ROBIN, WREN}
    expected = {ROBIN: ("solve-cluster-a", CLUSTER_A_POSITION_M), WREN: ("solve-cluster-b", CLUSTER_B_POSITION_M)}
    for label, (solve_id, position_m) in expected.items():
        features = by_label[label]["feature_summary"]
        assert features[ONSET_CLUSTER_FEATURE_KEY]["solve_id"] == solve_id
        assert features[REPORT_WINDOW_DISCRIMINATOR_FEATURE_KEY] == features[ONSET_CLUSTER_FEATURE_KEY]["cluster_id"]
        assert features[CLASSIFIER_CLIP_KIND_FEATURE_KEY] == "survey"
        assert features["rust_manifest_id"] == "render-survey-1f"
        assert features["onset_attribution"]["tier"] == "single_cluster"
        assert np.linalg.norm(_position(by_label[label]) - np.asarray(position_m)) < POSITION_TOLERANCE_M


async def test_flag_off_render_yields_its_single_detection_at_its_own_solve(tmp_path: Path) -> None:
    detections = await _replay(tmp_path, attribution_enabled=False, segment_rows=TWO_SPECIES_ROWS)

    assert [detection["label"] for detection in detections] == [ROBIN]
    features = detections[0]["feature_summary"]
    assert ONSET_CLUSTER_FEATURE_KEY not in features
    assert features[CLASSIFIER_CLIP_KIND_FEATURE_KEY] == "survey"
    assert np.linalg.norm(_position(detections[0]) - np.asarray(RENDER_SOLVE_POSITION_M)) < POSITION_TOLERANCE_M


async def test_event_clip_binds_to_its_own_solve_even_with_the_flag_on(tmp_path: Path) -> None:
    detections = await _replay(tmp_path, attribution_enabled=True, segment_rows=TWO_SPECIES_ROWS, clip_kind="event")

    assert [detection["label"] for detection in detections] == [ROBIN]
    assert detections[0]["feature_summary"][CLASSIFIER_CLIP_KIND_FEATURE_KEY] == "event"
    assert ONSET_CLUSTER_FEATURE_KEY not in detections[0]["feature_summary"]


async def test_contested_whole_clip_label_runs_loco_through_the_real_attributor(tmp_path: Path) -> None:
    metrics = []
    await _replay(
        tmp_path, attribution_enabled=True, segment_rows=None, chirp_onsets_s=(1.0, 4.5), metrics_out=metrics
    )

    # Each cluster's span (the whole clip) holds the other's audible onset: both
    # are contested, so neither settles as single_cluster; LOCO reruns decide.
    assert metrics[0].onset_attribution_window_count == 2
    assert metrics[0].onset_attribution_single_cluster_count == 0
    assert metrics[0].onset_attribution_loco_rerun_count == 2
