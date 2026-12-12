"""FusionNode: counted omni-scan drops, per-result localization method, omni
scanner classifier sharing + rebind on site-origin change."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.base import AudioClassifier
from minimappr.classifiers.clip_kind_routing import ClipKindRoutedClassifier
from minimappr.classifiers.composite import CompositeClassifier, CompositeMember
from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.config import Settings
from minimappr.core import omni_scan_classifier_binding
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.fusion_node import FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationEngine
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.omni_scanner import OmniScanResult
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import ClassificationResult, GeoPoint, LocalizationResult, NodeSpec, NodeType
from minimappr.storage.db import Storage

T0_NS = 1_739_950_000_000_000_000
SITE_ORIGIN = GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0)
MOVED_SITE_ORIGIN = GeoPoint(lat=51.5, lon=-0.1, alt_m=10.0)


async def _fusion(tmp_path: Path, **setting_overrides) -> tuple[FusionNode, Storage, NodeRegistry]:
    settings = Settings(
        db_path=tmp_path / "fusion.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        fusion_worker_count=1,
        stt_enabled=False,
        **setting_overrides,
    )
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(settings.db_path)
    await storage.initialize()
    registry = NodeRegistry()
    fusion = FusionNode(
        settings=settings,
        registry=registry,
        buffer=MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=lambda payload: asyncio.sleep(0),
        coordinate_frame=LocalCoordinateFrame(origin=SITE_ORIGIN, mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    return fusion, storage, registry


def _scan(node: NodeSpec) -> OmniScanResult:
    return OmniScanResult(
        node=node,
        sensor_id=f"{node.id}:ch0",
        audio=np.full(1_600, 0.2, dtype=np.float32),
        sample_rate_hz=16_000,
        end_time_ns=T0_NS,
        classification=ClassificationResult(label="drone", confidence=0.5, scores={"drone": 0.5}, features={}),
        rms=0.2,
    )


async def test_omni_scan_results_dropped_before_reporting_are_counted(tmp_path: Path) -> None:
    fusion, storage, _registry = await _fusion(tmp_path)
    unplaced = NodeSpec(
        id="unplaced", node_type=NodeType.POINT, position_geo=SITE_ORIGIN, sensor_offsets_m=[(0.0, 0.0, 0.0)]
    )
    unplaced = unplaced.model_copy(update={"position_m": None})
    unregistered = NodeSpec(
        id="unregistered", node_type=NodeType.POINT, position_m=(1.0, 0.0, 0.0), sensor_offsets_m=[(0.0, 0.0, 0.0)]
    )

    await fusion.ingest_continuous_scan_result(_scan(unplaced))
    await fusion.ingest_continuous_scan_result(_scan(unregistered))

    assert fusion._metrics.omni_scan_dropped_node_position_missing_count == 1
    assert fusion._metrics.omni_scan_dropped_no_sensors_count == 1
    await storage.close()


class _SharedStateLocalizer:
    """Reports whichever algorithm ran last process-wide (the dispatcher's race)."""

    def last_algorithm_name(self) -> str:
        return "music"


async def test_localization_method_comes_from_the_result_not_the_shared_dispatcher(tmp_path: Path) -> None:
    fusion, storage, _registry = await _fusion(tmp_path)
    fusion.localizer = _SharedStateLocalizer()
    window = np.zeros(64, dtype=np.float32)
    result = LocalizationResult(
        position_m=(5.0, 5.0, 1.0),
        confidence=0.9,
        gdop=1.0,
        reference_sensor="s0",
        position_covariance_m2=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        range_observability=1.0,
        range_projection_mode="range_refined",
        attempted_algorithm="srp_phat",
        resolved_algorithm="gcc_phat",
    )

    branch = fusion._build_localization_branch(
        localization=result,
        selected_windows={"s0": window},
        classification_windows={},
        capability_tier="full_3d",
        contributing_centroid_m=np.zeros(3),
    )

    assert branch is not None
    assert branch.localization_method == "gcc_phat"
    assert fusion._metrics.last_localization_algorithm == "gcc_phat"
    assert fusion._metrics.last_attempted_algorithm == "srp_phat"
    await storage.close()


class _RecordingClassifier(AudioClassifier):
    def __init__(self, name: str) -> None:
        self.name = name
        self.closed = False

    def classify(self, samples, sample_rate_hz):
        return ClassificationResult(label=self.name, confidence=0.5, scores={self.name: 0.5}, features={})

    def close(self) -> None:
        self.closed = True


def test_omni_scan_classifier_borrows_runtime_members_and_owns_only_its_own(monkeypatch) -> None:
    shared_birdnet = _RecordingClassifier("birdnet")
    runtime_classifier = ClipKindRoutedClassifier(
        CompositeClassifier(
            [
                CompositeMember(member_id="yamnet", classifier=_RecordingClassifier("yamnet")),
                CompositeMember(member_id="birdnet", classifier=shared_birdnet),
            ]
        )
    )
    built_member_settings: list[tuple[str, float]] = []

    def build_member(spec, settings, chains, routing):
        built_member_settings.append((spec.member_id, settings.site_origin_lat))
        return _RecordingClassifier("t3t4_alarm")

    monkeypatch.setattr("minimappr.classifiers.factory._build_member", build_member)

    omni_classifier = omni_scan_classifier_binding.build_omni_scan_classifier(
        Settings(), runtime_classifier=runtime_classifier, site_origin=MOVED_SITE_ORIGIN
    )

    members = {member.member_id: member.classifier for member in omni_classifier.context_classifier.members}
    assert members["birdnet"] is shared_birdnet  # no second model copy
    assert omni_classifier.borrowed_member_ids == frozenset({"birdnet"})
    # Only the member it had to build itself, from the live origin.
    assert built_member_settings == [("t3t4_alarm", pytest.approx(MOVED_SITE_ORIGIN.lat))]

    omni_classifier.close()
    assert not shared_birdnet.closed
    assert members["t3t4_alarm"].closed


async def test_site_origin_rebind_restarts_the_omni_scanner_with_the_new_origin(
    tmp_path: Path, monkeypatch
) -> None:
    fusion, storage, _registry = await _fusion(tmp_path, omni_scan_enabled=True)
    builds: list[tuple[object, object]] = []

    def fake_build(settings, *, runtime_classifier, site_origin):
        builds.append((runtime_classifier, site_origin))
        return _RecordingClassifier("omni")

    monkeypatch.setattr(omni_scan_classifier_binding, "build_omni_scan_classifier", fake_build)
    await fusion._start_omni_scanner()
    first_scanner = fusion._omni_scanner
    assert first_scanner is not None
    assert builds[-1][1] == SITE_ORIGIN

    new_runtime_classifier = HeuristicClassifier()
    fusion.rebind_runtime_dependencies(
        classifier=new_runtime_classifier,
        coordinate_frame=LocalCoordinateFrame(origin=MOVED_SITE_ORIGIN, mode="flat"),
    )
    await fusion._omni_scanner_rebind_task

    assert fusion._omni_scanner is not None and fusion._omni_scanner is not first_scanner
    assert builds[-1] == (new_runtime_classifier, MOVED_SITE_ORIGIN)
    await fusion._omni_scanner.stop()
    await storage.close()
