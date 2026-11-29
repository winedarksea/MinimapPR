"""Wave 1 integrator wiring (use-case plan 1I): the hot-file call sites that
connect the package modules (1D pooling scope, 1F time-bound labels, 1G
sibling report windows / sibling cap, 1H reference-mic render) and the
sidecar env handoff. Every flag defaults off, so default runs are unchanged."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import minimappr.core.fusion_node as fusion_node_module
from minimappr.classifiers.base import ClassificationResult
from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.classifiers.score_pooling import (
    DEFAULT_CLASSIFIER_SCORE_POOLING_REQUEST,
    ClassifierScorePoolingRequest,
    current_classifier_score_pooling_request,
)
from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.classification import ClassificationOrchestrator, ClassifiedResult
from minimappr.core.detector_family_settings import python_direct_score_pooling_request
from minimappr.core.fusion_node import FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationEngine
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.reporting_fusion import ReportingFusionPolicy
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.ingest_sidecar_runtime import build_ingest_sidecar_environment
from minimappr.models import GeoPoint
from minimappr.storage.db import Storage

NANOSECONDS_PER_SECOND = 1_000_000_000
REPORTING_WINDOW_SECONDS = 30.0


async def _ignore_live_payload(payload: dict) -> None:
    return None


async def _fusion(tmp_path: Path, **overrides) -> tuple[FusionNode, Storage]:
    settings = Settings(
        db_path=tmp_path / "wave1.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        fusion_worker_count=1,
        **overrides,
    )
    storage = Storage(settings.db_path)
    await storage.initialize()
    fusion = FusionNode(
        settings=settings,
        registry=NodeRegistry(),
        buffer=MultiSensorBuffer(max_duration_seconds=2.0),
        localizer=LocalizationEngine(max_tau_s=0.03),
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=_ignore_live_payload,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    return fusion, storage


# --- 1G: reporting window ----------------------------------------------------


class _NoExistingDetectionStorage:
    async def find_detection_for_reporting_window(self, **_kwargs):
        return None


def test_reporting_policy_uses_an_explicit_sibling_report_window() -> None:
    policy = ReportingFusionPolicy(
        storage=_NoExistingDetectionStorage(), reporting_window_seconds=REPORTING_WINDOW_SECONDS
    )
    event_time_ns = 100 * NANOSECONDS_PER_SECOND + 7
    bucket = asyncio.run(
        policy.decide(
            event_time_ns=event_time_ns,
            source_node_id="node-a",
            label="Robin",
            reporting_modality="localized",
            branch_details={},
        )
    )
    assert (bucket.report_window_start_ns, bucket.report_window_end_ns) == policy.report_window_bounds(event_time_ns)
    clip_bounds = (event_time_ns - NANOSECONDS_PER_SECOND // 2, event_time_ns + 5 * NANOSECONDS_PER_SECOND // 2)
    sibling = asyncio.run(
        policy.decide(
            event_time_ns=event_time_ns,
            source_node_id="node-a",
            label="Robin",
            reporting_modality="localized",
            branch_details={},
            report_window_bounds_ns=clip_bounds,
        )
    )
    assert (sibling.report_window_start_ns, sibling.report_window_end_ns) == clip_bounds


async def test_onset_stage_gets_the_sibling_report_cap_setting(tmp_path: Path) -> None:
    fusion, storage = await _fusion(
        tmp_path, localization_onset_clustering_enabled=True, onset_sibling_report_max_per_analysis_window=2
    )
    try:
        assert fusion._onset_srp_stage.sibling_report_policy_config.max_reported_siblings_per_analysis_window == 2
    finally:
        await storage.close()


def test_sibling_report_cap_must_be_positive() -> None:
    with pytest.raises(ValueError, match="onset_sibling_report_max_per_analysis_window"):
        Settings(onset_sibling_report_max_per_analysis_window=0)


# --- 1D: pooling scope -------------------------------------------------------


def test_python_direct_pooling_request_is_none_unless_clips_or_attribution_are_on() -> None:
    assert python_direct_score_pooling_request(Settings()) is None
    for flags in ({"classifier_event_clip_enabled": True}, {"onset_attribution_enabled": True}):
        request = python_direct_score_pooling_request(Settings(**flags))
        assert request == ClassifierScorePoolingRequest(ClassifierScorePooling.MEAN, include_segment_rows=True)
    per_segment = python_direct_score_pooling_request(
        Settings(onset_attribution_enabled=True, classifier_score_pooling="per_segment")
    )
    assert per_segment.pooling is ClassifierScorePooling.PER_SEGMENT


class _RequestRecordingClassifier:
    def __init__(self) -> None:
        self.requests: list[ClassifierScorePoolingRequest] = []

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        self.requests.append(current_classifier_score_pooling_request())
        return ClassificationResult(label="Robin", confidence=0.9, scores={"Robin": 0.9}, features={})

    def cancel_pending(self) -> None:
        return None


@pytest.mark.parametrize(
    "request_under_test",
    [None, ClassifierScorePoolingRequest(ClassifierScorePooling.PER_SEGMENT, include_segment_rows=True)],
)
def test_orchestrator_classifies_inside_its_pooling_scope(request_under_test) -> None:
    classifier = _RequestRecordingClassifier()
    orchestrator = ClassificationOrchestrator(
        classifier=classifier,
        storage=None,
        taxonomy_provider=None,
        environment_provider=None,
        score_pooling_request=request_under_test,
    )
    asyncio.run(orchestrator.rerun_classifier_on_prepared_signal(np.zeros(160, dtype=np.float32), 16_000))
    expected = request_under_test or DEFAULT_CLASSIFIER_SCORE_POOLING_REQUEST
    assert classifier.requests == [expected]


# --- 1F: time-bound labels before attribution ---------------------------------


async def test_python_direct_relabels_with_the_time_bound_labels_before_attribution(tmp_path: Path, monkeypatch) -> None:
    fusion, storage = await _fusion(tmp_path, localization_onset_clustering_enabled=True, onset_attribution_enabled=True)
    try:
        assert fusion._onset_attributor is not None
        unbound = ClassificationResult(label="Robin", confidence=0.9, scores={}, features={})
        time_bound = ClassificationResult(label="Wren", confidence=0.7, scores={}, features={})
        classified = ClassifiedResult(
            classification=unbound,
            omni_classification=unbound,
            beamformed_classification=None,
            classification_path="beamformed",
            classification_signal=np.zeros(8, dtype=np.float32),
            beamforming_error=None,
            label_category="wildlife",
            iff_category="unknown",
            label_id=None,
        )

        async def fake_classify(host, product, *, default_classification):
            return classified

        def fake_time_bound(classification, context, *, min_secondary_confidence):
            assert classification is unbound
            assert min_secondary_confidence == fusion.settings.detection_min_confidence
            return time_bound

        attributed: list[str] = []

        async def fake_attribute(localized, context, *, event_time_ns):
            attributed.append(localized.classification.label)
            return localized

        monkeypatch.setattr(fusion_node_module, "classify_python_ingest_call", fake_classify)
        monkeypatch.setattr(fusion_node_module, "python_direct_time_bound_classification", fake_time_bound)
        monkeypatch.setattr(fusion._onset_attributor, "attribute", fake_attribute)
        product = SimpleNamespace(
            onset_attribution_context=object(),
            candidate=SimpleNamespace(event_time_ns=5 * NANOSECONDS_PER_SECOND, detector_family_opening=None),
            extra_classification_features={},
            classification_low_priority_survey=False,
            # LocalizedCandidate's field: None = the configured pooling.
            classification_score_pooling_request=None,
        )
        localized = await fusion._classify_and_attribute_localized(product)
        assert attributed == ["Wren"], "attribution sees the time-bound label"
        assert localized.classification is time_bound
    finally:
        await storage.close()


# --- 1H: reference mic --------------------------------------------------------


async def test_band_split_renderer_follows_the_reference_mic_setting(tmp_path: Path) -> None:
    for enabled in (False, True):
        fusion, storage = await _fusion(
            tmp_path / str(enabled), classifier_render_high_band_reference_mic_enabled=enabled
        )
        try:
            assert fusion.beamformer.config.high_band_reference_mic_enabled is enabled
        finally:
            await storage.close()


# --- sidecar env handoff --------------------------------------------------------


def test_sidecar_env_forwards_attribution_and_reference_mic_flags() -> None:
    default_env = build_ingest_sidecar_environment(Settings(), default_classifier_command_json_builder=lambda _: None)
    assert default_env["MINIMAPPR_ONSET_ATTRIBUTION_ENABLED"] == "false"
    assert default_env["MINIMAPPR_CLASSIFIER_RENDER_HIGH_BAND_REFERENCE_MIC_ENABLED"] == "false"
    flagged = build_ingest_sidecar_environment(
        Settings(onset_attribution_enabled=True, classifier_render_high_band_reference_mic_enabled=True),
        default_classifier_command_json_builder=lambda _: None,
    )
    assert flagged["MINIMAPPR_ONSET_ATTRIBUTION_ENABLED"] == "true"
    assert flagged["MINIMAPPR_CLASSIFIER_RENDER_HIGH_BAND_REFERENCE_MIC_ENABLED"] == "true"
