"""Plan 1G: onset-SRP products take the detector-family event clip instead of the
shared 30 s survey window, and the sibling report-window policy bounds them."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import minimappr.core.onset_srp_localization_stage as stage_module
from minimappr.config import Settings
from minimappr.core.fusion_stage_carriers import EventCandidate
from minimappr.core.onset_cluster_classifier_clip import (
    CLASSIFIER_CLIP_KIND_FEATURE_KEY,
    ClassifierClipKind,
    OnsetClusterClassifierClipPlan,
    onset_cluster_classifier_clip_plan_from_settings,
)
from minimappr.core.onset_srp_localization_stage import OnsetSrpLocalizationStage
from minimappr.core.onset_srp_types import (
    CLUSTER_STATUS_ACCEPTED,
    LocalizedOnsetCluster,
    OnsetClusteringResult,
)
from minimappr.core.report_window_sibling_cluster_policy import (
    SIBLING_REPORT_WINDOW_FEATURE_KEY,
    SILENT_DROP_REASON_SIBLING_REPORT_CAP,
    ReportWindowSiblingClusterPolicyConfig,
    SiblingClusterCandidate,
    select_reported_sibling_clusters,
    sibling_report_window_bounds_from_features,
)
from minimappr.models import TimeQuality

NS = 1_000_000_000
SAMPLE_RATE_HZ = 16_000
SURVEY_WINDOW_SECONDS = 30.0


def _plan(settings: Settings) -> OnsetClusterClassifierClipPlan:
    return onset_cluster_classifier_clip_plan_from_settings(
        settings, survey_window_seconds=SURVEY_WINDOW_SECONDS, survey_pre_roll_seconds=0.01
    )


# ------------------------------------------------------------------ clip plan
def test_flag_off_keeps_the_legacy_survey_clip_exactly() -> None:
    plan = _plan(Settings())
    assert plan.kind is ClassifierClipKind.SURVEY
    onset_ns, span_end_ns = 100 * NS, 101 * NS
    start_ns, end_ns = plan.window_bounds_ns(onset_ns, span_end_ns)
    legacy_end_ns = min(onset_ns - int(0.01 * NS) + int(SURVEY_WINDOW_SECONDS * NS), span_end_ns)
    assert (start_ns, end_ns) == (legacy_end_ns - int(SURVEY_WINDOW_SECONDS * NS), legacy_end_ns)


def test_flag_off_never_resolves_family_policies() -> None:
    settings = Settings()
    settings.localization_detector_family_policies = {"no_such_family": {}}
    assert _plan(settings).kind is ClassifierClipKind.SURVEY


def test_event_clip_inherits_global_settings_when_family_policy_is_null() -> None:
    plan = _plan(Settings(classifier_event_clip_enabled=True, classifier_event_clip_seconds=4.0,
                          classifier_event_clip_pre_onset_seconds=0.25))
    assert (plan.kind, plan.clip_seconds, plan.pre_onset_seconds) == (ClassifierClipKind.EVENT, 4.0, 0.25)
    start_ns, end_ns = plan.window_bounds_ns(10 * NS, 10 * NS + 1)
    # Not capped at the analysis span end: the caller waits for that audio.
    assert (start_ns, end_ns) == (10 * NS - NS // 4, 10 * NS - NS // 4 + 4 * NS)


def test_family_policy_clip_length_wins_over_global() -> None:
    settings = Settings(
        classifier_event_clip_enabled=True,
        localization_detector_family_policies={
            "broadband": {"classifier_clip_seconds": 2.0, "classifier_clip_pre_onset_seconds": 0.1}
        },
    )
    plan = _plan(settings)
    assert (plan.clip_seconds, plan.pre_onset_seconds) == (2.0, 0.1)


def test_event_clip_lead_must_be_shorter_than_the_clip() -> None:
    with pytest.raises(ValueError):
        OnsetClusterClassifierClipPlan(kind=ClassifierClipKind.EVENT, clip_seconds=1.0, pre_onset_seconds=1.0)


# ------------------------------------------------------------- sibling policy
def test_sibling_selection_prefers_accepted_then_confidence_and_keeps_index_order() -> None:
    candidates = [
        SiblingClusterCandidate(window_cluster_index=0, promoted_tentative=False, confidence=0.2),
        SiblingClusterCandidate(window_cluster_index=1, promoted_tentative=False, confidence=0.9),
        SiblingClusterCandidate(window_cluster_index=2, promoted_tentative=True, confidence=0.99),
        SiblingClusterCandidate(window_cluster_index=3, promoted_tentative=False, confidence=0.5),
    ]
    selection = select_reported_sibling_clusters(
        candidates, ReportWindowSiblingClusterPolicyConfig(max_reported_siblings_per_analysis_window=2)
    )
    assert selection.reported_window_cluster_indices == (1, 3)
    assert selection.withheld_window_cluster_indices == (0, 2)


def test_default_sibling_bound_withholds_nothing_at_default_cluster_count() -> None:
    default_cluster_max_count = Settings().onset_cluster_max_count
    limit = ReportWindowSiblingClusterPolicyConfig().max_reported_siblings_per_analysis_window
    assert limit >= default_cluster_max_count


def test_sibling_policy_config_rejects_zero() -> None:
    with pytest.raises(ValueError):
        ReportWindowSiblingClusterPolicyConfig(max_reported_siblings_per_analysis_window=0)


def test_report_window_bounds_round_trip_through_features() -> None:
    assert sibling_report_window_bounds_from_features({}) is None
    features = {SIBLING_REPORT_WINDOW_FEATURE_KEY: {"start_ns": 5, "end_ns": 9}}
    assert sibling_report_window_bounds_from_features(features) == (5, 9)


# ------------------------------------------------------- stage, fake FusionNode
class _RecordingBuffer:
    def __init__(self) -> None:
        self.ending_at_requests: list[tuple[tuple[str, ...], int, float]] = []
        self.awaited_end_ns: int | None = None

    async def snapshot_state(self, sensor_ids):
        return [{"sensor_id": s, "present": True, "start_time_ns": 0, "end_time_ns": 10**15} for s in sensor_ids]

    async def get_synchronized_window(self, *, sensor_ids, center_time_ns, window_seconds, sample_rate_hz):
        return {sid: np.zeros(int(window_seconds * sample_rate_hz)) for sid in sensor_ids}

    async def get_synchronized_window_ending_at(self, *, sensor_ids, end_time_ns, window_seconds, sample_rate_hz):
        self.ending_at_requests.append((tuple(sensor_ids), end_time_ns, window_seconds))
        return {sid: np.zeros(int(window_seconds * sample_rate_hz)) for sid in sensor_ids}


def _sensor_layout():
    positions, node_ids = {}, {}
    for node, origin in (("node-a", (0.0, 0.0)), ("node-b", (30.0, 0.0)), ("node-c", (0.0, 30.0))):
        for channel in range(4):
            sensor = f"{node}:ch{channel}"
            positions[sensor] = np.array([origin[0] + 0.05 * channel, origin[1], 1.0])
            node_ids[sensor] = node
    return positions, node_ids


def _fake_fusion(settings: Settings, buffer: _RecordingBuffer):
    positions, node_ids = _sensor_layout()
    drops: list[str] = []

    async def sensor_positions():
        return dict(positions)

    async def sensor_node_ids(sensor_ids):
        return {sid: node_ids[sid] for sid in sensor_ids}

    def build_reference(**kwargs):
        return SimpleNamespace(
            candidate=kwargs["candidate"],
            classification_selected_windows=kwargs["classification_windows"],
            extra_classification_features={},
            onset_attribution_context=None,
            localization_branch=None,
        )

    fusion = SimpleNamespace(
        settings=settings,
        buffer=buffer,
        registry=SimpleNamespace(
            sensor_positions=sensor_positions,
            solve_sensor_positions=lambda _source_node_id: sensor_positions(),
            sensor_node_ids=sensor_node_ids,
        ),
        environment_provider=SimpleNamespace(
            get_conditions=lambda _p: SimpleNamespace(
                temperature_c=20.0, humidity_fraction=0.5, pressure_pa=101_325.0,
                wind_speed_mps=0.0, wind_dir_deg=0.0, metadata={},
            )
        ),
        classifier_config=SimpleNamespace(stage_timeout_seconds=30.0),
        localization_config=SimpleNamespace(
            gcc_phat_interp_factor=4,
            localization_far_field_default_range_m=50.0,
            beamformed_classification_min_sensor_count=4,
            classification_window_seconds=SURVEY_WINDOW_SECONDS,
        ),
        _metrics=SimpleNamespace(
            onset_clustering_window_count=0, onset_clustering_accepted_cluster_count=0,
            onset_clustering_tentative_cluster_count=0, onset_clustering_echo_cluster_count=0,
            onset_attribution_promoted_tentative_count=0,
        ),
        _record_silent_drop=lambda *, stage, reason, candidate_id: drops.append(reason),
        _build_reference_sensor_candidate=build_reference,
        _build_localization_branch=lambda **_kwargs: SimpleNamespace(localization_method=None),
    )
    return fusion, drops


def _cluster(onset_sample: int, loudest_node_id: str, confidence: float) -> LocalizedOnsetCluster:
    return LocalizedOnsetCluster(
        position_m=(5.0, 5.0, 1.0), covariance_m2=None, confidence=confidence, gdop=1.0,
        range_projection_mode=None, range_observability=None, residual_rms_seconds=None,
        reference_sensor=f"{loudest_node_id}:ch0", tdoa_s={}, status=CLUSTER_STATUS_ACCEPTED, status_reasons=(),
        onset_samples=(onset_sample,), template_node_ids=(loudest_node_id,), band_min_hz=2000.0,
        band_max_hz=4000.0, weight=1.0, frame_count=3, independent_onset_count=2, refined_by_least_squares=False,
        used_envelope_fraction=0.0, contributing_node_ids=("node-a", "node-b", "node-c"),
        loudest_node_id=loudest_node_id,
    )


SIBLING_ONSET_SAMPLES = (int(0.35 * SAMPLE_RATE_HZ), int(1.1 * SAMPLE_RATE_HZ))


async def _run_stage(monkeypatch, settings: Settings, policy_config=None):
    clusters = (
        _cluster(SIBLING_ONSET_SAMPLES[0], "node-a", 0.4),
        _cluster(SIBLING_ONSET_SAMPLES[1], "node-b", 0.8),
    )
    monkeypatch.setattr(
        stage_module, "localize_onset_clusters", lambda **_kwargs: OnsetClusteringResult(clusters, 2, 3, {})
    )
    buffer = _RecordingBuffer()
    fusion, drops = _fake_fusion(settings, buffer)
    stage = OnsetSrpLocalizationStage(settings.onset_srp_clustering_config(), None, policy_config)
    candidate = EventCandidate(
        id="cand", source_node_id="node-a", event_time_ns=1_000 * NS, sample_rate_hz=SAMPLE_RATE_HZ,
        source_type="audio", time_quality=TimeQuality.GPS_LOCKED, source_observation_ids=[],
    )
    products = await stage.localize_candidate(fusion, candidate)
    span_start_ns = candidate.event_time_ns - int(stage.config.analysis_pre_trigger_seconds * NS)
    return products, buffer, drops, span_start_ns


async def test_survey_siblings_share_one_30_second_clip_with_flag_off(monkeypatch) -> None:
    # Documents the trap the event clip fixes: both siblings get the same window.
    products, buffer, drops, _ = await _run_stage(monkeypatch, Settings())
    assert len(products) == 2 and drops == []
    ends = {end_ns for _, end_ns, _ in buffer.ending_at_requests}
    assert len(ends) == 1
    assert {seconds for _, _, seconds in buffer.ending_at_requests} == {SURVEY_WINDOW_SECONDS}
    for product in products:
        assert product.extra_classification_features[CLASSIFIER_CLIP_KIND_FEATURE_KEY] == "survey"
        assert SIBLING_REPORT_WINDOW_FEATURE_KEY not in product.extra_classification_features


async def test_event_clip_siblings_each_get_their_own_family_length_clip(monkeypatch) -> None:
    settings = Settings(classifier_event_clip_enabled=True)
    all_products, buffer, drops, span_start_ns = await _run_stage(monkeypatch, settings)
    products = [p for p in all_products if not getattr(p, "classification_low_priority_survey", False)]
    assert len(products) == 2 and drops == []
    clip_ns = int(settings.classifier_event_clip_seconds * NS)
    pre_ns = int(settings.classifier_event_clip_pre_onset_seconds * NS)
    for product, (sensors, end_ns, seconds), onset_sample in zip(
        products, buffer.ending_at_requests, SIBLING_ONSET_SAMPLES
    ):
        onset_ns = span_start_ns + int(onset_sample * NS / SAMPLE_RATE_HZ)
        assert seconds == settings.classifier_event_clip_seconds
        assert end_ns == onset_ns - pre_ns + clip_ns
        features = product.extra_classification_features
        assert features[CLASSIFIER_CLIP_KIND_FEATURE_KEY] == "event"
        assert sibling_report_window_bounds_from_features(features) == (onset_ns - pre_ns, end_ns)
    assert buffer.ending_at_requests[0][0][0].startswith("node-a")
    assert buffer.ending_at_requests[1][0][0].startswith("node-b")


async def test_sibling_policy_withholds_the_weaker_sibling_and_records_the_drop(monkeypatch) -> None:
    settings = Settings(classifier_event_clip_enabled=True)
    policy = ReportWindowSiblingClusterPolicyConfig(max_reported_siblings_per_analysis_window=1)
    products, _, drops, _ = await _run_stage(monkeypatch, settings, policy)
    assert drops == [SILENT_DROP_REASON_SIBLING_REPORT_CAP]
    assert [p.candidate.id for p in products] == ["cand:onset0", "cand:survey"]
    # The stronger (node-b) sibling is the one reported.
    assert products[0].classification_selected_windows and all(
        sid.startswith("node-b") for sid in products[0].classification_selected_windows
    )


async def test_sibling_policy_does_not_apply_without_event_clips(monkeypatch) -> None:
    policy = ReportWindowSiblingClusterPolicyConfig(max_reported_siblings_per_analysis_window=1)
    products, _, drops, _ = await _run_stage(monkeypatch, Settings(), policy)
    assert len(products) == 2 and drops == []


async def test_event_clips_keep_one_low_priority_survey_product_per_window(monkeypatch) -> None:
    """Plan 1E: the long render stays as a low-priority survey beside the event clips."""
    settings = Settings(classifier_event_clip_enabled=True)
    products, buffer, drops, span_start_ns = await _run_stage(monkeypatch, settings)
    surveys = [p for p in products if getattr(p, "classification_low_priority_survey", False)]
    assert len(surveys) == 1 and drops == []
    survey = surveys[0]
    assert survey is products[-1]
    assert survey.candidate.id == "cand:survey"
    assert survey.extra_classification_features[CLASSIFIER_CLIP_KIND_FEATURE_KEY] == "survey"
    assert SIBLING_REPORT_WINDOW_FEATURE_KEY not in survey.extra_classification_features
    # Placed at the stronger (node-b) cluster, over the legacy survey clip.
    sensors, _, seconds = buffer.ending_at_requests[-1]
    assert seconds == SURVEY_WINDOW_SECONDS and all(sid.startswith("node-b") for sid in sensors)


async def test_every_analysis_window_keeps_its_survey_product(monkeypatch) -> None:
    settings = Settings(classifier_event_clip_enabled=True)
    first, _, _, _ = await _run_stage(monkeypatch, settings)
    second, _, _, _ = await _run_stage(monkeypatch, settings)
    for products in (first, second):
        assert sum(1 for p in products if getattr(p, "classification_low_priority_survey", False)) == 1
