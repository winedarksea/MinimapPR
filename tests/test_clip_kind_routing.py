"""Plan 3E: the ``continuous_clip`` routing context and clip-kind routing
(``classifiers/clip_kind_routing.py``), in Python direct ingest and the
sidecar classifier helper."""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path

import numpy as np
import pytest

from minimappr.api.classifier_render_clip_contract import ClassifierClipKind
from minimappr.classifiers.base import AudioClassifier
from minimappr.classifiers.clip_kind_routing import (
    CLIP_ROUTING_CONTEXT_FEATURE_KEY,
    ClipKindRoutedClassifier,
    classifier_clip_kind_scope,
    create_clip_kind_routed_classifier,
    current_classifier_clip_kind,
)
from minimappr.classifiers.routing import (
    CONTEXT_CONTINUOUS_CLIP,
    CONTEXT_LOCALIZED_RENDER,
    apply_settings,
    default_routing,
    parse_routing_document,
    routing_to_dict,
)
from minimappr.classifiers.routing_continuous_clip_context import DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT
from minimappr.config import Settings
from minimappr.models import ClassificationResult
from minimappr.sidecar_classifier_helper import classify_helper_request
from minimappr.sidecar_classifier_helper_protocol import parse_classifier_helper_request


class _NamedClassifier(AudioClassifier):
    def __init__(self, label: str) -> None:
        self.label = label
        self.calls = 0
        self.closed = 0

    def classify(self, samples, sample_rate_hz) -> ClassificationResult:
        self.calls += 1
        return ClassificationResult(label=self.label, confidence=0.9, scores={self.label: 0.9}, features={})

    def close(self) -> None:
        self.closed += 1


def _router() -> tuple[ClipKindRoutedClassifier, _NamedClassifier, _NamedClassifier]:
    survey, continuous = _NamedClassifier("Bird"), _NamedClassifier("drone")
    router = ClipKindRoutedClassifier(survey, {ClassifierClipKind.CONTINUOUS: (CONTEXT_CONTINUOUS_CLIP, continuous)})
    return router, survey, continuous


def test_default_routing_ships_a_yamnet_only_continuous_clip_context() -> None:
    routing = default_routing()
    context = routing.contexts[CONTEXT_CONTINUOUS_CLIP]
    assert context.run == ("yamnet",)
    # The drone head rides YAMNet's embeddings there through the shared chain.
    assert [chain.chain_id for chain in routing.chains_for_member("yamnet")] == ["drone_head"]
    assert "birdnet" not in context.run
    assert routing.classifiers["drone_head"].min_winning_frame_count == DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT


def test_continuous_clip_context_and_short_clip_rule_round_trip() -> None:
    document = routing_to_dict(default_routing())
    assert document["contexts"][CONTEXT_CONTINUOUS_CLIP] == {"run": ["yamnet"]}
    assert document["classifiers"]["drone_head"]["min_winning_frame_count"] == DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT
    reparsed = parse_routing_document(copy.deepcopy(document))
    assert routing_to_dict(reparsed) == document


@pytest.mark.parametrize("field_name", ["interval_seconds", "window_seconds", "min_rms"])
def test_continuous_clip_context_rejects_scheduling_fields(field_name: str) -> None:
    document = routing_to_dict(default_routing())
    document["contexts"][CONTEXT_CONTINUOUS_CLIP][field_name] = 1.0
    with pytest.raises(ValueError, match="continuous-source cadence"):
        parse_routing_document(document)


@pytest.mark.parametrize("bad_count", [0, -2, 1.5, True, "2"])
def test_min_winning_frame_count_must_be_a_positive_integer(bad_count) -> None:
    document = routing_to_dict(default_routing())
    document["classifiers"]["drone_head"]["min_winning_frame_count"] = bad_count
    with pytest.raises(ValueError, match="min_winning_frame_count"):
        parse_routing_document(document)


def test_settings_override_the_short_clip_rule_and_absence_keeps_the_spec() -> None:
    class _SettingsWithOverride:
        drone_head_min_winning_frame_count = 3

    assert apply_settings(default_routing(), _SettingsWithOverride()).classifiers["drone_head"].min_winning_frame_count == 3
    plain = apply_settings(default_routing(), object())
    assert plain.classifiers["drone_head"].min_winning_frame_count == DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT


def test_clip_kind_scope_routes_continuous_clips_and_resets() -> None:
    router, survey, continuous = _router()
    samples = np.zeros(16_000, dtype=np.float32)
    assert router.classify(samples, 16_000).label == "Bird"
    with classifier_clip_kind_scope(ClassifierClipKind.CONTINUOUS):
        result = router.classify(samples, 16_000)
    assert result.label == "drone"
    assert result.features[CLIP_ROUTING_CONTEXT_FEATURE_KEY] == CONTEXT_CONTINUOUS_CLIP
    with classifier_clip_kind_scope(ClassifierClipKind.EVENT):
        assert router.classify(samples, 16_000).label == "Bird"
    with classifier_clip_kind_scope(None):
        assert current_classifier_clip_kind() is ClassifierClipKind.SURVEY
    assert (survey.calls, continuous.calls) == (2, 1)
    assert current_classifier_clip_kind() is ClassifierClipKind.SURVEY


def test_clip_kind_scope_reaches_a_worker_thread() -> None:
    router, _survey, continuous = _router()

    async def classify_in_thread() -> ClassificationResult:
        with classifier_clip_kind_scope(ClassifierClipKind.CONTINUOUS):
            return await asyncio.to_thread(router.classify, np.zeros(10, dtype=np.float32), 16_000)

    assert asyncio.run(classify_in_thread()).label == "drone"
    assert continuous.calls == 1


def test_router_closes_each_distinct_classifier_once() -> None:
    survey = _NamedClassifier("Bird")
    shared = ClipKindRoutedClassifier(survey, {ClassifierClipKind.CONTINUOUS: (CONTEXT_CONTINUOUS_CLIP, survey)})
    shared.close()
    assert survey.closed == 1


def _heuristic_routing_document(*, with_continuous_clip: bool) -> dict:
    contexts = {CONTEXT_LOCALIZED_RENDER: {"run": ["heuristic"]}}
    if with_continuous_clip:
        contexts[CONTEXT_CONTINUOUS_CLIP] = {"run": ["heuristic"]}
    return {"version": 1, "classifiers": {"heuristic": {"backend": "heuristic"}}, "contexts": contexts}


def test_factory_shares_member_instances_between_contexts() -> None:
    routing = parse_routing_document(_heuristic_routing_document(with_continuous_clip=True))
    router = create_clip_kind_routed_classifier(Settings(), routing=routing)
    assert router.routed_context_for(ClassifierClipKind.CONTINUOUS) == CONTEXT_CONTINUOUS_CLIP
    continuous_classifier = router._classifiers_by_clip_kind[ClassifierClipKind.CONTINUOUS][1]
    assert continuous_classifier is router.default_classifier


def test_routing_without_a_continuous_clip_context_uses_the_default_context() -> None:
    routing = parse_routing_document(_heuristic_routing_document(with_continuous_clip=False))
    router = create_clip_kind_routed_classifier(Settings(), routing=routing)
    assert router.routed_context_for(ClassifierClipKind.CONTINUOUS) is None
    with classifier_clip_kind_scope(ClassifierClipKind.CONTINUOUS):
        result = router.classify(np.zeros(16_000, dtype=np.float32), 16_000)
    assert CLIP_ROUTING_CONTEXT_FEATURE_KEY not in result.features


def test_helper_routes_a_v2_continuous_request_and_keeps_v1_on_the_survey_context() -> None:
    router, survey, continuous = _router()
    audio = np.zeros(32_000, dtype=np.float32)
    v2_continuous = parse_classifier_helper_request(
        {
            "request_id": 7,
            "sample_rate_hz": 16_000,
            "pcm16le_b64": "",
            "protocol_version": 2,
            "score_pooling": "per_segment",
            "include_segment_rows": True,
            "clip_kind": "continuous",
            "detector_family": "continuous_source",
            "clip_start_ns": 123,
        }
    )
    response = classify_helper_request(router, v2_continuous, audio)
    assert response["label"] == "drone"
    assert response["protocol_version"] == 2
    v1 = parse_classifier_helper_request({"request_id": 8, "sample_rate_hz": 16_000, "pcm16le_b64": ""})
    assert classify_helper_request(router, v1, audio)["label"] == "Bird"
    assert (survey.calls, continuous.calls) == (1, 1)


def test_docs_describe_the_continuous_clip_context() -> None:
    docs = (Path(__file__).resolve().parents[1] / "docs" / "classifier_routing.md").read_text(encoding="utf-8")
    assert "continuous_clip" in docs
    assert "min_winning_frame_count" in docs
