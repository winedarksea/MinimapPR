"""Score pooling, BirdNET segment rows, composite multi-label output and the
helper's protocol v2 answers (plan package 1D). Model-free: classifiers are
fakes or ``__new__``-built; the real-YAMNet impulse case lives in
``test_yamnet_impulse_max_pooling.py``."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.base import AudioClassifier
from minimappr.classifiers.birdnet import BirdNETClassifier, _BatchRequest
from minimappr.classifiers.birdnet_segment_rows import birdnet_segment_rows
from minimappr.classifiers.composite import CompositeClassifier, CompositeMember
from minimappr.classifiers.composite_timed_labels import timed_labels_from_segment_rows
from minimappr.classifiers.score_pooling import (
    ClassifierScorePoolingRequest,
    classifier_score_pooling_scope,
    current_classifier_score_pooling_request,
    frame_segment_rows,
    pool_frame_scores,
    segment_rows_to_wire,
)
from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.models import ClassificationResult
from minimappr.sidecar_classifier_helper import classify_helper_request
from minimappr.sidecar_classifier_helper_protocol import (
    negotiate_classifier_helper_response,
    parse_classifier_helper_request,
)

FIXTURE = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "classifier_helper_protocol_cases.json").read_text()
)
BASE_REQUEST = FIXTURE["base_request"]

# Three frames, three classes: class 2 fires in one frame only (an impulse).
IMPULSE_FRAME_SCORES = np.array(
    [
        [0.30, 0.10, 0.00],
        [0.30, 0.10, 0.90],
        [0.30, 0.10, 0.00],
    ]
)
CLASS_NAMES = ["Wind", "Speech", "Gunshot, gunfire"]


def test_mean_dilutes_an_impulse_and_max_over_frames_keeps_it() -> None:
    mean_scores = pool_frame_scores(IMPULSE_FRAME_SCORES, ClassifierScorePooling.MEAN)
    max_scores = pool_frame_scores(IMPULSE_FRAME_SCORES, ClassifierScorePooling.MAX_OVER_FRAMES)
    assert int(np.argmax(mean_scores)) == 0
    assert int(np.argmax(max_scores)) == 2
    assert max_scores[2] == pytest.approx(0.90)
    # Per-segment keeps the default aggregate; its detail is the rows.
    np.testing.assert_allclose(pool_frame_scores(IMPULSE_FRAME_SCORES, ClassifierScorePooling.PER_SEGMENT), mean_scores)


def test_default_mean_is_bit_identical_to_the_pre_pooling_float32_mean() -> None:
    frame_scores = np.random.default_rng(7).random((61, 521), dtype=np.float32)
    pooled = pool_frame_scores(frame_scores, ClassifierScorePooling.MEAN)
    assert pooled.dtype == np.float32
    np.testing.assert_array_equal(pooled, np.mean(frame_scores, axis=0))


def test_pooling_rejects_an_empty_matrix() -> None:
    with pytest.raises(ValueError, match="frames, classes"):
        pool_frame_scores(np.zeros((0, 3)), ClassifierScorePooling.MEAN)


def test_frame_rows_are_timed_clamped_and_abstain_under_threshold() -> None:
    rows = frame_segment_rows(
        IMPULSE_FRAME_SCORES,
        class_names=CLASS_NAMES,
        frame_hop_seconds=0.48,
        frame_window_seconds=0.96,
        clip_duration_seconds=1.5,
        min_confidence=0.5,
        top_k=2,
    )
    assert [(row.start_seconds, row.end_seconds) for row in rows] == [(0.0, 0.96), (0.48, 1.44), (0.96, 1.5)]
    assert [row.label for row in rows] == [None, "Gunshot, gunfire", None]
    assert rows[1].confidence == pytest.approx(0.90)
    assert rows[0].confidence is None
    # Abstaining rows still carry what nearly fired.
    assert rows[0].scores == {"Wind": 0.30, "Speech": 0.10}


def test_scope_defaults_to_mean_without_rows_and_reaches_worker_threads() -> None:
    assert current_classifier_score_pooling_request() == ClassifierScorePoolingRequest()
    requested = ClassifierScorePoolingRequest(ClassifierScorePooling.MAX_OVER_FRAMES, include_segment_rows=True)

    async def read_in_worker_thread() -> ClassifierScorePoolingRequest:
        with classifier_score_pooling_scope(requested):
            return await asyncio.to_thread(current_classifier_score_pooling_request)

    assert asyncio.run(read_in_worker_thread()) == requested
    assert current_classifier_score_pooling_request() == ClassifierScorePoolingRequest()
    assert ClassifierScorePoolingRequest(ClassifierScorePooling.PER_SEGMENT).segment_rows_requested


BIRDNET_ROWS = [
    {"input": 0, "start_time": 3.0, "end_time": 6.0, "species_name": "Poecile atricapillus_Black-capped Chickadee", "confidence": 0.7},
    {"input": 0, "start_time": 0.0, "end_time": 3.0, "species_name": "Turdus migratorius_American Robin", "confidence": 0.9},
    {"input": 0, "start_time": 0.0, "end_time": 3.0, "species_name": "Cardinalis cardinalis_Northern Cardinal", "confidence": 0.2},
    {"input": 0, "start_time": 3.0, "end_time": 6.0, "species_name": "Turdus migratorius_American Robin", "confidence": 0.3},
]


def _common_name(species: str) -> str:
    return species.split("_", 1)[1].lower()


def test_birdnet_segment_rows_group_by_segment_in_time_order() -> None:
    rows = birdnet_segment_rows(BIRDNET_ROWS, display_label_for_species=_common_name, top_k=5)
    assert segment_rows_to_wire(rows) == [
        {"start_seconds": 0.0, "end_seconds": 3.0, "label": "american robin", "confidence": 0.9,
         "scores": {"american robin": 0.9, "northern cardinal": 0.2}},
        {"start_seconds": 3.0, "end_seconds": 6.0, "label": "black-capped chickadee", "confidence": 0.7,
         "scores": {"black-capped chickadee": 0.7, "american robin": 0.3}},
    ]


class _FakeDirectBirdNET:
    def predict_rows_and_coyote_score(self, audio: np.ndarray) -> tuple[list[dict], None]:
        return list(BIRDNET_ROWS), None


def _direct_birdnet() -> BirdNETClassifier:
    classifier = BirdNETClassifier.__new__(BirdNETClassifier)
    classifier._closed = False
    classifier._direct = _FakeDirectBirdNET()
    return classifier


def test_birdnet_default_result_is_unchanged_and_scope_adds_timed_rows() -> None:
    classifier = _direct_birdnet()
    audio = np.zeros(48_000, dtype=np.float32)
    default_result = classifier.classify(audio, 48_000)
    assert default_result.features == {
        "model": "birdnet_v2m4",
        "raw_species": "Turdus migratorius_American Robin",
    }
    with classifier_score_pooling_scope(ClassifierScorePoolingRequest(ClassifierScorePooling.PER_SEGMENT)):
        segmented = classifier.classify(audio, 48_000)
    assert (segmented.label, segmented.confidence, segmented.scores) == (
        default_result.label,
        default_result.confidence,
        default_result.scores,
    )
    assert segmented.features["score_pooling_applied"] == "per_segment"
    assert [row["label"] for row in segmented.features["segment_rows"]] == ["american robin", "black-capped chickadee"]
    # The aggregate is a max over segments; that is what max pooling reports.
    with classifier_score_pooling_scope(ClassifierScorePoolingRequest(ClassifierScorePooling.MAX_OVER_FRAMES)):
        maxed = classifier.classify(audio, 48_000)
    assert maxed.features["score_pooling_applied"] == "max_over_frames"
    assert "segment_rows" not in maxed.features


def test_birdnet_batch_request_captures_the_callers_scope() -> None:
    requested = ClassifierScorePoolingRequest(ClassifierScorePooling.PER_SEGMENT)
    with classifier_score_pooling_scope(requested):
        captured = current_classifier_score_pooling_request()
    request = _BatchRequest(np.zeros(4, dtype=np.float32), captured)
    assert request.pooling_request == requested
    result = BirdNETClassifier.__new__(BirdNETClassifier)._build_result(BIRDNET_ROWS, request.pooling_request)
    assert len(result.features["segment_rows"]) == 2


class _ScopedFakeMember(AudioClassifier):
    """Emits fixed top-1 output; adds rows and pooling only inside a scope,
    the way YAMNet / BirdNET do."""

    def __init__(self, label: str, confidence: float, model: str, rows: list[dict]) -> None:
        self._label, self._confidence, self._model, self._rows = label, confidence, model, rows

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        request = current_classifier_score_pooling_request()
        features: dict = {"model": self._model}
        if request != ClassifierScorePoolingRequest():
            features["score_pooling_applied"] = request.pooling.value
        if request.segment_rows_requested:
            features["segment_rows"] = self._rows
        return ClassificationResult(
            label=self._label, confidence=self._confidence, scores={self._label: self._confidence}, features=features
        )


def _row(start: float, end: float, label: str | None, confidence: float | None) -> dict:
    return {
        "start_seconds": start,
        "end_seconds": end,
        "label": label,
        "confidence": confidence,
        "scores": {} if label is None else {label: confidence},
    }


def _chorus_composite() -> CompositeClassifier:
    yamnet_rows = [_row(0.0, 0.96, "Bird", 0.6), _row(0.48, 1.44, "Bird", 0.7), _row(0.96, 1.92, None, None)]
    birdnet_rows = [_row(0.0, 3.0, "american robin", 0.9), _row(3.0, 6.0, "black-capped chickadee", 0.7)]
    return CompositeClassifier(
        [
            CompositeMember("yamnet", _ScopedFakeMember("Bird", 0.7, "yamnet", yamnet_rows)),
            CompositeMember("birdnet", _ScopedFakeMember("american robin", 0.9, "birdnet_v2m4", birdnet_rows)),
        ]
    )


def test_composite_keeps_top1_identical_and_adds_timed_multi_label_output() -> None:
    composite = _chorus_composite()
    audio = np.zeros(16, dtype=np.float32)
    default_result = composite.classify(audio, 16_000)
    assert "segment_rows" not in default_result.features
    assert "timed_labels" not in default_result.features
    assert "score_pooling_applied" not in default_result.features

    with classifier_score_pooling_scope(ClassifierScorePoolingRequest(ClassifierScorePooling.PER_SEGMENT)):
        result = composite.classify(audio, 16_000)
    assert (result.label, result.confidence, result.scores) == (
        default_result.label,
        default_result.confidence,
        default_result.scores,
    )
    assert result.features["score_pooling_applied"] == "per_segment"
    assert result.features["timed_labels"] == [
        {"member_id": "birdnet", "label": "american robin", "confidence": 0.9,
         "start_seconds": 0.0, "end_seconds": 3.0, "segment_count": 1},
        {"member_id": "yamnet", "label": "Bird", "confidence": 0.7,
         "start_seconds": 0.0, "end_seconds": 1.44, "segment_count": 2},
        {"member_id": "birdnet", "label": "black-capped chickadee", "confidence": 0.7,
         "start_seconds": 3.0, "end_seconds": 6.0, "segment_count": 1},
    ]
    rows = result.features["segment_rows"]
    assert [(row["member_id"], row["start_seconds"]) for row in rows] == [
        ("yamnet", 0.0), ("birdnet", 0.0), ("yamnet", 0.48), ("yamnet", 0.96), ("birdnet", 3.0)
    ]
    # Non-primary member scores are namespaced like the composite's scores.
    assert rows[1]["scores"] == {"birdnet:american robin": 0.9}
    assert "birdnet:segment_rows" not in result.features


def test_timed_labels_split_a_label_that_stops_and_restarts() -> None:
    rows = [
        {"member_id": "yamnet", **_row(0.0, 0.96, "Bird", 0.5)},
        {"member_id": "yamnet", **_row(2.0, 2.96, "Bird", 0.8)},
    ]
    runs = timed_labels_from_segment_rows(rows)
    assert [(run["start_seconds"], run["end_seconds"]) for run in runs] == [(0.0, 0.96), (2.0, 2.96)]


def test_helper_answers_a_v1_request_exactly_as_v1() -> None:
    request = parse_classifier_helper_request(dict(BASE_REQUEST))
    response = classify_helper_request(_chorus_composite(), request, np.zeros(16, dtype=np.float32))
    assert set(response) == {"request_id", "label", "label_confidence", "scores", "features"}
    assert "segment_rows" not in response["features"]
    assert negotiate_classifier_helper_response(1, response).segment_rows == ()


def test_helper_answers_a_v2_request_with_real_rows_and_the_applied_pooling() -> None:
    request = parse_classifier_helper_request(
        {**BASE_REQUEST, "protocol_version": 2, "score_pooling": "per_segment", "include_segment_rows": True}
    )
    response = classify_helper_request(_chorus_composite(), request, np.zeros(16, dtype=np.float32))
    assert response["score_pooling_applied"] == "per_segment"
    assert "segment_rows" not in response["features"]  # sent once, in the protocol field
    assert response["features"]["timed_labels"][0]["label"] == "american robin"
    json.dumps(response)
    negotiated = negotiate_classifier_helper_response(2, response)
    assert negotiated.score_pooling_applied is ClassifierScorePooling.PER_SEGMENT
    assert [(row.start_seconds, row.label) for row in negotiated.segment_rows] == [
        (0.0, "Bird"), (0.0, "american robin"), (0.48, "Bird"), (0.96, None), (3.0, "black-capped chickadee")
    ]


def test_helper_reports_mean_when_the_winner_cannot_pool() -> None:
    class _PlainMember(AudioClassifier):
        def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
            return ClassificationResult(label="Bird", confidence=0.5, scores={"Bird": 0.5}, features={})

    request = parse_classifier_helper_request(
        {**BASE_REQUEST, "protocol_version": 2, "score_pooling": "max_over_frames", "include_segment_rows": False}
    )
    composite = CompositeClassifier([CompositeMember("plain", _PlainMember())])
    response = classify_helper_request(composite, request, np.zeros(16, dtype=np.float32))
    assert response["score_pooling_applied"] == "mean"
    assert response["segment_rows"] == []
