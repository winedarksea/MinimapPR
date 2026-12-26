"""The coyote score: read before BirdNET's location filter, and what it decides about the label."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from minimappr.classifiers import factory
from minimappr.classifiers.base import AudioClassifier
from minimappr.classifiers.birdnet import BirdNETClassifier, _DirectBirdNET
from minimappr.classifiers.birdnet_two_threshold import DisplayThresholdAnnotatingClassifier
from minimappr.classifiers.chaining import ChainedClassifier, ChainStage
from minimappr.classifiers.composite import CompositeClassifier, CompositeMember
from minimappr.classifiers.coyote_score import (
    REJECTED_COYOTE_CONFIDENCE_FEATURE,
    REVIEWED_CHAIN_LABELS,
    WINNER_IF_REJECTED_FEATURE,
    CoyoteLabelReview,
    coyote_score_from_features,
)
from minimappr.classifiers.drone_head import QUALIFIED_LABELS_FEATURE
from minimappr.classifiers.preprocessed import PreprocessedClassifier
from minimappr.classifiers.routing import (
    CONTEXT_CONTINUOUS_CLIP,
    CONTEXT_LOCALIZED_RENDER,
    apply_settings,
    default_routing,
)
from minimappr.config import Settings
from minimappr.models import ClassificationResult
from tests.test_classifier_routing import StubClassifier, StubEmbeddingHead

SEGMENT_SAMPLES = 144_000
SPECIES = ["Turdus migratorius_American Robin", "Canis latrans_Coyote", "Canis lupus_Gray Wolf"]
LABEL_BAR = 0.2


class _InterpreterWithOneLogitRowPerSegment:
    def __init__(self, logit_rows) -> None:
        self._rows = [np.asarray(row, dtype=np.float32) for row in logit_rows]
        self._next = -1

    def allocate_tensors(self) -> None: ...

    def get_input_details(self):
        return [{"index": 0}]

    def get_output_details(self):
        return [{"index": 1}]

    def set_tensor(self, index, value) -> None: ...

    def invoke(self) -> None:
        self._next += 1

    def get_tensor(self, index):
        return self._rows[self._next][None, :]


def _birdnet(monkeypatch, logit_rows, *, allowed_species, species=SPECIES) -> BirdNETClassifier:
    interpreter = _InterpreterWithOneLogitRowPerSegment(logit_rows)
    monkeypatch.setattr(
        "minimappr.classifiers.birdnet._resolve_interpreter_cls", lambda: lambda model_path, num_threads: interpreter
    )
    classifier = BirdNETClassifier.__new__(BirdNETClassifier)
    classifier._closed = False
    classifier._direct = _DirectBirdNET(
        model_path="unused", species=species, segment_samples=SEGMENT_SAMPLES, overlap_duration_s=0.0,
        min_confidence=0.4, top_k=5, allowed_species=allowed_species, pool_size=1, num_threads=1,
    )
    return classifier


def _logit(probability: float) -> float:
    return float(np.log(probability / (1.0 - probability)))


def test_birdnet_scores_a_coyote_its_location_filter_removes_and_keeps_its_bird_labels(monkeypatch) -> None:
    rows = [[_logit(0.7), _logit(0.03), -9.0], [_logit(0.1), _logit(0.9), -9.0]]
    birdnet = _birdnet(monkeypatch, rows, allowed_species=[SPECIES[0]])
    result = birdnet.classify(np.zeros(2 * SEGMENT_SAMPLES, dtype=np.float32), 48_000)
    assert (result.label, result.scores) == ("american robin", {"american robin": pytest.approx(0.7)})
    assert coyote_score_from_features(result.features) == pytest.approx(0.9, abs=1e-4)  # the best segment


def test_a_clip_without_any_bird_still_has_a_score(monkeypatch) -> None:
    birdnet = _birdnet(monkeypatch, [[-9.0, _logit(0.07), -9.0]], allowed_species=[SPECIES[0]])
    result = birdnet.classify(np.zeros(SEGMENT_SAMPLES, dtype=np.float32), 48_000)
    assert result.label == "unknown"
    assert coyote_score_from_features(result.features) == pytest.approx(0.07, abs=1e-4)


def test_a_model_without_a_coyote_gives_no_score_instead_of_zero(monkeypatch) -> None:
    birdnet = _birdnet(monkeypatch, [[-9.0]], allowed_species=None, species=SPECIES[:1])
    result = birdnet.classify(np.zeros(SEGMENT_SAMPLES, dtype=np.float32), 48_000)
    assert coyote_score_from_features(result.features) is None


# --- the label ----------------------------------------------------------------------------------


class _Failing(AudioClassifier):
    def classify(self, samples, sample_rate_hz):
        raise RuntimeError("model gone")


def _head(label="coyote", confidence=0.9, **features) -> ChainedClassifier:
    head = StubEmbeddingHead(label=label, confidence=confidence)
    inner = head.classify_embedding
    head.classify_embedding = lambda frames: inner(frames).model_copy(update={"features": features})
    base = StubClassifier("engine", 0.3, features={"embedding": np.ones(1024, dtype=np.float32)})
    return ChainedClassifier(
        base, [ChainStage("drone_head", head, input_kind="embedding")], reviewed_labels=REVIEWED_CHAIN_LABELS
    )


def _classify(head: ChainedClassifier, birdnet: AudioClassifier) -> ClassificationResult:
    composite = CompositeClassifier(
        [CompositeMember("yamnet", head), CompositeMember("birdnet", birdnet)],
        review_results=CoyoteLabelReview(min_score=lambda: LABEL_BAR),
    )
    result = composite.classify(np.zeros(1_600, dtype=np.float32), 16_000)
    json.dumps(result.features)
    assert WINNER_IF_REJECTED_FEATURE not in result.features
    return result


def _birdnet_scoring(score: float, label="unknown", confidence=0.0) -> StubClassifier:
    return StubClassifier(label, confidence, features={"coyote_score": score})


@pytest.mark.parametrize(
    ("score", "label", "winner"),
    [(0.2, "coyote", "drone_head"), (0.1999, "engine", "yamnet"), (0.0, "engine", "yamnet")],
)
def test_the_head_labels_a_coyote_only_from_the_bar_on(score, label, winner) -> None:
    result = _classify(_head(), _birdnet_scoring(score))
    assert (result.label, result.features["winner_member"]) == (label, winner)
    assert coyote_score_from_features(result.features) == score  # stored either way
    assert (REJECTED_COYOTE_CONFIDENCE_FEATURE in result.features) == (label != "coyote")


def test_a_rejected_coyote_leaves_the_place_to_a_drone_that_passed_its_own_thresholds() -> None:
    head = _head(**{QUALIFIED_LABELS_FEATURE: {"coyote": 0.9, "drone": 0.4}})
    result = _classify(head, _birdnet_scoring(0.01))
    assert (result.label, result.confidence, result.features["winner_member"]) == ("drone", 0.4, "drone_head")


def test_a_rejected_coyote_leaves_the_place_to_a_bird() -> None:
    result = _classify(_head(), _birdnet_scoring(0.01, label="blue jay", confidence=0.6))
    assert (result.label, result.features["winner_member"]) == ("blue jay", "birdnet")


def test_drones_do_not_depend_on_the_score() -> None:
    for birdnet in (_birdnet_scoring(0.0), _Failing()):
        assert _classify(_head(label="drone"), birdnet).label == "drone"


def test_without_a_score_the_label_stands_and_the_log_says_so_once(caplog) -> None:
    composite = CompositeClassifier(
        [CompositeMember("yamnet", _head()), CompositeMember("birdnet", _Failing())],
        review_results=CoyoteLabelReview(min_score=lambda: LABEL_BAR),
    )
    with caplog.at_level(logging.WARNING, logger="minimappr.classifiers.coyote_score"):
        for _ in range(3):
            result = composite.classify(np.zeros(1_600, dtype=np.float32), 16_000)
            assert (result.label, coyote_score_from_features(result.features)) == ("coyote", None)
    messages = [record.message for record in caplog.records if "coyote labels are not checked" in record.message]
    assert len(messages) == 1


class _Scoring(StubClassifier):
    gives_coyote_score = True


def _context_classifier(monkeypatch, context: str, *, birdnet: AudioClassifier | None, **settings):
    """The classifier as the server builds it: together with the others, the asked context first."""
    monkeypatch.setattr(factory, "_build_member", lambda spec, *_: _head() if spec.backend == "yamnet" else birdnet)
    live_settings = Settings(**settings)
    classifiers = factory.create_context_classifiers(
        live_settings,
        (context, CONTEXT_LOCALIZED_RENDER),
        apply_settings(default_routing(), live_settings),
    )
    return classifiers[context], live_settings


def _label(classifier: AudioClassifier) -> str:
    return classifier.classify(np.zeros(1_600, dtype=np.float32), 16_000).label


def test_the_bar_is_a_live_setting(monkeypatch) -> None:
    classifier, settings = _context_classifier(monkeypatch, CONTEXT_LOCALIZED_RENDER, birdnet=_birdnet_scoring(0.3))
    assert _label(classifier) == "coyote"
    settings.coyote_label_min_score = 0.4
    assert _label(classifier) == "engine"


@pytest.mark.parametrize("settings", [{}, {"birdnet_enabled": False}], ids=["not_installed", "disabled"])
def test_without_birdnet_coyotes_are_still_labelled_and_the_log_warns(monkeypatch, caplog, settings) -> None:
    with caplog.at_level(logging.WARNING, logger=factory.__name__):
        classifier, _ = _context_classifier(monkeypatch, CONTEXT_LOCALIZED_RENDER, birdnet=None, **settings)
    assert "coyote labels are not checked" in caplog.text
    assert _label(classifier) == "coyote"


def test_a_continuous_clip_leaves_coyotes_to_the_scored_survey(monkeypatch) -> None:
    """It runs no BirdNET by design; the long render of the same sound does."""
    scoring = _Scoring("unknown", 0.0, features={"coyote_score": 0.9})
    classifier, _ = _context_classifier(monkeypatch, CONTEXT_CONTINUOUS_CLIP, birdnet=scoring)
    assert _label(classifier) == "engine"


@pytest.mark.parametrize(
    ("birdnet", "settings"),
    [(None, {}), (None, {"birdnet_enabled": False}), (StubClassifier("unknown", 0.0), {})],
    ids=["failed_to_load", "disabled", "gives_no_score"],
)
def test_a_continuous_clip_keeps_its_coyote_when_nothing_scores_any_clip(monkeypatch, caplog, birdnet, settings) -> None:
    classifier, _ = _context_classifier(monkeypatch, CONTEXT_CONTINUOUS_CLIP, birdnet=birdnet, **settings)
    with caplog.at_level(logging.WARNING, logger="minimappr.classifiers.coyote_score"):
        assert [_label(classifier) for _ in range(3)] == ["coyote"] * 3
    assert len([record for record in caplog.records if record.name == "minimappr.classifiers.coyote_score"]) == 1


def test_birdnet_says_whether_it_can_score(monkeypatch) -> None:
    assert _birdnet(monkeypatch, [], allowed_species=[SPECIES[0]]).gives_coyote_score
    assert not _birdnet(monkeypatch, [], allowed_species=None, species=SPECIES[:1]).gives_coyote_score
    assert ChainedClassifier(_Scoring("x", 0.0)).gives_coyote_score
    assert not _head().gives_coyote_score


@pytest.mark.parametrize("base", [_Scoring("x", 0.0), StubClassifier("x", 0.0)], ids=["scores", "does_not"])
def test_a_wrapped_birdnet_says_the_same(base) -> None:
    for wrapped in (
        DisplayThresholdAnnotatingClassifier(base, 0.5),
        PreprocessedClassifier(base, None, "profile"),
        ChainedClassifier(DisplayThresholdAnnotatingClassifier(PreprocessedClassifier(base, None, "profile"), 0.5)),
    ):
        assert wrapped.gives_coyote_score is base.gives_coyote_score
