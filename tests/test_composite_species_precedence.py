"""A BirdNET species above threshold beats a generic YAMNet bird/animal label."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.classifiers.base import AudioClassifier
from minimappr.classifiers.composite import CompositeClassifier, CompositeMember
from minimappr.classifiers.composite_species_precedence import (
    SPECIES_PRECEDENCE_FEATURE_KEY,
    YAMNET_GENERIC_BIRD_AND_ANIMAL_LABELS,
)
from minimappr.models import ClassificationResult


class _Fixed(AudioClassifier):
    def __init__(self, label: str, confidence: float, model: str, **features) -> None:
        self._result = ClassificationResult(
            label=label,
            confidence=confidence,
            scores={label: confidence},
            features={"model": model, **features},
        )

    def classify(self, samples, sample_rate_hz) -> ClassificationResult:
        return self._result


def _run(*members: tuple[str, AudioClassifier]) -> ClassificationResult:
    composite = CompositeClassifier([CompositeMember(member_id, classifier) for member_id, classifier in members])
    return composite.classify(np.zeros(16, dtype=np.float32), 16_000)


@pytest.mark.parametrize("generic_label", sorted(YAMNET_GENERIC_BIRD_AND_ANIMAL_LABELS))
def test_birdnet_species_beats_confident_generic_yamnet_label(generic_label):
    result = _run(
        ("yamnet", _Fixed(generic_label, 0.99, "yamnet")),
        ("birdnet", _Fixed("american robin", 0.4, "birdnet_v2m4")),
    )
    assert result.label == "american robin"
    assert result.confidence == pytest.approx(0.4)
    assert result.features["winner_member"] == "birdnet"
    assert result.features[SPECIES_PRECEDENCE_FEATURE_KEY] == generic_label


def test_specific_yamnet_label_still_wins_on_confidence():
    result = _run(
        ("yamnet", _Fixed("Siren", 0.9, "yamnet")),
        ("birdnet", _Fixed("american robin", 0.4, "birdnet_v2m4")),
    )
    assert result.label == "Siren"
    assert SPECIES_PRECEDENCE_FEATURE_KEY not in result.features


def test_birdnet_abstention_or_non_species_class_does_not_override():
    abstained = _run(
        ("yamnet", _Fixed("Bird", 0.9, "yamnet")),
        ("birdnet", _Fixed("unknown", 0.0, "birdnet_v2m4")),
    )
    assert abstained.label == "Bird"
    non_species = _run(
        ("yamnet", _Fixed("Animal", 0.9, "yamnet")),
        ("birdnet", _Fixed("Dog", 0.5, "birdnet_v2m4")),
    )
    assert non_species.label == "Animal"


def test_sub_display_threshold_species_does_not_override():
    result = _run(
        ("yamnet", _Fixed("Bird", 0.9, "yamnet")),
        ("birdnet", _Fixed("american robin", 0.2, "birdnet_v2m4", below_display_threshold=True)),
    )
    assert result.label == "Bird"


def test_non_birdnet_member_label_is_not_treated_as_species():
    result = _run(
        ("yamnet", _Fixed("Bird", 0.9, "yamnet")),
        ("other", _Fixed("american robin", 0.4, "stub")),
    )
    assert result.label == "Bird"
