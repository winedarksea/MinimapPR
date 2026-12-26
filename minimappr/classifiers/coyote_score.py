"""The coyote score of a clip, and what it decides about the ``coyote`` label.

The drone head has a coyote class that also opens on cars, trains and wind. BirdNET
tells them apart, but its location filter removes the species at most sites. So BirdNET
reports its coyote score separately, read before that filter (``COYOTE_SCORE_FEATURE``),
from the inference it does anyway; its bird labels stay filtered.

Any classifier can be the source: whichever writes the feature is read, and of several the
highest counts. A trained model replaces BirdNET by writing it (and BirdNET no longer).

``CoyoteLabelReview`` runs between the members' results and the choice of the winner: a
coyote label of an embedding head stands only if the clip's score reaches the label bar.
Without a score (BirdNET off, missing or failed) the label stands as it did before
the score existed, because dropping it would silently lose every coyote.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from minimappr.classifiers.base import AudioClassifier
from minimappr.models import ClassificationResult

logger = logging.getLogger(__name__)

COYOTE_LABEL = "coyote"
COYOTE_SCIENTIFIC_NAME = "Canis latrans"
# In a member's features; a composite prefixes it with ``<member_id>:``.
COYOTE_SCORE_FEATURE = "coyote_score"
_SCORE_DECIMALS = 4

# ChainedClassifier: what would have won if a label under review had not.
WINNER_IF_REJECTED_FEATURE = "winner_if_rejected"
# On a clip whose coyote label did not stand: the head's own confidence in it.
REJECTED_COYOTE_CONFIDENCE_FEATURE = "coyote_label_rejected_confidence"
REVIEWED_CHAIN_LABELS = frozenset({COYOTE_LABEL})


def coyote_score_features(score: float | None) -> dict[str, float]:
    """What a score source adds to its features; nothing when it could not score."""
    return {} if score is None else {COYOTE_SCORE_FEATURE: round(float(score), _SCORE_DECIMALS)}


def coyote_score_from_features(features: Mapping[str, Any] | None) -> float | None:
    """None: nothing scored this clip, which is not the same as a score of 0."""
    scores = [
        float(value)
        for key, value in (features or {}).items()
        if (key == COYOTE_SCORE_FEATURE or key.endswith(f":{COYOTE_SCORE_FEATURE}")) and value is not None
    ]
    return max(scores, default=None)


def without_coyote_scores(features: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in features.items()
        if key != COYOTE_SCORE_FEATURE and not key.endswith(f":{COYOTE_SCORE_FEATURE}")
    }


@dataclass(slots=True)
class CoyoteLabelReview:
    # Asked per clip, so a changed setting counts at once.
    min_score: Callable[[], float]
    # False where another clip of the same sound is scored and decides instead.
    unscored_label_stands: Callable[[], bool] = lambda: True
    _warned_about_missing_score: bool = False

    def __call__(
        self, results: Sequence[tuple[str, ClassificationResult]]
    ) -> list[tuple[str, ClassificationResult]]:
        if not any(WINNER_IF_REJECTED_FEATURE in result.features for _member_id, result in results):
            return list(results)
        scores = [coyote_score_from_features(result.features) for _member_id, result in results]
        score = max((value for value in scores if value is not None), default=None)
        if score is None:
            stands = self.unscored_label_stands()
            if stands and not self._warned_about_missing_score:
                self._warned_about_missing_score = True
                logger.warning(
                    "coyote labels are not checked: no classifier scored the clip (BirdNET off, missing or failed); "
                    "expect many false ones until it works again"
                )
        else:
            self._warned_about_missing_score = False
            stands = score >= self.min_score()
        return [(member_id, _reviewed(result, stands=stands)) for member_id, result in results]


def _reviewed(result: ClassificationResult, *, stands: bool) -> ClassificationResult:
    if WINNER_IF_REJECTED_FEATURE not in result.features:
        return result
    features = dict(result.features)
    next_winner = features.pop(WINNER_IF_REJECTED_FEATURE)
    if stands:
        return result.model_copy(update={"features": features})
    features[REJECTED_COYOTE_CONFIDENCE_FEATURE] = round(float(result.confidence), _SCORE_DECIMALS)
    features.pop("winner_member", None)
    if next_winner["winner_member"] is not None:
        features["winner_member"] = next_winner["winner_member"]
    return result.model_copy(
        update={"label": next_winner["label"], "confidence": next_winner["confidence"], "features": features}
    )


class CoyoteReviewedClassifier(AudioClassifier):
    """The review for a context with a single member, which has no composite to run it."""

    def __init__(self, member_id: str, classifier: AudioClassifier, review: CoyoteLabelReview) -> None:
        self._member_id = member_id
        self._classifier = classifier
        self._review = review

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        result = self._classifier.classify(samples, sample_rate_hz)
        ((_member_id, reviewed),) = self._review([(self._member_id, result)])
        return reviewed

    def close(self) -> None:
        self._classifier.close()

    def cancel_pending(self) -> None:
        self._classifier.cancel_pending()
