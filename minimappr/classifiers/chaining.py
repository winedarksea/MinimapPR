"""Generic model chaining for classifier pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from minimappr.classifiers.base import AudioClassifier, EmbeddingClassifier
from minimappr.classifiers.coyote_score import WINNER_IF_REJECTED_FEATURE
from minimappr.models import ClassificationResult

_NO_LABEL = ("", "unknown")
# Mirrors ``drone_head.QUALIFIED_LABELS_FEATURE`` (that module needs onnxruntime only when built).
_QUALIFIED_LABELS_FEATURE = "qualified_labels"


@dataclass(slots=True)
class ChainStage:
    stage_id: str
    classifier: AudioClassifier
    trigger_labels: set[str] = field(default_factory=set)
    trigger_categories: set[str] = field(default_factory=set)
    min_confidence: float = 0.0
    score_weight: float = 1.0
    # "audio" re-classifies the stage window; "embedding" consumes the base
    # classifier's in-memory embedding frames (requires an EmbeddingClassifier).
    input_kind: str = "audio"


class ChainedClassifier(AudioClassifier):
    """Runs a base classifier and optional downstream stages.

    Merge semantics: the base provides the initial label/confidence; every
    triggered stage merges ``stage_id:``-namespaced scores/features and a
    ``chain`` meta entry. A stage replaces the winner only when its label is
    real (not ``""``/``"unknown"``) and its weighted confidence strictly
    exceeds the current winner. ``winner_member`` names the winning stage when
    one won; the key is absent when the base label stands.

    A stage label in ``reviewed_labels`` may still be rejected by whoever sees the
    other classifiers' results; the result then carries what wins without it.
    """

    def __init__(
        self,
        base_classifier: AudioClassifier,
        stages: list[ChainStage] | None = None,
        *,
        category_for_label=None,
        reviewed_labels: frozenset[str] = frozenset(),
    ) -> None:
        self._base = base_classifier
        self._stages = stages or []
        self._category_for_label = category_for_label or (lambda _: "unknown")
        self._reviewed_labels = reviewed_labels

    @property
    def gives_coyote_score(self) -> bool:
        return self._base.gives_coyote_score

    def close(self) -> None:
        self._base.close()
        for stage in self._stages:
            stage.classifier.close()

    def cancel_pending(self) -> None:
        self._base.cancel_pending()
        for stage in self._stages:
            stage.classifier.cancel_pending()

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        base = self._base.classify(samples, sample_rate_hz)
        combined_scores = dict(base.scores)
        feature_summary = dict(base.features)
        chain_meta: list[dict[str, object]] = []
        winner_label = base.label
        winner_conf = float(base.confidence)
        winner_stage_id: str | None = None
        stage_results: list[tuple[ChainStage, ClassificationResult]] = []

        base_category = str(self._category_for_label(base.label)).strip().lower()
        for stage in self._stages:
            if stage.trigger_labels and base.label.strip().lower() not in stage.trigger_labels:
                continue
            if stage.trigger_categories and base_category not in stage.trigger_categories:
                continue
            if base.confidence < stage.min_confidence:
                continue

            if stage.input_kind == "embedding":
                frames = base.features.get("embedding_frames")
                if frames is None:
                    embedding = base.features.get("embedding")
                    if embedding is None:
                        continue
                    frames = np.asarray(embedding, dtype=np.float32)[None, :]
                if not isinstance(stage.classifier, EmbeddingClassifier):
                    continue
                result = stage.classifier.classify_embedding(np.asarray(frames))
            else:
                result = stage.classifier.classify(samples, sample_rate_hz)
            stage_results.append((stage, result))
            chain_meta.append(
                {
                    "stage_id": stage.stage_id,
                    "label": result.label,
                    "confidence": result.confidence,
                }
            )
            for key, value in result.scores.items():
                combined_scores[f"{stage.stage_id}:{key}"] = float(value) * stage.score_weight

            weighted_conf = float(result.confidence) * stage.score_weight
            if result.label not in _NO_LABEL and weighted_conf > winner_conf:
                winner_conf = weighted_conf
                winner_label = result.label
                winner_stage_id = stage.stage_id
            for key, value in result.features.items():
                feature_summary[f"{stage.stage_id}:{key}"] = float(value) if isinstance(value, (int, float)) else value

        # ndarrays must never reach feature_summary_json; embedding provenance
        # (embedding_model / embedding_dim) stays.
        feature_summary.pop("embedding", None)
        feature_summary.pop("embedding_frames", None)

        feature_summary["chain_stage_count"] = float(len(chain_meta))
        if chain_meta:
            feature_summary["chain"] = chain_meta
        if winner_stage_id is not None:
            feature_summary["winner_member"] = winner_stage_id
            if winner_label.strip().lower() in self._reviewed_labels:
                feature_summary[WINNER_IF_REJECTED_FEATURE] = _winner_without_label(base, stage_results, winner_label)
        return ClassificationResult(
            label=winner_label,
            confidence=float(np.clip(winner_conf, 0.0, 1.0)),
            scores=combined_scores,
            features=feature_summary,
        )


def _winner_without_label(
    base: ClassificationResult, stage_results: list[tuple[ChainStage, ClassificationResult]], rejected_label: str
) -> dict[str, object]:
    label, confidence, member_id = base.label, float(base.confidence), None
    for stage, result in stage_results:
        offered = result.features.get(_QUALIFIED_LABELS_FEATURE) or {result.label: result.confidence}
        for offered_label, offered_confidence in offered.items():
            weighted_conf = float(offered_confidence) * stage.score_weight
            if offered_label not in (*_NO_LABEL, rejected_label) and weighted_conf > confidence:
                label, confidence, member_id = offered_label, weighted_conf, stage.stage_id
    return {"label": label, "confidence": float(np.clip(confidence, 0.0, 1.0)), "winner_member": member_id}
