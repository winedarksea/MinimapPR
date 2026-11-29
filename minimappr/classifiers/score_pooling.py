"""Score pooling over per-frame / per-segment classifier score matrices.

``ClassifierScorePooling`` (``score_pooling_mode.py``) names the modes; this
module implements them and carries the caller's choice down to the models.

The choice travels in a ``ContextVar`` scope rather than a ``classify()``
argument: classifiers are wrapped several layers deep (composite, chained,
preprocessed, routing) and the ``AudioClassifier.classify(samples, rate)``
signature is shared by all of them. ``asyncio.to_thread`` copies the context,
so a scope set around an awaited classification reaches the worker thread.
Outside any scope the request is today's default: mean pooling, no rows.

Feature keys a pooling-aware classifier writes (all JSON-safe), only inside a
non-default scope so default feature summaries stay byte-identical:
- ``score_pooling_applied``: the pooling its aggregate fields used. Absent
  means mean (a classifier that cannot pool never claims otherwise).
- ``segment_rows``: list of ``ClassifierSegmentRow.to_wire()`` dicts, only when
  the scope requests rows.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np

from minimappr.classifiers.score_pooling_mode import (
    DEFAULT_CLASSIFIER_SCORE_POOLING,
    ClassifierScorePooling,
)
from minimappr.sidecar_classifier_helper_protocol import ClassifierSegmentRow

SCORE_POOLING_APPLIED_FEATURE_KEY = "score_pooling_applied"
SEGMENT_ROWS_FEATURE_KEY = "segment_rows"
# Microsecond resolution: far finer than any model frame, short on the wire.
_SEGMENT_TIME_DECIMALS = 6


@dataclass(frozen=True, slots=True)
class ClassifierScorePoolingRequest:
    """What the caller wants from one classification."""

    pooling: ClassifierScorePooling = DEFAULT_CLASSIFIER_SCORE_POOLING
    include_segment_rows: bool = False

    @property
    def segment_rows_requested(self) -> bool:
        # Per-segment pooling is meaningless without the rows it produces.
        return self.include_segment_rows or self.pooling is ClassifierScorePooling.PER_SEGMENT


DEFAULT_CLASSIFIER_SCORE_POOLING_REQUEST = ClassifierScorePoolingRequest()

_current_score_pooling_request: ContextVar[ClassifierScorePoolingRequest] = ContextVar(
    "classifier_score_pooling_request",
    default=DEFAULT_CLASSIFIER_SCORE_POOLING_REQUEST,
)


def current_classifier_score_pooling_request() -> ClassifierScorePoolingRequest:
    return _current_score_pooling_request.get()


@contextmanager
def classifier_score_pooling_scope(
    request: ClassifierScorePoolingRequest,
) -> Iterator[ClassifierScorePoolingRequest]:
    """Apply ``request`` to every classification run inside the block."""
    token = _current_score_pooling_request.set(request)
    try:
        yield request
    finally:
        _current_score_pooling_request.reset(token)


_product_score_pooling_override: ContextVar[ClassifierScorePoolingRequest | None] = ContextVar(
    "classifier_product_score_pooling_override",
    default=None,
)


def current_product_score_pooling_override() -> ClassifierScorePoolingRequest | None:
    """A per-product request that wins over the orchestrator's configured one."""
    return _product_score_pooling_override.get()


@contextmanager
def product_score_pooling_override(
    request: ClassifierScorePoolingRequest | None,
) -> Iterator[ClassifierScorePoolingRequest | None]:
    """Classify one product with its own pooling (a detector family's event
    clip, Wave 2); ``None`` leaves the configured request in force."""
    token = _product_score_pooling_override.set(request)
    try:
        yield request
    finally:
        _product_score_pooling_override.reset(token)


def pool_frame_scores(frame_scores: np.ndarray, pooling: ClassifierScorePooling) -> np.ndarray:
    """Collapse a ``[frames, classes]`` matrix to one ``[classes]`` row.

    ``PER_SEGMENT`` keeps the mean as its aggregate so the top-1 fields match
    the default; its per-frame detail lives in the segment rows instead.
    """
    # The model's own dtype (float32 for YAMNet): the default mean must equal the
    # pre-pooling `np.mean(scores, axis=0)` bit for bit, or threshold-edge labels flip.
    matrix = np.asarray(frame_scores)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError(f"frame scores must be a non-empty [frames, classes] matrix, got shape {matrix.shape}")
    if pooling is ClassifierScorePooling.MAX_OVER_FRAMES:
        return np.max(matrix, axis=0)
    return np.mean(matrix, axis=0)


def top_scores_map(scores: np.ndarray, class_names: Sequence[str], top_k: int) -> dict[str, float]:
    """The ``top_k`` highest classes, highest first."""
    vector = np.asarray(scores, dtype=np.float64)
    count = min(int(top_k), vector.size)
    top_indices = np.argsort(vector)[-count:][::-1] if count > 0 else []
    return {class_names[int(index)]: float(vector[int(index)]) for index in top_indices}


def frame_segment_rows(
    frame_scores: np.ndarray,
    *,
    class_names: Sequence[str],
    frame_hop_seconds: float,
    frame_window_seconds: float,
    clip_duration_seconds: float,
    min_confidence: float,
    top_k: int,
) -> tuple[ClassifierSegmentRow, ...]:
    """One row per model frame, timed from the clip's first sample.

    A frame whose best class is under ``min_confidence`` gets ``label=None``
    (same abstention as the aggregate) but keeps its scores so a consumer can
    still see what nearly fired. End times clamp to the clip because the last
    frame's window may extend into model padding.
    """
    matrix = np.asarray(frame_scores, dtype=np.float64)
    rows: list[ClassifierSegmentRow] = []
    clip_end_seconds = max(0.0, float(clip_duration_seconds))
    for frame_index in range(matrix.shape[0]):
        # Rounded so 11 * 0.48 reads 5.28, not 5.279999999999999, on the wire.
        start_seconds = round(min(frame_index * float(frame_hop_seconds), clip_end_seconds), _SEGMENT_TIME_DECIMALS)
        end_seconds = round(min(start_seconds + float(frame_window_seconds), clip_end_seconds), _SEGMENT_TIME_DECIMALS)
        scores = top_scores_map(matrix[frame_index], class_names, top_k)
        best_label, best_confidence = next(iter(scores.items()))
        clipped_confidence = max(0.0, min(1.0, best_confidence))
        rows.append(
            ClassifierSegmentRow(
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                label=best_label if best_confidence >= min_confidence else None,
                confidence=clipped_confidence if best_confidence >= min_confidence else None,
                scores=scores,
            )
        )
    return tuple(rows)


def segment_rows_to_wire(rows: Sequence[ClassifierSegmentRow]) -> list[dict[str, object]]:
    return [row.to_wire() for row in rows]


def segment_rows_from_wire(rows: Sequence[dict[str, object]]) -> tuple[ClassifierSegmentRow, ...]:
    return tuple(
        ClassifierSegmentRow(
            start_seconds=float(row["start_seconds"]),
            end_seconds=float(row["end_seconds"]),
            label=None if row.get("label") is None else str(row["label"]),
            confidence=None if row.get("confidence") is None else float(row["confidence"]),
            scores={str(key): float(value) for key, value in dict(row.get("scores") or {}).items()},
        )
        for row in rows
    )


__all__ = [
    "DEFAULT_CLASSIFIER_SCORE_POOLING_REQUEST",
    "SCORE_POOLING_APPLIED_FEATURE_KEY",
    "SEGMENT_ROWS_FEATURE_KEY",
    "ClassifierScorePoolingRequest",
    "classifier_score_pooling_scope",
    "current_classifier_score_pooling_request",
    "frame_segment_rows",
    "pool_frame_scores",
    "segment_rows_from_wire",
    "segment_rows_to_wire",
    "top_scores_map",
]
