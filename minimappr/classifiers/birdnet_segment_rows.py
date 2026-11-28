"""BirdNET per-3 s-segment rows with times and top labels.

BirdNET scores fixed 3 s segments; its aggregate keeps each species' best
segment, which loses *when* each bird called. In a chorus the segment rows are
what lets one label bind to one onset. Only segments with at least one species
above BirdNET's confidence floor appear: both the session and direct paths drop
sub-threshold rows before we see them, so a silent segment has no row.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from minimappr.classifiers.score_pooling import (
    DEFAULT_CLASSIFIER_SCORE_POOLING_REQUEST,
    SCORE_POOLING_APPLIED_FEATURE_KEY,
    SEGMENT_ROWS_FEATURE_KEY,
    ClassifierScorePoolingRequest,
    segment_rows_to_wire,
)
from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.sidecar_classifier_helper_protocol import ClassifierSegmentRow


def birdnet_segment_rows(
    detection_rows: Iterable[Mapping[str, Any]],
    *,
    display_label_for_species: Callable[[str], str],
    top_k: int,
) -> tuple[ClassifierSegmentRow, ...]:
    """Group BirdNET result rows (start_time, end_time, species_name,
    confidence) into one time-ordered row per segment.

    Two species mapping to the same display label keep the higher confidence,
    matching the aggregate's scores map.
    """
    scores_by_segment: dict[tuple[float, float], dict[str, float]] = {}
    for detection in detection_rows:
        segment_span = (float(detection["start_time"]), float(detection["end_time"]))
        display_label = display_label_for_species(str(detection["species_name"]))
        confidence = float(detection["confidence"])
        segment_scores = scores_by_segment.setdefault(segment_span, {})
        if confidence > segment_scores.get(display_label, float("-inf")):
            segment_scores[display_label] = confidence

    rows: list[ClassifierSegmentRow] = []
    for (start_seconds, end_seconds), segment_scores in sorted(scores_by_segment.items()):
        ranked = sorted(segment_scores.items(), key=lambda item: item[1], reverse=True)[: int(top_k)]
        best_label, best_confidence = ranked[0]
        rows.append(
            ClassifierSegmentRow(
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                label=best_label,
                confidence=max(0.0, min(1.0, best_confidence)),
                scores=dict(ranked),
            )
        )
    return tuple(rows)


def birdnet_pooling_features(
    detection_rows: Sequence[Mapping[str, Any]],
    pooling_request: ClassifierScorePoolingRequest,
    *,
    display_label_for_species: Callable[[str], str],
    top_k: int,
) -> dict[str, Any]:
    """Pooling provenance + segment rows for a BirdNET result's features;
    empty for the default request so default feature summaries stay unchanged.

    The species aggregate is a max over segments whatever was asked (only
    above-threshold rows reach us, so a true mean is not computable); that is
    reported as ``max_over_frames`` unless per-segment rows were asked for.
    """
    if pooling_request == DEFAULT_CLASSIFIER_SCORE_POOLING_REQUEST:
        return {}
    applied = (
        ClassifierScorePooling.PER_SEGMENT
        if pooling_request.pooling is ClassifierScorePooling.PER_SEGMENT
        else ClassifierScorePooling.MAX_OVER_FRAMES
    )
    features: dict[str, Any] = {SCORE_POOLING_APPLIED_FEATURE_KEY: applied.value}
    if pooling_request.segment_rows_requested:
        features[SEGMENT_ROWS_FEATURE_KEY] = segment_rows_to_wire(
            birdnet_segment_rows(detection_rows, display_label_for_species=display_label_for_species, top_k=top_k)
        )
    return features


__all__ = ["birdnet_pooling_features", "birdnet_segment_rows"]
