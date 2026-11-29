"""Bind time-bound classifier labels to the onset clusters they overlap (use-case plan 1F).

One implementation for both ingest paths:

* sidecar renders (``core/sidecar_onset_cluster_attribution.py``): a survey
  render's labels fan out to the onset-cluster solves whose onsets fall inside
  each label's time span;
* Python direct ingest (``python_direct_time_bound_classification``): a
  cluster's own classification window keeps only labels whose span covers
  that cluster's onsets.

Input contract (``TimeBoundLabel``), all times in seconds from the clip's first
sample. Labels come from the classification's per-segment rows, read from
``features[CLASSIFIER_SEGMENT_ROWS_FEATURE_KEY]`` (or the helper protocol's
``segment_rows``). Each row is a mapping or ``ClassifierSegmentRow`` with
``label``, ``confidence`` and ``start_seconds``/``end_seconds`` (``start_s``/
``end_s`` accepted too, package 1D's spelling). A multi-label composite output
is several rows over the same span. A classification without rows (today's
single-label output) is one label over the whole clip, so binding with flags on
degrades to "the clip's label belongs to the clusters inside the clip".

Rows whose label is not a species ("unknown", "background", ...) never bind.
The classification's top label is always kept; other labels need
``min_secondary_confidence`` (the reporter passes ``detection_min_confidence``:
a weaker one could never be displayed anyway).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from minimappr.core.onset_cluster_attribution import NON_SPECIES_LABELS
from minimappr.models import ClassificationResult

CLASSIFIER_SEGMENT_ROWS_FEATURE_KEY = "classifier_segment_rows"
HELPER_SEGMENT_ROWS_FEATURE_KEY = "segment_rows"
TIME_BOUND_LABELS_FEATURE_KEY = "time_bound_labels"
SEGMENT_ROW_START_KEYS = ("start_seconds", "start_s")
SEGMENT_ROW_END_KEYS = ("end_seconds", "end_s")


@dataclass(frozen=True, slots=True)
class TimeBoundLabel:
    """One label and the clip span it was heard in (seconds from the clip's first sample)."""

    label: str
    confidence: float
    start_seconds: float
    end_seconds: float
    # Ensemble member whose row produced the label (``segment_rows[].member_id``);
    # None for a single-model classification.
    member_id: str | None = None

    def covers(self, onset_seconds: float) -> bool:
        # Half-open, except a whole-clip label also owns an onset on its last sample.
        return self.start_seconds <= onset_seconds < self.end_seconds or onset_seconds == self.end_seconds

    def as_feature(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "start_seconds": round(self.start_seconds, 4),
            "end_seconds": round(self.end_seconds, 4),
        }


@dataclass(frozen=True, slots=True)
class OnsetBindingTarget:
    """A solve (or onset cluster) and its onset times in the clip, seconds from its first sample."""

    target_id: str
    onset_seconds: tuple[float, ...]


@dataclass(slots=True)
class LabelFanout:
    """Which labels bound to which target; ``unbound`` covered no target onset."""

    bound_by_target: dict[str, list[TimeBoundLabel]] = field(default_factory=dict)
    unbound: list[TimeBoundLabel] = field(default_factory=list)

    def targets_of(self, label: str) -> list[str]:
        return [target for target, labels in self.bound_by_target.items() if any(b.label == label for b in labels)]


def is_species_label(label: str | None) -> bool:
    return bool(label) and str(label).strip().lower() not in NON_SPECIES_LABELS


def _first_number(row: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
    return None


def _row_mapping(row: Any) -> Mapping[str, Any] | None:
    if isinstance(row, Mapping):
        return row
    to_wire = getattr(row, "to_wire", None)
    return to_wire() if callable(to_wire) else None


def segment_rows_of(features: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = features.get(CLASSIFIER_SEGMENT_ROWS_FEATURE_KEY)
    if rows is None:
        rows = features.get(HELPER_SEGMENT_ROWS_FEATURE_KEY)
    if not isinstance(rows, (list, tuple)):
        return []
    return [mapping for mapping in (_row_mapping(row) for row in rows) if mapping is not None]


def _labels_from_rows(rows: Iterable[Mapping[str, Any]], clip_duration_seconds: float) -> list[TimeBoundLabel]:
    labels: list[TimeBoundLabel] = []
    for row in rows:
        label = row.get("label")
        confidence = _first_number(row, ("confidence",))
        start = _first_number(row, SEGMENT_ROW_START_KEYS)
        end = _first_number(row, SEGMENT_ROW_END_KEYS)
        if not is_species_label(label) or confidence is None or start is None or end is None or end < start:
            continue
        member_id = row.get("member_id")
        labels.append(
            TimeBoundLabel(
                label=str(label),
                confidence=confidence,
                start_seconds=max(0.0, start),
                end_seconds=min(end, clip_duration_seconds),
                member_id=str(member_id) if member_id is not None else None,
            )
        )
    return labels


def _merge_same_label_spans(labels: list[TimeBoundLabel]) -> list[TimeBoundLabel]:
    """Touching or overlapping spans of one label become one span (max confidence)."""
    merged: list[TimeBoundLabel] = []
    for label in sorted(labels, key=lambda item: (item.label, item.start_seconds)):
        previous = merged[-1] if merged else None
        if previous is not None and previous.label == label.label and label.start_seconds <= previous.end_seconds:
            merged[-1] = TimeBoundLabel(
                label=label.label,
                confidence=max(previous.confidence, label.confidence),
                start_seconds=previous.start_seconds,
                end_seconds=max(previous.end_seconds, label.end_seconds),
                member_id=previous.member_id if previous.member_id == label.member_id else None,
            )
        else:
            merged.append(label)
    return sorted(merged, key=lambda item: (item.start_seconds, -item.confidence))


def time_bound_labels_from_classification(
    classification: ClassificationResult, *, clip_duration_seconds: float, min_secondary_confidence: float
) -> list[TimeBoundLabel]:
    """The classification's labels with their clip spans (see module docstring)."""
    rows = segment_rows_of(classification.features)
    if not rows:
        if not is_species_label(classification.label):
            return []
        return [TimeBoundLabel(classification.label, float(classification.confidence), 0.0, clip_duration_seconds)]
    labels = [
        label
        for label in _labels_from_rows(rows, clip_duration_seconds)
        if label.label == classification.label or label.confidence >= min_secondary_confidence
    ]
    if is_species_label(classification.label) and not any(label.label == classification.label for label in labels):
        # The top label's member emitted no rows (drone head, BirdNET V3, a
        # sub-threshold BirdNET segment): with no time evidence it spans the
        # whole clip, like a row-less classification, so it is still kept.
        labels.append(TimeBoundLabel(classification.label, float(classification.confidence), 0.0, clip_duration_seconds))
    return _merge_same_label_spans(labels)


def bind_labels_to_targets(labels: Sequence[TimeBoundLabel], targets: Sequence[OnsetBindingTarget]) -> LabelFanout:
    """A label binds to every target with an onset inside its span."""
    fanout = LabelFanout()
    for label in labels:
        bound = False
        for target in targets:
            if any(label.covers(onset) for onset in target.onset_seconds):
                fanout.bound_by_target.setdefault(target.target_id, []).append(label)
                bound = True
        if not bound:
            fanout.unbound.append(label)
    return fanout


def classification_for_bound_labels(
    classification: ClassificationResult, bound_labels: Sequence[TimeBoundLabel]
) -> ClassificationResult:
    """The classification restricted to one target's bound labels.

    Binding only removes labels whose span misses the target; it does not
    re-run the ensemble's vote. So the classification's own top label wins when
    bound, then labels from the ensemble's winning member, then confidence: a
    composite's rows hold every member's vocabulary, and a generic YAMNet
    "Bird" row at 0.99 must not outrank the BirdNET species the ensemble chose.

    Scores keep every label the classification scored, raised to the bound
    labels' segment confidences, so attribution can still see what collapsed.
    """
    winner_member = classification.features.get("winner_member")
    best = max(
        bound_labels,
        key=lambda item: (
            item.label == classification.label,
            winner_member is not None and item.member_id == winner_member,
            item.confidence,
        ),
    )
    scores = dict(classification.scores)
    for label in bound_labels:
        scores[label.label] = max(float(scores.get(label.label, 0.0)), label.confidence)
    features = dict(classification.features)
    features[TIME_BOUND_LABELS_FEATURE_KEY] = [label.as_feature() for label in bound_labels]
    return ClassificationResult(
        label=best.label, confidence=min(1.0, max(0.0, best.confidence)), scores=scores, features=features
    )


def bound_span_seconds(bound_labels: Sequence[TimeBoundLabel]) -> tuple[float, float]:
    return min(label.start_seconds for label in bound_labels), max(label.end_seconds for label in bound_labels)


def python_direct_time_bound_classification(
    classification: ClassificationResult, context: Any, *, min_secondary_confidence: float
) -> ClassificationResult:
    """Python direct ingest: keep the labels whose span covers the target cluster's onsets.

    ``context`` is the product's ``ClusterAttributionContext``. Unchanged when
    the classification has no segment rows (single-label output) or no row
    covers the target's onsets on its classifying node: there is no time
    evidence to act on, and attribution still runs afterwards.
    """
    if not segment_rows_of(classification.features):
        return classification
    sample_rate_hz = float(context.sample_rate_hz)
    clip_duration_seconds = (context.classification_end_sample - context.classification_start_sample) / sample_rate_hz
    target = context.cluster_evidence.get(context.target_index)
    arrivals = target.node_onset_arrivals.get(context.classifying_node_id, ()) if target is not None else ()
    onsets = tuple((arrival.span_sample - context.classification_start_sample) / sample_rate_hz for arrival in arrivals)
    labels = time_bound_labels_from_classification(
        classification, clip_duration_seconds=clip_duration_seconds, min_secondary_confidence=min_secondary_confidence
    )
    fanout = bind_labels_to_targets(labels, [OnsetBindingTarget("target", onsets)])
    bound = fanout.bound_by_target.get("target")
    if not bound:
        return classification
    return classification_for_bound_labels(classification, bound)
