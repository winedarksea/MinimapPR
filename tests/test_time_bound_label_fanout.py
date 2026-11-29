"""Time-bound label fan-out (core/time_bound_label_fanout.py, plan 1F)."""

from __future__ import annotations

from minimappr.core.onset_cluster_attribution import ClusterAttributionContext
from minimappr.core.onset_cluster_attribution_evidence import ClusterAttributionEvidence, ClusterOnsetArrival
from minimappr.core.time_bound_label_fanout import (
    CLASSIFIER_SEGMENT_ROWS_FEATURE_KEY,
    TIME_BOUND_LABELS_FEATURE_KEY,
    OnsetBindingTarget,
    TimeBoundLabel,
    bind_labels_to_targets,
    classification_for_bound_labels,
    python_direct_time_bound_classification,
    time_bound_labels_from_classification,
)
from minimappr.models import ClassificationResult
from minimappr.sidecar_classifier_helper_protocol import ClassifierSegmentRow

CLIP_SECONDS = 9.0
SAMPLE_RATE_HZ = 1000


def _classification(label: str, confidence: float, rows=None) -> ClassificationResult:
    features = {} if rows is None else {CLASSIFIER_SEGMENT_ROWS_FEATURE_KEY: rows}
    return ClassificationResult(label=label, confidence=confidence, scores={label: confidence}, features=features)


def _labels(classification: ClassificationResult, min_secondary_confidence: float = 0.4) -> list[TimeBoundLabel]:
    return time_bound_labels_from_classification(
        classification, clip_duration_seconds=CLIP_SECONDS, min_secondary_confidence=min_secondary_confidence
    )


def test_single_label_output_is_one_label_over_the_whole_clip() -> None:
    assert _labels(_classification("robin", 0.7)) == [TimeBoundLabel("robin", 0.7, 0.0, CLIP_SECONDS)]
    assert _labels(_classification("unknown", 0.0)) == []


def test_rows_in_either_spelling_merge_per_label_and_drop_weak_or_non_species_labels() -> None:
    rows = [
        {"label": "robin", "confidence": 0.6, "start_seconds": 0.0, "end_seconds": 3.0},
        {"label": "robin", "confidence": 0.9, "start_s": 3.0, "end_s": 6.0},
        {"label": "wren", "confidence": 0.5, "start_s": 6.0, "end_s": 9.0},
        {"label": "jay", "confidence": 0.2, "start_s": 0.0, "end_s": 3.0},
        {"label": "background", "confidence": 0.9, "start_s": 0.0, "end_s": 3.0},
        {"label": None, "confidence": 0.9, "start_s": 0.0, "end_s": 3.0},
    ]
    labels = _labels(_classification("robin", 0.9, rows))
    assert labels == [TimeBoundLabel("robin", 0.9, 0.0, 6.0), TimeBoundLabel("wren", 0.5, 6.0, 9.0)]


def test_the_top_label_is_kept_below_the_secondary_confidence_floor() -> None:
    rows = [ClassifierSegmentRow(0.0, 3.0, "robin", 0.2, {"robin": 0.2})]
    assert _labels(_classification("robin", 0.2, rows)) == [TimeBoundLabel("robin", 0.2, 0.0, 3.0)]


def test_labels_bind_to_targets_with_an_onset_in_their_span() -> None:
    labels = [TimeBoundLabel("robin", 0.9, 0.0, 3.0), TimeBoundLabel("wren", 0.5, 6.0, 9.0)]
    fanout = bind_labels_to_targets(
        labels,
        [OnsetBindingTarget("a", (1.0,)), OnsetBindingTarget("b", (2.5,)), OnsetBindingTarget("c", (4.0,))],
    )
    assert fanout.bound_by_target == {"a": [labels[0]], "b": [labels[0]]}
    assert fanout.unbound == [labels[1]]
    assert fanout.targets_of("robin") == ["a", "b"]
    assert fanout.targets_of("wren") == []


def test_whole_clip_label_owns_an_onset_on_the_last_sample() -> None:
    label = TimeBoundLabel("robin", 0.9, 0.0, CLIP_SECONDS)
    assert bind_labels_to_targets([label], [OnsetBindingTarget("a", (CLIP_SECONDS,))]).bound_by_target == {"a": [label]}


def test_bound_classification_takes_the_best_bound_label_and_keeps_other_scores() -> None:
    original = ClassificationResult(label="jay", confidence=0.6, scores={"jay": 0.6, "robin": 0.3})
    bound = [TimeBoundLabel("robin", 0.8, 0.0, 3.0), TimeBoundLabel("wren", 0.5, 0.0, 3.0)]
    result = classification_for_bound_labels(original, bound)
    assert (result.label, result.confidence) == ("robin", 0.8)
    assert result.scores == {"jay": 0.6, "robin": 0.8, "wren": 0.5}
    assert [entry["label"] for entry in result.features[TIME_BOUND_LABELS_FEATURE_KEY]] == ["robin", "wren"]
    assert original.label == "jay" and TIME_BOUND_LABELS_FEATURE_KEY not in original.features


def _context(target_onset_sample: int) -> ClusterAttributionContext:
    evidence = ClusterAttributionEvidence(
        node_band_snr_db={},
        node_distances_m={},
        node_onset_arrivals={"node-a": (ClusterOnsetArrival(target_onset_sample, 2000.0, 4000.0),)},
        fitted_source_level_db=None,
        spreading_residual_db=None,
    )
    return ClusterAttributionContext(
        window_id="w",
        target_index=0,
        cluster_evidence={0: evidence},
        classifying_node_id="node-a",
        classification_start_sample=2000,
        classification_end_sample=2000 + int(CLIP_SECONDS * SAMPLE_RATE_HZ),
        sample_rate_hz=SAMPLE_RATE_HZ,
    )


def test_python_direct_keeps_the_label_covering_the_targets_onset() -> None:
    rows = [
        {"label": "robin", "confidence": 0.9, "start_s": 0.0, "end_s": 3.0},
        {"label": "wren", "confidence": 0.5, "start_s": 3.0, "end_s": 6.0},
    ]
    classification = _classification("robin", 0.9, rows)
    # Onset 4 s into the classification window: the wren's span.
    result = python_direct_time_bound_classification(classification, _context(6000), min_secondary_confidence=0.4)
    assert (result.label, result.confidence) == ("wren", 0.5)


def test_python_direct_is_unchanged_without_rows_or_without_a_covering_row() -> None:
    single = _classification("robin", 0.9)
    assert python_direct_time_bound_classification(single, _context(6000), min_secondary_confidence=0.4) is single
    rows = [{"label": "robin", "confidence": 0.9, "start_s": 0.0, "end_s": 3.0}]
    uncovered = _classification("robin", 0.9, rows)
    assert python_direct_time_bound_classification(uncovered, _context(9000), min_secondary_confidence=0.4) is uncovered


def test_the_ensembles_top_label_outranks_a_more_confident_generic_member_row() -> None:
    """A composite's rows hold every member's labels; binding keeps the vote."""
    rows = [
        {"label": "Bird", "confidence": 0.99, "start_s": 0.0, "end_s": 2.4, "member_id": "yamnet"},
        {"label": "scarlet tanager", "confidence": 0.97, "start_s": 0.0, "end_s": 3.0, "member_id": "birdnet"},
    ]
    features = {CLASSIFIER_SEGMENT_ROWS_FEATURE_KEY: rows, "winner_member": "birdnet"}
    classification = ClassificationResult(
        label="scarlet tanager", confidence=0.97, scores={"scarlet tanager": 0.97}, features=features
    )
    result = python_direct_time_bound_classification(classification, _context(3000), min_secondary_confidence=0.4)
    assert result.label == "scarlet tanager"


def test_without_the_top_label_the_winning_members_bound_label_wins() -> None:
    original = ClassificationResult(
        label="jay", confidence=0.6, scores={}, features={"winner_member": "birdnet"}
    )
    bound = [
        TimeBoundLabel("Bird", 0.99, 0.0, 3.0, member_id="yamnet"),
        TimeBoundLabel("wren", 0.7, 0.0, 3.0, member_id="birdnet"),
    ]
    assert classification_for_bound_labels(original, bound).label == "wren"


def test_a_top_label_whose_member_emits_no_rows_is_still_kept() -> None:
    """Review fix: a drone-head 'Drone' (no rows) must not be relabelled by YAMNet frame rows."""
    rows = [{"label": "Vehicle", "confidence": 0.8, "start_s": 0.0, "end_s": 6.0, "member_id": "yamnet"}]
    features = {CLASSIFIER_SEGMENT_ROWS_FEATURE_KEY: rows, "winner_member": "drone_head"}
    classification = ClassificationResult(label="Drone", confidence=0.7, scores={"Drone": 0.7}, features=features)
    result = python_direct_time_bound_classification(classification, _context(3000), min_secondary_confidence=0.4)
    assert result.label == "Drone"
