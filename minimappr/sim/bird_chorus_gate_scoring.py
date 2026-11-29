"""Bird chorus gate scoring: what an operator sees after a chorus replay,
scored against the scene's ground truth.

Input is a ``ChorusReplayCapture`` (JSON-able, so a stored gate result can be
re-scored offline): the stored detections moved onto the bundle clock, the
tracks still visible at the end, the bird-entity maps from
``GET /api/v1/entities`` and each sidecar manifest's ``clip_kind``.

Metrics:

* individual recall, label swaps, duplicates, merged entities, echo
  promotions and position error: ``server_track_gate.score_raw_replay`` (the
  S gate's operator view: unknown rows dropped, sub-display rows only through
  a visible track, rows placed at their entity) over
  ``replay_entity_metrics.compute_entity_metrics``;
* species precision / recall: over the distinct species labels surfaced
  (non-species labels such as "Silence" are counted, not scored as species);
* survey-render species recall (redefined in the Wave 1 review): species
  recall over every label the scheduled long *survey* renders themselves
  named, whether or not that label ended up on a surfaced detection. The
  plan's intent is "the scheduled long survey render must not lose recall vs
  baseline"; the Wave 0 definition (surfaced detections whose stored label
  came from a survey clip) instead measured how often event clips *replaced*
  survey labels, which falls to 0 by design once event clips label first.
  Sources:
  - sidecar: each ``classifier_render`` manifest whose ``clip_kind`` is
    ``survey`` or absent (absent = survey per
    ``docs/localization_solve_contract.md``): its ``birdnet.label`` and every
    ``birdnet.segment_rows[].label``;
  - every stored detection (surfaced or not) whose clip kind is survey
    (sidecar: its manifest's; Python direct: ``feature_summary.classifier_clip_kind``
    ``survey`` or absent): its label and its ``timed_labels`` labels. With
    event clips on, Python direct keeps a low-priority survey product per
    analysis window (``core/onset_survey_classification.py``) for exactly
    this reason;
  - Python direct's survey products, also read from
    ``FusionMetrics.survey_classification_label_counts``: an entity absorbs a
    survey detection of a bird already on the map, so it is often not stored.
  The Wave 0 definition is still reported as
  ``survey_labelled_detection_species_recall``. A Wave 0 baseline scored by
  the old definition is never above the new one for the same run (every
  surfaced survey-labelled row's label is a survey render label), so
  comparing a new score against it is not lenient toward regressions in the
  renders that were already scored.

Sidecar detections take their clip kind from their manifest
(``feature_summary.rust_manifest_id``); a detection whose manifest was not
collected is counted as unresolved and left out of the survey metrics.
Python direct detections carry ``feature_summary.classifier_clip_kind`` when
a non-survey clip produced them.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.calibration.ground_truth_events import parse_ground_truth_events, site_frame_from_manifest
from minimappr.api.classifier_render_clip_contract import ClassifierClipKind
from minimappr.core.onset_cluster_attribution import NON_SPECIES_LABELS
from minimappr.sim.server_track_gate import (
    FIXTURE_SCENE_EXPECTATIONS,
    score_raw_replay,
    surfaced_detections,
)
from minimappr.sim.sim_scenario_scoring import load_bundle_with_echo_truth
from minimappr.sim.use_case_gate_results import GateCriterion, gate_scenario_results_directory

BIRD_CHORUS_GATE_NAME = "bird_chorus"
INDIVIDUAL_RECALL_METRIC = "localized_and_classified_individual_recall"
LABEL_SWAP_METRIC = "label_swap_count"
DUPLICATE_ENTITY_METRIC = "duplicate_entities"
SURVEY_RENDER_RECALL_METRIC = "survey_render_species_recall"
SURVEY_LABELLED_DETECTION_RECALL_METRIC = "survey_labelled_detection_species_recall"
TIMED_LABELS_FEATURE_KEY = "timed_labels"
DETECTION_CLIP_KIND_FEATURE_KEY = "classifier_clip_kind"
RUST_MANIFEST_ID_FEATURE_KEY = "rust_manifest_id"
SURVEY_CLIP_KIND = ClassifierClipKind.SURVEY.value
# The flags-off run on the final shipped defaults, scored with the current
# survey-render definition. The wave0-baseline rows used the narrower Wave 0
# definition (never above the current one), so they set the bar too low.
DEFAULT_BASELINE_RUN_LABEL = "final-shipped-defaults"


@dataclass(frozen=True, slots=True)
class BirdChorusFlipCriteria:
    """Wave 1's flip bar on the four-bird scene (plan, Wave 1 "Flip if gate passes")."""

    min_individual_recall: float = 0.75
    max_label_swaps: int = 0
    max_duplicate_entities: int = 0


@dataclass
class ChorusReplayCapture:
    rows: list[dict]
    visible_track_ids: list[str]
    entity_ids: dict[str, str] = field(default_factory=dict)
    entity_ids_by_track: dict[str, str] = field(default_factory=dict)
    entity_positions_m: dict[str, list[float]] = field(default_factory=dict)
    clip_kind_by_manifest_id: dict[str, str] = field(default_factory=dict)
    # Labels each survey-kind sidecar classifier_render named (top label + segment rows).
    survey_labels_by_manifest_id: dict[str, list[str]] = field(default_factory=dict)
    # Labels Python direct's survey classifications named (FusionMetrics
    # survey_classification_label_counts), stored as a detection or not.
    python_survey_classification_labels: list[str] = field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "ChorusReplayCapture":
        # Captures recorded before the survey label fields existed re-score
        # with no sidecar survey labels (their survey metric then counts stored rows only).
        return cls(
            **{item.name: copy.deepcopy(payload[item.name]) for item in dataclasses.fields(cls) if item.name in payload}
        )


def detections_on_bundle_clock(detections: Iterable[dict], packet_time_shift_ns: int) -> list[dict]:
    """Stored detections carry replay-clock times; ground truth is on the bundle clock."""
    shifted = []
    for detection in detections:
        row = copy.deepcopy(detection)
        if row.get("timestamp_ns") is not None:
            row["timestamp_ns"] = int(row["timestamp_ns"]) - int(packet_time_shift_ns)
        shifted.append(row)
    return shifted


def entity_maps_from_listing(
    entities: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, str], dict[str, list[float]]]:
    """(canonical detection -> entity, bound track -> entity, entity -> drawn position)
    from ``GET /api/v1/entities`` rows (same maps the S gate reads from the registry)."""
    by_detection: dict[str, str] = {}
    by_track: dict[str, str] = {}
    positions: dict[str, list[float]] = {}
    for entity in entities:
        entity_id = str(entity["id"])
        if entity.get("canonical_detection_id"):
            by_detection[str(entity["canonical_detection_id"])] = entity_id
        if entity.get("track_id"):
            by_track[str(entity["track_id"])] = entity_id
        if entity.get("position_m") is not None:
            positions[entity_id] = [float(value) for value in entity["position_m"]]
    return by_detection, by_track, positions


def clip_kind_by_manifest_id(manifests: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """``classifier_render`` manifest id -> its clip kind (absent on the wire = survey)."""
    kinds: dict[str, str] = {}
    for manifest in manifests:
        if manifest.get("manifest_type") != "classifier_render":
            continue
        render = manifest.get("classifier_render") or {}
        kinds[str(manifest["manifest_id"])] = str(render.get("clip_kind") or SURVEY_CLIP_KIND)
    return kinds


def survey_labels_by_manifest_id(manifests: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Survey-kind ``classifier_render`` manifest id -> every label it named
    (``birdnet.label`` and ``birdnet.segment_rows[].label``; abstentions dropped)."""
    labels_by_manifest: dict[str, list[str]] = {}
    for manifest in manifests:
        if manifest.get("manifest_type") != "classifier_render":
            continue
        render = manifest.get("classifier_render") or {}
        if str(render.get("clip_kind") or SURVEY_CLIP_KIND) != SURVEY_CLIP_KIND:
            continue
        birdnet = manifest.get("birdnet") or {}
        named = [birdnet.get("label"), *((row or {}).get("label") for row in birdnet.get("segment_rows") or ())]
        labels_by_manifest[str(manifest["manifest_id"])] = [str(label) for label in named if label]
    return labels_by_manifest


def survey_classification_labels(capture: "ChorusReplayCapture") -> list[str]:
    """Every label a survey-kind classification named (module docstring, survey-render recall)."""
    labels = [label for named in capture.survey_labels_by_manifest_id.values() for label in named]
    labels.extend(capture.python_survey_classification_labels)
    for row in capture.rows:
        if detection_clip_kind(row, capture.clip_kind_by_manifest_id) != SURVEY_CLIP_KIND:
            continue
        # A sidecar row's label may be a secondary score of its render, not a
        # segment top label, so stored rows count too (surfaced or not).
        features = row.get("feature_summary") or {}
        labels.append(str(row.get("label")))
        labels.extend(str(timed["label"]) for timed in features.get(TIMED_LABELS_FEATURE_KEY) or () if timed.get("label"))
    return labels


def detection_clip_kind(detection: Mapping[str, Any], kinds_by_manifest_id: Mapping[str, str]) -> str | None:
    """Clip kind of the audio that labelled ``detection``; None when its sidecar manifest is unknown."""
    features = detection.get("feature_summary") or {}
    manifest_id = features.get(RUST_MANIFEST_ID_FEATURE_KEY)
    if manifest_id:
        return kinds_by_manifest_id.get(str(manifest_id))
    return str(features.get(DETECTION_CLIP_KIND_FEATURE_KEY) or SURVEY_CLIP_KIND)


def load_chorus_bundle(bundle_path: Path) -> CalibrationBundle:
    """The bundle with echo ground truth and the S gate's fixture-scene expectations
    (exact labels, 2 s association slop); ``server_track_gate.gate_expectations``
    adds the 5 m horizontal association radius when scoring."""
    bundle = load_bundle_with_echo_truth(bundle_path)
    return dataclasses.replace(bundle, expectations=copy.deepcopy(FIXTURE_SCENE_EXPECTATIONS))


def scene_truth_species(bundle: CalibrationBundle) -> dict[str, frozenset[str]]:
    """Species key (the pipeline label of each real caller) -> labels scored as correct."""
    events = parse_ground_truth_events(bundle.events, site_frame_from_manifest(bundle.manifest))
    truth: dict[str, frozenset[str]] = {}
    for event in events:
        if event.is_echo_source:
            continue
        truth[event.label] = truth.get(event.label, frozenset()) | event.accepted_labels
    return truth


def is_species_label(label: Any) -> bool:
    return bool(label) and str(label).strip().lower() not in NON_SPECIES_LABELS


def species_precision_recall(labels: Sequence[str], truth: Mapping[str, frozenset[str]]) -> dict[str, Any]:
    """Distinct-label species precision and recall, plus per-detection label precision."""
    species_labels = [str(label) for label in labels if is_species_label(label)]
    accepted = frozenset().union(*truth.values()) if truth else frozenset()
    distinct_predicted = set(species_labels)
    correct_predicted = {label for label in distinct_predicted if label in accepted}
    recalled_species = {key for key, labels_for_key in truth.items() if labels_for_key & distinct_predicted}
    return {
        "species_precision": len(correct_predicted) / len(distinct_predicted) if distinct_predicted else None,
        "species_recall": len(recalled_species) / len(truth) if truth else None,
        "detection_label_precision": (
            sum(1 for label in species_labels if label in accepted) / len(species_labels) if species_labels else None
        ),
        "species_detection_count": len(species_labels),
        "non_species_detection_count": sum(1 for label in labels if not is_species_label(label)),
        "predicted_species": sorted(distinct_predicted),
        "recalled_species": sorted(recalled_species),
        "true_species": sorted(truth),
    }


def score_bird_chorus_capture(bundle: CalibrationBundle, capture: ChorusReplayCapture) -> dict[str, Any]:
    """Every gate metric for one replay (flat dict: ``GateCriterion`` reads it by name)."""
    raw = {
        "rows": capture.rows,
        "visible_track_ids": capture.visible_track_ids,
        "entity_ids": capture.entity_ids,
        "entity_ids_by_track": capture.entity_ids_by_track,
        "entity_positions_m": capture.entity_positions_m,
    }
    metrics = score_raw_replay(bundle.manifest.get("scenario_name", ""), bundle, raw)
    surfaced = surfaced_detections(
        capture.rows,
        visible_track_ids=set(capture.visible_track_ids),
        entity_ids=capture.entity_ids,
        entity_ids_by_track=capture.entity_ids_by_track,
        entity_positions_m=capture.entity_positions_m,
    )
    truth = scene_truth_species(bundle)
    metrics.update(species_precision_recall([str(row.get("label")) for row in surfaced], truth))
    kinds = [detection_clip_kind(row, capture.clip_kind_by_manifest_id) for row in surfaced]
    survey_labelled_rows = [str(row.get("label")) for row, kind in zip(surfaced, kinds) if kind == SURVEY_CLIP_KIND]
    metrics[SURVEY_LABELLED_DETECTION_RECALL_METRIC] = species_precision_recall(survey_labelled_rows, truth)[
        "species_recall"
    ]
    metrics["survey_render_detection_count"] = len(survey_labelled_rows)
    survey_labels = survey_classification_labels(capture)
    survey = species_precision_recall(survey_labels, truth)
    metrics[SURVEY_RENDER_RECALL_METRIC] = survey["species_recall"]
    metrics["survey_render_species_precision"] = survey["species_precision"]
    metrics["survey_render_label_count"] = len(survey_labels)
    metrics["survey_render_manifest_count"] = len(capture.survey_labels_by_manifest_id)
    metrics["clip_kind_unresolved_detection_count"] = sum(1 for kind in kinds if kind is None)
    return metrics


def bird_chorus_criteria(
    *, is_flip_bar_scene: bool, survey_render_baseline: float, flip: BirdChorusFlipCriteria = BirdChorusFlipCriteria()
) -> list[GateCriterion]:
    """Survey-render recall must hold its baseline on every scene; the flip bar
    (recall, swaps, duplicates) applies to the four-bird scene."""
    criteria = [
        GateCriterion("survey_render_recall_not_below_baseline", SURVEY_RENDER_RECALL_METRIC, ">=", survey_render_baseline)
    ]
    if is_flip_bar_scene:
        criteria = [
            GateCriterion("individual_recall", INDIVIDUAL_RECALL_METRIC, ">=", flip.min_individual_recall),
            GateCriterion("zero_label_swaps", LABEL_SWAP_METRIC, "<=", flip.max_label_swaps),
            GateCriterion("zero_duplicate_entities", DUPLICATE_ENTITY_METRIC, "<=", flip.max_duplicate_entities),
            *criteria,
        ]
    return criteria


class SurveyRenderBaselineUnavailable(LookupError):
    """No usable recorded survey-render baseline for a run that must compare against one."""


def load_recorded_survey_render_baseline(
    results_root: Path,
    *,
    scenario: str,
    backend: str,
    classifier_mode: str,
    run_label: str = DEFAULT_BASELINE_RUN_LABEL,
) -> float | None:
    """Survey-render recall of the latest recorded ``run_label`` result for
    (scenario, backend, classifier); None when none is recorded. A latest
    record without a value raises: reading it as "no baseline" would let the
    next run set the bar at 0."""
    matches = []
    scenario_directory = gate_scenario_results_directory(BIRD_CHORUS_GATE_NAME, scenario, results_root)
    for path in sorted(scenario_directory.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("scenario"), record.get("backend"), record.get("classifier_mode"), record.get("run_label")) == (
            scenario,
            backend,
            classifier_mode,
            run_label,
        ):
            matches.append((record, path))
    if not matches:
        return None
    latest, latest_path = max(matches, key=lambda match: match[0].get("recorded_at_utc") or "")
    value = (latest.get("metrics") or {}).get(SURVEY_RENDER_RECALL_METRIC)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SurveyRenderBaselineUnavailable(f"{latest_path} has no {SURVEY_RENDER_RECALL_METRIC} value")
    return float(value)
