"""Per-emission scoring of one long-range ladder replay (pure: no app, no audio).

Both backends are reduced to the same observations on the bundle clock
(seconds from the bundle start):
- **triggers**: Rust sidecar, an event-triggered solve manifest (several
  manifests sharing one window centre are one trigger, as in the faint-call
  sweep); Python direct ingest, a frame its ingest answered ``triggered``;
- **solves**: sidecar, event-triggered ``localization_result`` manifests with a
  position (one per ``solve_id``); direct, stored localized detections (the
  only solve that path exposes). A solve with a cross-node pair is a
  cross-node solve, measured from the array centroid (no single observer,
  the tier scorer's rule); otherwise from its reporting node;
- **clips**: classifier inputs with a time span: sidecar ``classifier_render``
  manifests (clip start, else render start, to render end); direct detections'
  event clip span (``feature_summary.classifier_clip_start_ns`` /
  ``_end_ns``, stamped by the impulse family, ``core/impulse_detector_family.py``),
  else their report windows (a 30 s bucket, which is never "clipped").

Per emission: detected (a trigger in its association window), localized,
best bearing error and the position error of that solve, cross-node solve,
clipped (a clip no longer than ``impulse_clip_max_span_seconds`` containing its
first arrival) and labelled (``replay_tier_scoring.score_detection_tiers``
with exact labels from ``LadderSourceKind.accepted_labels`` on ground truth
moved to the arrival at the nearest node, since detections carry arrival time).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from minimappr.api.rust_localization_solve_contract import EVENT_TRIGGERED_ATTEMPT_KINDS
from minimappr.calibration.ground_truth_events import GroundTruthEvent, GroundTruthSpecies
from minimappr.core.impulse_detector_family import (
    CLASSIFIER_CLIP_END_FEATURE_KEY,
    CLASSIFIER_CLIP_KIND_FEATURE_KEY,
    CLASSIFIER_CLIP_START_FEATURE_KEY,
)
from minimappr.sim.long_range_ladder_config import SOURCE_KINDS_BY_NAME, LadderScoringConfig
from minimappr.sim.long_range_ladder_scenes import LadderBundle, LadderEmission
from minimappr.sim.replay_entity_metrics import angular_difference_deg, bearing_deg
from minimappr.sim.replay_gate_config import LABEL_MATCH_MODE_EXACT, TierScoringConfig
from minimappr.sim.replay_tier_scoring import detection_claims_range, score_detection_tiers

NANOSECONDS_PER_SECOND = 1_000_000_000
SECONDS_PER_HOUR = 3600.0
LOCALIZATION_RESULT_MANIFEST = "localization_result"
SRP_PHAT_RESOLVED_ALGORITHM = "srp_phat"
CLASSIFIER_RENDER_MANIFEST = "classifier_render"
REPORTING_MODALITY_LOCALIZED = "localized"
# What a solve asserts: a position, or only a direction (its point is a placeholder along it).
RANGE_MODE_POSITION = "position"
RANGE_MODE_BEARING_ONLY = "bearing_only"
SENSOR_NODE_SEPARATORS = (":", "-")
EVENT_TRIGGERED_ATTEMPT_KIND_VALUES = frozenset(str(kind.value) for kind in EVENT_TRIGGERED_ATTEMPT_KINDS)


@dataclass(frozen=True)
class TriggerObservation:
    time_seconds: float
    node_id: str


@dataclass(frozen=True)
class SolveObservation:
    time_seconds: float
    position_m: tuple[float, float, float]
    # None = cross-node solve, measured from the array centroid.
    observer_node_id: str | None
    cross_node: bool
    range_mode: str = RANGE_MODE_POSITION


@dataclass(frozen=True)
class ClipObservation:
    start_seconds: float
    end_seconds: float
    clip_kind: str | None


@dataclass(frozen=True)
class ReplayObservations:
    triggers: tuple[TriggerObservation, ...]
    solves: tuple[SolveObservation, ...]
    clips: tuple[ClipObservation, ...]
    # Stored detections with their bundle-clock time.
    detections_with_seconds: tuple[tuple[float, dict], ...]


@dataclass(frozen=True)
class EmissionScore:
    event_id: str
    kind_name: str
    distance_m: float
    target_snr_db: float
    measured_snr_db: float
    source_level_db_spl_at_1m: float
    source_recording: str | None
    detected: bool
    localized: bool
    bearing_correct: bool
    cross_node_solve: bool
    clipped: bool
    labelled: bool
    best_bearing_error_deg: float | None
    position_error_m: float | None


@dataclass(frozen=True)
class NoiseTailScore:
    kind_name: str
    exposure_seconds: float
    false_trigger_events: int
    false_target_label_detections: int

    @property
    def false_triggers_per_hour(self) -> float | None:
        return None if self.exposure_seconds <= 0.0 else self.false_trigger_events * SECONDS_PER_HOUR / self.exposure_seconds


def node_for_sensor(sensor_id: str, node_ids: Iterable[str]) -> str | None:
    for node_id in node_ids:
        if sensor_id == node_id or any(sensor_id.startswith(node_id + separator) for separator in SENSOR_NODE_SEPARATORS):
            return node_id
    return None


def _provenance(manifest: dict) -> dict:
    return (manifest.get("localization") or {}).get("solve_provenance") or {}


def _is_event_triggered(manifest: dict) -> bool:
    return str(_provenance(manifest).get("attempt_kind") or "") in EVENT_TRIGGERED_ATTEMPT_KIND_VALUES


def _manifest_is_cross_node(manifest: dict) -> bool:
    localization = manifest.get("localization") or {}
    if any(pair.get("is_cross_node") for pair in localization.get("pair_tdoas") or ()):
        return True
    provenance = _provenance(manifest)
    sensors = provenance.get("sensors") or []
    active = provenance.get("active_sensor_indices") or range(len(sensors))
    return len({sensors[index].get("node_id") for index in active if index < len(sensors)}) > 1


def _sidecar_solve_is_accepted(localization: dict, minimum_localization_confidence: float) -> bool:
    # The sidecar publishes every SRP solve, including ones the app then demotes
    # (low confidence / non-SRP fallback); Python direct only stores accepted ones.
    # Score both backends on what the app accepts.
    return (
        localization.get("resolved_algorithm") == SRP_PHAT_RESOLVED_ALGORITHM
        and float(localization["confidence"]) >= minimum_localization_confidence
    )


def _range_mode(position_m: Sequence[float], feature_summary: dict) -> str:
    detection = {"position_m": position_m, "feature_summary": feature_summary}
    return RANGE_MODE_POSITION if detection_claims_range(detection) else RANGE_MODE_BEARING_ONLY


def sidecar_observations(
    manifests: Sequence[dict],
    detections: Sequence[dict],
    to_bundle_seconds: Callable[[int], float],
    *,
    minimum_localization_confidence: float,
) -> ReplayObservations:
    trigger_node_by_centre_ns: dict[int, str] = {}
    solves_by_id: dict[str, SolveObservation] = {}
    clips: list[ClipObservation] = []
    for manifest in manifests:
        provenance = _provenance(manifest)
        localization = manifest.get("localization") or {}
        if _is_event_triggered(manifest):
            centre_ns = int(provenance.get("window_center_time_ns") or 0)
            trigger_node_by_centre_ns.setdefault(centre_ns, str(provenance.get("reporting_node_id") or ""))
            position_m = localization.get("position_m")
            if (
                manifest.get("manifest_type") == LOCALIZATION_RESULT_MANIFEST
                and position_m is not None
                and _sidecar_solve_is_accepted(localization, minimum_localization_confidence)
            ):
                cross_node = _manifest_is_cross_node(manifest)
                solve_id = str(provenance.get("solve_id") or len(solves_by_id))
                solves_by_id.setdefault(
                    solve_id,
                    SolveObservation(
                        time_seconds=to_bundle_seconds(centre_ns),
                        position_m=tuple(float(value) for value in position_m),
                        observer_node_id=None if cross_node else str(provenance.get("reporting_node_id") or ""),
                        cross_node=cross_node,
                        range_mode=_range_mode(
                            position_m,
                            {
                                "localization_range_projection_mode": localization.get("range_projection_mode"),
                                "localization_range_observability": localization.get("range_observability"),
                            },
                        ),
                    ),
                )
        render = manifest.get("classifier_render") or {}
        if manifest.get("manifest_type") == CLASSIFIER_RENDER_MANIFEST and render.get("render_end_ns") is not None:
            start_ns = render.get("clip_start_ns") or render.get("render_start_ns")
            if start_ns is not None:
                clips.append(
                    ClipObservation(to_bundle_seconds(int(start_ns)), to_bundle_seconds(int(render["render_end_ns"])), render.get("clip_kind"))
                )
    triggers = tuple(
        TriggerObservation(to_bundle_seconds(centre_ns), node_id) for centre_ns, node_id in sorted(trigger_node_by_centre_ns.items())
    )
    return ReplayObservations(
        triggers=triggers,
        solves=tuple(sorted(solves_by_id.values(), key=lambda solve: solve.time_seconds)),
        clips=tuple(clips),
        detections_with_seconds=_detections_with_seconds(detections, to_bundle_seconds),
    )


def _detections_with_seconds(detections: Sequence[dict], to_bundle_seconds: Callable[[int], float]) -> tuple[tuple[float, dict], ...]:
    return tuple((to_bundle_seconds(int(detection["timestamp_ns"])), detection) for detection in detections)


def _detection_sensor_nodes(detection: dict, node_ids: Sequence[str]) -> set[str]:
    sensor_ids = {*(detection.get("source_sensors") or ()), *(detection.get("tdoa_s") or {}).keys()}
    if detection.get("reference_sensor"):
        sensor_ids.add(detection["reference_sensor"])
    return {node for node in (node_for_sensor(sensor_id, node_ids) for sensor_id in sensor_ids) if node is not None}


def direct_observations(
    upload_receipts: Sequence, detections: Sequence[dict], node_ids: Sequence[str], to_bundle_seconds: Callable[[int], float]
) -> ReplayObservations:
    triggers = sorted(
        (
            TriggerObservation(to_bundle_seconds(int(frame["start_time_ns"])), receipt.node_id)
            for receipt in upload_receipts
            for frame in receipt.frame_results
            if frame.get("triggered")
        ),
        key=lambda trigger: trigger.time_seconds,
    )
    solves = []
    clips = []
    for detection in detections:
        features = detection.get("feature_summary") or {}
        if features.get(CLASSIFIER_CLIP_START_FEATURE_KEY) is not None and features.get(CLASSIFIER_CLIP_END_FEATURE_KEY) is not None:
            clips.append(
                ClipObservation(
                    to_bundle_seconds(int(features[CLASSIFIER_CLIP_START_FEATURE_KEY])),
                    to_bundle_seconds(int(features[CLASSIFIER_CLIP_END_FEATURE_KEY])),
                    features.get(CLASSIFIER_CLIP_KIND_FEATURE_KEY),
                )
            )
        elif detection.get("report_window_start_ns") is not None and detection.get("report_window_end_ns") is not None:
            clips.append(
                ClipObservation(
                    to_bundle_seconds(int(detection["report_window_start_ns"])),
                    to_bundle_seconds(int(detection["report_window_end_ns"])),
                    None,
                )
            )
        if detection.get("reporting_modality") != REPORTING_MODALITY_LOCALIZED or detection.get("position_m") is None:
            continue
        cross_node = len(_detection_sensor_nodes(detection, node_ids)) > 1
        solves.append(
            SolveObservation(
                time_seconds=to_bundle_seconds(int(detection["timestamp_ns"])),
                position_m=tuple(float(value) for value in detection["position_m"]),
                observer_node_id=None if cross_node else str(detection.get("source_node_id") or ""),
                cross_node=cross_node,
                range_mode=_range_mode(detection["position_m"], features),
            )
        )
    return ReplayObservations(
        triggers=tuple(triggers),
        solves=tuple(solves),
        clips=tuple(clips),
        detections_with_seconds=_detections_with_seconds(detections, to_bundle_seconds),
    )


def _association_window(emission: LadderEmission, scoring: LadderScoringConfig) -> tuple[float, float]:
    return (
        emission.first_arrival_seconds - scoring.association_before_seconds,
        emission.last_arrival_end_seconds + scoring.association_after_seconds,
    )


def solves_for_emission(
    observations: ReplayObservations, emission: LadderEmission, scoring: LadderScoringConfig
) -> list[SolveObservation]:
    window_start, window_end = _association_window(emission, scoring)
    return [solve for solve in observations.solves if window_start <= solve.time_seconds <= window_end]


def solve_errors(bundle: LadderBundle, emission: LadderEmission, solve: SolveObservation) -> tuple[float, float]:
    observer_m = (
        np.asarray(bundle.node_positions_m[solve.observer_node_id], dtype=np.float64)
        if solve.observer_node_id in bundle.node_positions_m
        else bundle.array_centroid_m
    )
    truth_m = np.asarray(emission.position_m, dtype=np.float64)
    claimed_m = np.asarray(solve.position_m, dtype=np.float64)
    bearing_error = angular_difference_deg(bearing_deg(observer_m, claimed_m), bearing_deg(observer_m, truth_m))
    return bearing_error, float(np.linalg.norm((claimed_m - truth_m)[:2]))


def arrival_ground_truth_events(bundle: LadderBundle, packet_time_shift_ns: int) -> list[GroundTruthEvent]:
    """Ground truth on the replay clock, each window moved from emission to
    arrival (first arrival to last arrival end), with the kind's accepted labels."""
    events = []
    for emission in bundle.emissions:
        kind = SOURCE_KINDS_BY_NAME[emission.kind_name]
        start_ns = bundle.bundle_start_ns + packet_time_shift_ns + int(emission.first_arrival_seconds * NANOSECONDS_PER_SECOND)
        end_ns = bundle.bundle_start_ns + packet_time_shift_ns + int(emission.last_arrival_end_seconds * NANOSECONDS_PER_SECOND)
        events.append(
            GroundTruthEvent(
                event_id=emission.event_id,
                individual_id=emission.individual_id,
                label=emission.kind_name,
                label_category=kind.label_category,
                species=[GroundTruthSpecies(label=label, label_category=kind.label_category) for label in sorted(kind.accepted_labels)],
                start_ns=start_ns,
                end_ns=end_ns,
                waypoints_local_m=[(start_ns, np.asarray(emission.position_m, dtype=np.float64))],
            )
        )
    return events


def canonical_label(label: object) -> str | None:
    """Classifier labels as the rules engine matches them (``core/rules.py``
    lowercases): stored labels keep the classifier's case ("Gunshot, gunfire",
    "Coyote") while the accepted-label sets are lowercase."""
    return label.strip().casefold() if isinstance(label, str) else None


def labelled_event_ids(bundle: LadderBundle, detections: Sequence[dict], packet_time_shift_ns: int, scoring: LadderScoringConfig) -> set[str]:
    report = score_detection_tiers(
        [{**detection, "label": canonical_label(detection.get("label"))} for detection in detections],
        arrival_ground_truth_events(bundle, packet_time_shift_ns),
        TierScoringConfig(
            association_time_slop_seconds=scoring.label_association_slop_seconds,
            bearing_correct_max_error_deg=scoring.bearing_correct_max_error_deg,
            label_match_mode=LABEL_MATCH_MODE_EXACT,
        ),
        observer_positions_m={node_id: np.asarray(position) for node_id, position in bundle.node_positions_m.items()},
        array_centroid_m=bundle.array_centroid_m,
    )
    return {result.event_id for result in report.emission_results if result.classified}


def score_emissions(
    bundle: LadderBundle, observations: ReplayObservations, labelled: set[str], scoring: LadderScoringConfig
) -> list[EmissionScore]:
    scores = []
    for emission in bundle.emissions:
        window_start, window_end = _association_window(emission, scoring)
        solves = solves_for_emission(observations, emission, scoring)
        errors = [solve_errors(bundle, emission, solve) for solve in solves]
        best = min(errors, default=None)
        clipped = any(
            clip.start_seconds <= emission.first_arrival_seconds <= clip.end_seconds
            and clip.end_seconds - clip.start_seconds <= scoring.impulse_clip_max_span_seconds
            for clip in observations.clips
        )
        scores.append(
            EmissionScore(
                event_id=emission.event_id,
                kind_name=emission.kind_name,
                distance_m=emission.distance_m,
                target_snr_db=emission.target_snr_db,
                measured_snr_db=emission.measured_snr_db,
                source_level_db_spl_at_1m=emission.source_level_db_spl_at_1m,
                source_recording=emission.source_recording,
                detected=any(window_start <= trigger.time_seconds <= window_end for trigger in observations.triggers),
                localized=bool(solves),
                bearing_correct=best is not None and best[0] <= scoring.bearing_correct_max_error_deg,
                cross_node_solve=any(solve.cross_node for solve in solves),
                clipped=clipped,
                labelled=emission.event_id in labelled,
                best_bearing_error_deg=None if best is None else best[0],
                position_error_m=None if best is None else best[1],
            )
        )
    return scores


def merged_trigger_event_count(trigger_times_seconds: Iterable[float], merge_seconds: float) -> int:
    """Triggers (any node) closer than ``merge_seconds`` to the previous one belong to the same event."""
    count = 0
    previous = None
    for time_seconds in sorted(trigger_times_seconds):
        if previous is None or time_seconds - previous > merge_seconds:
            count += 1
        previous = time_seconds
    return count


def score_noise_tail(
    bundle: LadderBundle, observations: ReplayObservations, target_labels: frozenset[str], scoring: LadderScoringConfig
) -> NoiseTailScore:
    tail_start = bundle.noise_tail_start_seconds(scoring.noise_tail_exclusion_seconds)
    tail_end = bundle.capture_seconds

    def in_tail(seconds: float) -> bool:
        return tail_start <= seconds <= tail_end

    return NoiseTailScore(
        kind_name=bundle.kind_name,
        exposure_seconds=max(0.0, tail_end - tail_start),
        false_trigger_events=merged_trigger_event_count(
            (trigger.time_seconds for trigger in observations.triggers if in_tail(trigger.time_seconds)),
            scoring.false_trigger_merge_seconds,
        ),
        false_target_label_detections=sum(
            1 for seconds, detection in observations.detections_with_seconds if in_tail(seconds) and canonical_label(detection.get("label")) in target_labels
        ),
    )
