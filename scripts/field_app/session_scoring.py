"""Match phone detections and couple bearings to played clips, and score them.

A detection's ``session_time_s`` is the session time of the first sample of
the classified window (Phase A ``ClassificationWindowReady``), so the window
covers [t, t + classification_window_s]. It is assigned to the played clip
its window overlaps most, after widening each clip by the match tolerance
plus the clock-offset uncertainty. With the default 4 s gap and 3 s window,
no window can overlap two clips.

A couple bearing's ``session_time_s`` is the call's centre, a point in time,
so it is assigned to the slack-widened clip span that contains it (its
``call_onset_session_time`` instead, when a round-2 picture carries one).
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from birdnet_v3_label_lookup import BirdnetV3LabelTable, normalise_species_name
from couple_bearing_geometry import (
    DEFAULT_PLACEMENT_TOLERANCE_DEG, END_FIRE_PLACEMENTS, PLACEMENT_BROADSIDE, TrueCoupleGeometry, classify_speaker_placement,
    score_couple_bearing, true_couple_geometry,
)
from session_clock_mapping import ClockOffsetEstimate
from session_picture_parsing import ClassifierHealth, PictureCoupleBearing, PictureDetection

DEFAULT_CLASSIFICATION_WINDOW_S = 3.0
DEFAULT_MATCH_TOLERANCE_S = 1.0
DEFAULT_OFFSET_SEARCH_STEP_S = 0.1
ROLE_BIRD = "bird"


@dataclass(frozen=True)
class PlayedClip:
    index: int
    file: str
    role: str
    mac_start_s: float
    mac_end_s: float
    expected_common_name: str | None
    expected_scientific_name: str | None
    expected_label_id: int | None
    # Call-level truth (call_spacing clips); None for species-only clips.
    expected_call_count: int | None = None
    expected_call_onsets_s: tuple[float, ...] | None = None  # seconds from clip start
    expected_call_species: tuple[str, ...] | None = None
    expected_call_label_ids: tuple[int | None, ...] | None = None


def _optional_tuple(value, item_type) -> tuple | None:
    return None if value is None else tuple(None if item is None else item_type(item) for item in value)


def played_clips_from_log(records: list[dict]) -> list[PlayedClip]:
    return [
        PlayedClip(
            index=record["index"],
            file=record["file"],
            role=record.get("role", ROLE_BIRD),
            mac_start_s=float(record["mac_start_s"]),
            mac_end_s=float(record["mac_end_s"]),
            expected_common_name=record.get("expected_common_name"),
            expected_scientific_name=record.get("expected_scientific_name"),
            expected_label_id=record.get("expected_label_id"),
            expected_call_count=record.get("expected_call_count"),
            expected_call_onsets_s=_optional_tuple(record.get("expected_call_onsets_s"), float),
            expected_call_species=_optional_tuple(record.get("expected_call_species"), str),
            expected_call_label_ids=_optional_tuple(record.get("expected_call_label_ids"), int),
        )
        for record in records
        if record.get("type") == "clip"
    ]


def detection_matches_species(
    detection_label_id: int | None,
    detection_names: tuple[str | None, ...],
    clip: PlayedClip,
    label_table: BirdnetV3LabelTable | None,
) -> bool:
    """label_id when both sides have one; otherwise normalised common/scientific names.
    A multi-species clip (call_spacing alternation) accepts any of its species."""
    # Compare ids only when every expected species has one; otherwise an
    # unresolved alternation species would be rejected instead of name-matched.
    if clip.expected_call_species is not None:
        expected_label_ids = tuple(clip.expected_call_label_ids or ()) or (None,)
    else:
        expected_label_ids = (clip.expected_label_id,)
    if detection_label_id is not None and None not in expected_label_ids:
        return detection_label_id in expected_label_ids
    names = set(filter(None, (normalise_species_name(name) for name in detection_names)))
    if label_table is not None and detection_label_id is not None:
        label = label_table.by_id(detection_label_id)
        if label is not None:
            names |= {normalise_species_name(label.common_name_en), normalise_species_name(label.scientific_name)}
    expected = {normalise_species_name(clip.expected_common_name), normalise_species_name(clip.expected_scientific_name)}
    expected |= {normalise_species_name(name) for name in clip.expected_call_species or ()}
    expected -= {""}
    return bool(names & expected)


@dataclass(frozen=True)
class MatchSettings:
    classification_window_s: float = DEFAULT_CLASSIFICATION_WINDOW_S
    match_tolerance_s: float = DEFAULT_MATCH_TOLERANCE_S


def assign_to_clip(window_start_mac_s: float, window_s: float, clips: list[PlayedClip], slack_s: float) -> PlayedClip | None:
    """The clip whose slack-widened span overlaps [start, start + window] the most."""
    window_end = window_start_mac_s + window_s
    best_clip, best_overlap = None, 0.0
    for clip in clips:
        overlap = min(window_end, clip.mac_end_s + slack_s) - max(window_start_mac_s, clip.mac_start_s - slack_s)
        if overlap > best_overlap:
            best_clip, best_overlap = clip, overlap
    return best_clip


def assign_point_to_clip(mac_time_s: float, clips: list[PlayedClip], slack_s: float) -> PlayedClip | None:
    """The clip whose slack-widened span contains ``mac_time_s``; when two
    widened spans overlap, the one whose centre is nearer."""
    containing = [clip for clip in clips if clip.mac_start_s - slack_s <= mac_time_s <= clip.mac_end_s + slack_s]
    return min(containing, key=lambda clip: abs(mac_time_s - (clip.mac_start_s + clip.mac_end_s) / 2.0), default=None)


@dataclass
class PhoneScore:
    role: str
    node_id: int | None
    bird_clips_played: int = 0
    clips_with_any_detection: int = 0
    top1_hits: int = 0
    any_rank_hits: int = 0
    wrong_species_detections: int = 0
    unmatched_detections: int = 0
    ambience_detections: int = 0
    classifier: ClassifierHealth | None = None
    clip_outcomes: list[dict] = field(default_factory=list)

    @property
    def top1_hit_rate(self) -> float | None:
        return self.top1_hits / self.bird_clips_played if self.bird_clips_played else None

    @property
    def false_detections(self) -> int:
        return self.wrong_species_detections + self.unmatched_detections


def _detection_label(detection: PictureDetection, label_table: BirdnetV3LabelTable | None) -> str:
    if detection.common_name:
        return detection.common_name
    label = label_table.by_id(detection.label_id) if label_table else None
    return label.common_name_en if label else f"#{detection.label_id}"


def score_phone_detections(
    role: str,
    node_id: int | None,
    detections: list[PictureDetection],
    clips: list[PlayedClip],
    clock: ClockOffsetEstimate,
    settings: MatchSettings,
    label_table: BirdnetV3LabelTable | None,
    classifier: ClassifierHealth | None = None,
) -> PhoneScore:
    score = PhoneScore(role=role, node_id=node_id, classifier=classifier)
    slack_s = settings.match_tolerance_s + clock.half_width_s
    by_clip: dict[int, list[PictureDetection]] = defaultdict(list)
    for detection in detections:
        if detection.session_time_s is None:
            score.unmatched_detections += 1
            continue
        clip = assign_to_clip(clock.mac_time_s(detection.session_time_s), settings.classification_window_s, clips, slack_s)
        if clip is None:
            score.unmatched_detections += 1
        else:
            by_clip[clip.index].append(detection)
    for clip in clips:
        clip_detections = by_clip.get(clip.index, [])
        if clip.role != ROLE_BIRD:
            score.ambience_detections += len(clip_detections)
            continue
        score.bird_clips_played += 1
        outcome = {"clip_index": clip.index, "file": clip.file, "expected": clip.expected_common_name, "top1": None, "top1_score": None, "hit": False}
        if clip_detections:
            score.clips_with_any_detection += 1
            matches = [
                detection_matches_species(d.label_id, (d.common_name, d.scientific_name), clip, label_table) for d in clip_detections
            ]
            score.wrong_species_detections += matches.count(False)
            score.any_rank_hits += any(matches)
            top_index = max(range(len(clip_detections)), key=lambda i: clip_detections[i].score or 0.0)
            top = clip_detections[top_index]
            outcome.update(top1=_detection_label(top, label_table), top1_score=top.score, hit=matches[top_index])
            score.top1_hits += matches[top_index]
        score.clip_outcomes.append(outcome)
    return score


def refine_offset_by_alignment(
    detections: list[PictureDetection],
    clips: list[PlayedClip],
    clock: ClockOffsetEstimate,
    settings: MatchSettings,
    label_table: BirdnetV3LabelTable | None,
    search_half_width_s: float,
    step_s: float = DEFAULT_OFFSET_SEARCH_STEP_S,
) -> tuple[float, int]:
    """Cross-check of the bracket offset: the offset in ±search that makes the
    most detections land on a clip of their own species. Every offset inside
    the tolerance plateau scores the same, so the median of the best-scoring
    offsets is returned (the plateau centre), with that match count."""
    step_count = int(math.floor(search_half_width_s / step_s))
    matches_by_offset = {}
    for step_index in range(-step_count, step_count + 1):
        offset = clock.offset_s + step_index * step_s
        matched = 0
        for detection in detections:
            if detection.session_time_s is None:
                continue
            clip = assign_to_clip(detection.session_time_s + offset, settings.classification_window_s, clips, settings.match_tolerance_s)
            if clip is not None and clip.role == ROLE_BIRD and detection_matches_species(
                detection.label_id, (detection.common_name, detection.scientific_name), clip, label_table
            ):
                matched += 1
        matches_by_offset[offset] = matched
    best_matches = max(matches_by_offset.values())
    if best_matches == 0:
        return clock.offset_s, 0
    return statistics.median(offset for offset, matched in matches_by_offset.items() if matched == best_matches), best_matches


@dataclass(frozen=True)
class GeometryInput:
    """Taped positions keyed by node id (resolved from phone roles by the caller)."""

    positions_by_node_id: dict[int, tuple[float, float]]
    speaker_xy: tuple[float, float]
    speed_of_sound_m_per_s: float
    sigma_multiple: float
    placement_tolerance_deg: float = DEFAULT_PLACEMENT_TOLERANCE_DEG


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def coarse_side_summary(scored_rows: list[dict]) -> dict:
    """Bench side check: with the speaker on the phone line beyond one end,
    nearer_node and the sign of τ must both point at that end. Broadside
    rows only report the cone median (should sit near 90°). Not an accuracy
    score."""
    placements = sorted({row["speaker_placement"] for row in scored_rows})
    end_fire = [row for row in scored_rows if row["speaker_placement"] in END_FIRE_PLACEMENTS]
    broadside = [row for row in scored_rows if row["speaker_placement"] == PLACEMENT_BROADSIDE]
    summary: dict = {
        "placement_counts": {placement: sum(row["speaker_placement"] == placement for row in scored_rows) for placement in placements},
        "end_fire_bearings": len(end_fire),
    }
    if end_fire:
        both = [row["nearer_node_correct"] is True and row["tau_sign_correct"] is True for row in end_fire]
        summary.update(
            nearer_node_correct=sum(row["nearer_node_correct"] is True for row in end_fire),
            tau_sign_correct=sum(row["tau_sign_correct"] is True for row in end_fire),
            both_correct=sum(both),
            end_fire_side_ok=all(both),
        )
    if broadside:
        summary["broadside_bearings"] = len(broadside)
        summary["broadside_median_reported_cone_deg"] = statistics.median(row["reported_cone_deg"] for row in broadside)
    return summary


def score_bearings(
    bearings: list[PictureCoupleBearing],
    clips: list[PlayedClip],
    clock: ClockOffsetEstimate | None,
    geometry: GeometryInput,
    settings: MatchSettings,
    label_table: BirdnetV3LabelTable | None,
) -> dict:
    rows = []
    for bearing in bearings:
        if bearing.cone_angle_rad is None or bearing.node_a not in geometry.positions_by_node_id or bearing.node_b not in geometry.positions_by_node_id:
            rows.append({"skipped": "missing cone angle or unknown node ids", "node_a": bearing.node_a, "node_b": bearing.node_b})
            continue
        truth: TrueCoupleGeometry = true_couple_geometry(
            geometry.positions_by_node_id[bearing.node_a], geometry.positions_by_node_id[bearing.node_b], geometry.speaker_xy, geometry.speed_of_sound_m_per_s
        )
        nearer_is_b = None if bearing.nearer_node is None else bearing.nearer_node == bearing.node_b
        placement = classify_speaker_placement(
            geometry.positions_by_node_id[bearing.node_a], geometry.positions_by_node_id[bearing.node_b], geometry.speaker_xy,
            math.radians(geometry.placement_tolerance_deg),
        )
        tau_sign_correct = None
        if bearing.tdoa_s is not None and _sign(truth.tdoa_s) != 0:
            tau_sign_correct = _sign(bearing.tdoa_s) == _sign(truth.tdoa_s)
        error = score_couple_bearing(
            bearing.cone_angle_rad, bearing.cone_sigma_rad, truth, geometry.speed_of_sound_m_per_s,
            bearing.tdoa_s, bearing.tdoa_sigma_s, bearing.baseline_m, nearer_is_b, geometry.sigma_multiple,
        )
        clip = None
        # Round-2 bearings carry the call onset; older ones only the centre.
        if clock is not None and bearing.call_time_s() is not None:
            slack_s = settings.match_tolerance_s + clock.half_width_s
            clip = assign_point_to_clip(clock.mac_time_s(bearing.call_time_s()), clips, slack_s)
        species_correct = None
        if clip is not None and clip.role == ROLE_BIRD and bearing.label_id is not None:
            species_correct = detection_matches_species(bearing.label_id, (), clip, label_table)
        rows.append({
            "call_id": bearing.call_id, "node_a": bearing.node_a, "node_b": bearing.node_b, "clip": clip.file if clip else None,
            "species_correct": species_correct,
            "reported_cone_deg": math.degrees(bearing.cone_angle_rad),
            "reported_sigma_deg": None if bearing.cone_sigma_rad is None else math.degrees(bearing.cone_sigma_rad),
            # Headline: the range-difference angle the phone estimates.
            "true_cone_deg": math.degrees(truth.cone_angle_rad),
            "cone_error_deg": math.degrees(error.cone_angle_error_rad),
            "within_sigma": error.within_sigma,
            # Secondary: what a user reading the midpoint ray experiences.
            "true_midpoint_cone_deg": math.degrees(truth.midpoint_cone_angle_rad),
            "midpoint_cone_error_deg": math.degrees(error.midpoint_cone_angle_error_rad),
            "left_ray_error_deg": math.degrees(error.left_ray_error_rad),
            "right_ray_error_deg": math.degrees(error.right_ray_error_rad),
            "matched_ray": error.matched_ray, "true_side": error.true_side,
            "reported_tdoa_ms": None if bearing.tdoa_s is None else bearing.tdoa_s * 1e3,
            "true_tdoa_ms": truth.tdoa_s * 1e3,
            "tdoa_error_ms": None if error.tdoa_error_s is None else error.tdoa_error_s * 1e3,
            "tdoa_within_sigma": error.tdoa_within_sigma,
            "implied_far_field_cone_deg": None if error.implied_far_field_angle_rad is None else math.degrees(error.implied_far_field_angle_rad),
            "baseline_error_m": error.baseline_error_m, "true_baseline_m": truth.baseline_m,
            "nearer_node_correct": error.nearer_node_correct,
            "speaker_placement": placement, "tau_sign_correct": tau_sign_correct,
            "first_detected_onset_offset_s": bearing.first_detected_onset_offset_s,
        })
    scored = [row for row in rows if "skipped" not in row]

    def fraction(key: str) -> float | None:
        values = [row[key] for row in scored if row[key] is not None]
        return sum(values) / len(values) if values else None

    absolute_errors = [abs(row["cone_error_deg"]) for row in scored]
    absolute_midpoint_errors = [abs(row["midpoint_cone_error_deg"]) for row in scored]
    return {
        "bearing_count": len(bearings),
        "scored_count": len(scored),
        "median_abs_cone_error_deg": statistics.median(absolute_errors) if absolute_errors else None,
        "median_abs_midpoint_cone_error_deg": statistics.median(absolute_midpoint_errors) if absolute_midpoint_errors else None,
        "within_sigma_fraction": fraction("within_sigma"),
        "tdoa_within_sigma_fraction": fraction("tdoa_within_sigma"),
        "nearer_node_correct_fraction": fraction("nearer_node_correct"),
        "species_correct_fraction": fraction("species_correct"),
        "matched_ray_counts": {side: sum(row["matched_ray"] == side for row in scored) for side in ("left", "right")},
        "coarse_side": coarse_side_summary(scored),
        "rows": rows,
    }
