"""Call-level scoring: the host's ``calls[]`` and the couple bearings per call,
against the clips played (round-2 contract, all keys optional).

Per clip and per phone it counts the calls whose onset lands in the clip,
against ``expected_call_count`` when the clip has call-level truth
(``--sources call_spacing``), and counts bearings per call (target ≤ 1).
With truth onsets it also assigns each observed call / bearing to the
nearest expected call, so a duplicate bearing on one physical call shows up
even when the clip-level count looks right.

Playback lag: ``mac_start_s`` is logged just before ``afplay`` starts, and
afplay's start-up delay is not measured, so the expected onsets are shifted
by one per-clip lag, the median residual of every observed onset to its
nearest expected onset. That only works while the lag is below half the
onset interval; it is reported per clip so a bad fit is visible.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from session_clock_mapping import ClockOffsetEstimate
from session_picture_parsing import PictureCall, PictureCoupleBearing, PictureDetection
from session_scoring import ROLE_BIRD, PlayedClip, assign_point_to_clip

DEFAULT_MAXIMUM_ASSIGNMENT_TOLERANCE_S = 0.75
DEFAULT_TARGET_BEARINGS_PER_CALL = 1.0
ONSET_OFFSET_PERCENTILES = (10, 25, 50, 75, 90)


@dataclass(frozen=True)
class CallMatchSettings:
    # Nearest-expected-call assignment window: half the shortest onset
    # interval in the clip, capped at this (single-call clips use the cap).
    maximum_assignment_tolerance_s: float = DEFAULT_MAXIMUM_ASSIGNMENT_TOLERANCE_S
    target_bearings_per_call: float = DEFAULT_TARGET_BEARINGS_PER_CALL


def assignment_tolerance_s(expected_offsets_s: tuple[float, ...], settings: CallMatchSettings) -> float:
    spacings = [later - earlier for earlier, later in zip(expected_offsets_s, expected_offsets_s[1:])]
    return min([settings.maximum_assignment_tolerance_s] + [spacing / 2.0 for spacing in spacings])


def nearest_index(value: float, targets: list[float]) -> int:
    return min(range(len(targets)), key=lambda index: abs(value - targets[index]))


def estimate_playback_lag_s(observed_mac_s: list[float], expected_mac_s: list[float]) -> float | None:
    if not observed_mac_s or not expected_mac_s:
        return None
    return statistics.median(value - expected_mac_s[nearest_index(value, expected_mac_s)] for value in observed_mac_s)


def assign_to_expected(observed_mac_s: list[float], expected_mac_s: list[float], tolerance_s: float) -> list[int | None]:
    assignments = []
    for value in observed_mac_s:
        index = nearest_index(value, expected_mac_s)
        assignments.append(index if abs(value - expected_mac_s[index]) <= tolerance_s else None)
    return assignments


def onset_offset_distribution(bearings: list[PictureCoupleBearing]) -> dict:
    """``first_detected_onset_offset_s`` across bearings: where the first
    onset the solve found sat inside the clip, measured from the nominal clip
    start (should cluster near the 0.25 s pre-onset)."""
    values = sorted(bearing.first_detected_onset_offset_s for bearing in bearings if bearing.first_detected_onset_offset_s is not None)
    result: dict = {"count": len(values), "bearings_without_value": len(bearings) - len(values)}
    if not values:
        return result
    result.update(minimum_s=values[0], maximum_s=values[-1], mean_s=statistics.fmean(values), values_s=values)
    if len(values) >= 2:
        cut_points = statistics.quantiles(values, n=100, method="inclusive")
        result["percentiles_s"] = {f"p{percentile}": cut_points[percentile - 1] for percentile in ONSET_OFFSET_PERCENTILES}
    else:
        result["percentiles_s"] = {f"p{percentile}": values[0] for percentile in ONSET_OFFSET_PERCENTILES}
    return result


def earliest_window_start_by_call_id(detections: list[PictureDetection]) -> dict[int, float]:
    """Earliest detection window start per host call id: the time of a call
    with no onset (an anchorless call), as Kotlin's ``speciesRows`` uses."""
    earliest: dict[int, float] = {}
    for detection in detections:
        if detection.call_id is None or detection.session_time_s is None:
            continue
        current = earliest.get(detection.call_id)
        earliest[detection.call_id] = detection.session_time_s if current is None else min(current, detection.session_time_s)
    return earliest


def call_session_time_s(call: PictureCall, earliest_window_start_s: dict[int, float]) -> float | None:
    if call.onset_session_time_s is not None:
        return call.onset_session_time_s
    return None if call.call_id is None else earliest_window_start_s.get(call.call_id)


def score_calls(
    calls_by_role: dict[str, list[PictureCall]],
    node_id_by_role: dict[str, int],
    bearings: list[PictureCoupleBearing],
    clips: list[PlayedClip],
    clock: ClockOffsetEstimate,
    slack_s: float,
    settings: CallMatchSettings = CallMatchSettings(),
    detections: list[PictureDetection] = (),
) -> dict:
    """Point times (call onset, else the earliest window start among the
    call's ``detections``, else for bearings the centre) go to the
    slack-widened clip that contains them, as for bearings in session_scoring."""
    roles = sorted(calls_by_role)
    calls_in_clip: dict[tuple[str, int], list[tuple[float, PictureCall]]] = {}
    unmatched_by_role = {role: 0 for role in roles}
    earliest_window_start_s = earliest_window_start_by_call_id(list(detections))
    for role in roles:
        for call in calls_by_role[role]:
            session_s = call_session_time_s(call, earliest_window_start_s)
            mac_s = None if session_s is None else clock.mac_time_s(session_s)
            clip = None if mac_s is None else assign_point_to_clip(mac_s, clips, slack_s)
            if clip is None:
                unmatched_by_role[role] += 1
            else:
                calls_in_clip.setdefault((role, clip.index), []).append((mac_s, call))
    bearings_in_clip: dict[int, list[tuple[float, PictureCoupleBearing]]] = {}
    for bearing in bearings:
        time_s = bearing.call_time_s()
        clip = None if time_s is None else assign_point_to_clip(clock.mac_time_s(time_s), clips, slack_s)
        if clip is not None:
            bearings_in_clip.setdefault(clip.index, []).append((clock.mac_time_s(time_s), bearing))
    linked_bearing_ids = {call.bearing_call_id for role_calls in calls_by_role.values() for call in role_calls if call.bearing_call_id is not None}

    clip_rows = []
    for clip in clips:
        if clip.role != ROLE_BIRD:
            continue
        role_calls = {role: calls_in_clip.get((role, clip.index), []) for role in roles}
        clip_bearings = bearings_in_clip.get(clip.index, [])
        row: dict = {
            "clip_index": clip.index, "file": clip.file, "expected_call_count": clip.expected_call_count,
            "calls_by_role": {role: len(items) for role, items in role_calls.items()},
            # A phone's picture mirrors the host's calls; "heard" is the subset
            # that phone itself contributed a detection to.
            "heard_by_role": {
                role: sum(node_id_by_role.get(role) in call.node_ids for _, call in items) for role, items in role_calls.items()
            },
            "bearings": len(clip_bearings),
        }
        if clip.expected_call_count is not None:
            row["call_count_match_by_role"] = {role: count == clip.expected_call_count for role, count in row["calls_by_role"].items()}
        call_denominator = clip.expected_call_count or max(row["calls_by_role"].values(), default=0)
        row["bearings_per_call"] = len(clip_bearings) / call_denominator if call_denominator else None
        if clip.expected_call_onsets_s:
            expected_mac = [clip.mac_start_s + offset for offset in clip.expected_call_onsets_s]
            observed = [mac for items in role_calls.values() for mac, _ in items] + [mac for mac, _ in clip_bearings]
            lag_s = estimate_playback_lag_s(observed, expected_mac) or 0.0
            shifted = [value + lag_s for value in expected_mac]
            tolerance_s = assignment_tolerance_s(clip.expected_call_onsets_s, settings)
            per_call = [{"onset_offset_s": offset, "calls_by_role": {role: 0 for role in roles}, "bearings": 0} for offset in clip.expected_call_onsets_s]
            unassigned_calls = {role: 0 for role in roles}
            for role, items in role_calls.items():
                for index in assign_to_expected([mac for mac, _ in items], shifted, tolerance_s):
                    if index is None:
                        unassigned_calls[role] += 1
                    else:
                        per_call[index]["calls_by_role"][role] += 1
            unassigned_bearings = 0
            for index in assign_to_expected([mac for mac, _ in clip_bearings], shifted, tolerance_s):
                if index is None:
                    unassigned_bearings += 1
                else:
                    per_call[index]["bearings"] += 1
            row.update(
                playback_lag_s=lag_s, assignment_tolerance_s=tolerance_s, per_expected_call=per_call,
                unassigned_calls_by_role=unassigned_calls, unassigned_bearings=unassigned_bearings,
                max_bearings_per_call=max(entry["bearings"] for entry in per_call),
            )
            row["bearings_per_call_ok"] = row["max_bearings_per_call"] <= settings.target_bearings_per_call
        elif row["bearings_per_call"] is not None:
            row["bearings_per_call_ok"] = row["bearings_per_call"] <= settings.target_bearings_per_call
        clip_rows.append(row)

    truth_rows = [row for row in clip_rows if row["expected_call_count"] is not None]
    judged = [row["bearings_per_call_ok"] for row in clip_rows if row.get("bearings_per_call_ok") is not None]
    return {
        "phones": {role: {"calls": len(calls_by_role[role]), "calls_outside_clips": unmatched_by_role[role]} for role in roles},
        "clips_with_call_truth": len(truth_rows),
        "call_count_matches_by_role": {role: sum(row["call_count_match_by_role"][role] for row in truth_rows) for role in roles},
        "max_bearings_per_expected_call": max((row["max_bearings_per_call"] for row in truth_rows if "max_bearings_per_call" in row), default=None),
        "bearings_per_call_target": settings.target_bearings_per_call,
        "bearings_per_call_target_met": all(judged) if judged else None,
        "bearings_without_linked_call": sum(bearing.call_id not in linked_bearing_ids for bearing in bearings) if calls_by_role else None,
        "clips": clip_rows,
    }
