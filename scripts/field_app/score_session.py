#!/usr/bin/env python3
"""Score a session (host + one or more joiners) against the clips
play_test_calls.py played.

Reads SESSION_PICTURE pulls (JSONL from --pulls, live from every phone with
--pull/--watch-s, or saved dumpsys text with --raw-dump ROLE=PATH plus
--clock-offset-s), maps session time onto the Mac clock (see
session_clock_mapping.py), matches detections to clips, and reports:

- per phone: species top-1 hit rate, any-rank hits, false detections
  (wrong species inside a clip + detections outside every clip), ambience
  detections, the classifier block (latency, dropped/failed windows) and
  the seam counters (Stage-1 triggers -> windows on duty -> reports), which
  tell "nothing triggered" from "classified, nothing found";
- with --phone-a-xy/--phone-b-xy/--speaker-xy (metres, local frame): each
  couple bearing's cone-angle error, both mirror rays' errors and which side
  was right, the TDOA error against σ, and whether nearer_node was right
  (with N phones use --phone-xy ROLE=east,north per phone instead; every
  pair's bearings are scored);
  when the speaker sits on the phone line beyond one end, a coarse side
  check (nearer_node and the sign of τ both point at that end);
- with round-2 pictures (``calls[]``): per clip, calls counted on each phone
  vs the expected count (``--sources call_spacing`` clips carry one), and
  couple bearings per call (target ≤ 1); and the distribution of the
  bearings' ``first_detected_onset_offset_s``. Older dumps without these
  keys score as before, with the call section marked absent.

Examples:
  score_session.py --playlist-log data/field_app/X_playback.jsonl --pulls data/field_app/X_pulls.jsonl
  score_session.py --playlist-log L.jsonl --pulls P.jsonl --pull   # one more live pull first
  score_session.py --playlist-log L.jsonl --pulls P.jsonl \\
      --phone-a-xy 0,0 --phone-b-xy 1.5,0 --speaker-xy 0.75,2.5 --json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

from birdnet_v3_label_lookup import BirdnetV3LabelTable, load_birdnet_v3_label_table, resolve_label_csv_path
from call_scoring import CallMatchSettings, onset_offset_distribution, score_calls
from couple_bearing_geometry import DEFAULT_PLACEMENT_TOLERANCE_DEG, DEFAULT_SIGMA_MULTIPLE, DEFAULT_TEMPERATURE_C, speed_of_sound_m_per_s
from session_clock_mapping import PullClockSample, estimate_session_to_mac_offset, manual_offset
from session_picture_parsing import SEAM_COUNTER_NAMES, parse_session_picture
from session_picture_pulls import (
    DEFAULT_POLL_INTERVAL_S, append_records, pull_all, pull_record_from_raw_dump, read_pull_records,
)
from session_device_roles import ROLE_FIRST_JOINER, ROLE_HOST, add_device_selection_arguments, session_devices_from_arguments
from session_scoring import (
    DEFAULT_CLASSIFICATION_WINDOW_S, DEFAULT_MATCH_TOLERANCE_S, GeometryInput, MatchSettings,
    played_clips_from_log, refine_offset_by_alignment, score_bearings, score_phone_detections,
)

ROLE_JOINER = ROLE_FIRST_JOINER
# --phone-a-xy/--phone-b-xy name a couple; --phone-xy covers N phones.
SESSION_ROLES = (ROLE_HOST, ROLE_JOINER)
# A saved dump has no bracket; assume this much uncertainty unless told otherwise.
DEFAULT_MANUAL_OFFSET_HALF_WIDTH_S = 0.5


def parse_xy(text: str) -> tuple[float, float]:
    try:
        east, north = (float(part) for part in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected 'east,north' metres, got {text!r}") from error
    return east, north


def parse_role_xy(text: str) -> tuple[str, tuple[float, float]]:
    role, separator, xy = text.partition("=")
    if not separator or not role:
        raise argparse.ArgumentTypeError(f"expected ROLE=east,north, got {text!r}")
    return role, parse_xy(xy)


def positions_by_role_from_geometry(geometry: dict) -> dict[str, tuple[float, float]]:
    """Taped positions by role: ``positions_by_role`` (N phones) or the
    historic phone A / phone B couple."""
    if "positions_by_role" in geometry:
        return dict(geometry["positions_by_role"])
    phone_b_role = next(role for role in SESSION_ROLES if role != geometry["phone_a_role"])
    return {geometry["phone_a_role"]: geometry["phone_a_xy"], phone_b_role: geometry["phone_b_xy"]}


def read_playlist_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise_session(
    pull_records: list[dict],
    playlist_records: list[dict],
    label_table: BirdnetV3LabelTable | None,
    settings: MatchSettings,
    clock_override: tuple[float, float] | None = None,
    offset_search_s: float | None = None,
    use_refined_offset: bool = False,
    geometry: dict | None = None,
    call_settings: CallMatchSettings | None = None,
) -> dict:
    """Pure scoring core (no adb): pulls + playlist log → report dict.

    ``geometry``: {"phone_a_xy", "phone_b_xy", "phone_a_role" | "positions_by_role",
    "speaker_xy", "speed_of_sound_m_per_s", "sigma_multiple"[, "placement_tolerance_deg"]}.
    """
    clips = played_clips_from_log(playlist_records)
    node_id_by_role: dict[str, int] = {}
    classifier_by_role = {}
    seam_by_role = {}
    # Pulls are in time order and identity keys carry no time, so a later
    # pull's copy (refitted session time, possibly updated score) replaces
    # the earlier one.
    detections_by_key = {}
    bearings_by_key = {}
    # Calls are kept per phone: "both phones show the expected calls" is the check.
    calls_by_role: dict[str, dict] = {}
    clock_samples = []
    for record in pull_records:
        if record.get("session_picture") is None:
            continue
        picture = parse_session_picture(record["session_picture"], record.get("sync_status"))
        role = record.get("role")
        if picture.self_node_id is not None and role:
            node_id_by_role[role] = picture.self_node_id
        if picture.classifier is not None and role:
            classifier_by_role[role] = picture.classifier
        if picture.seam is not None and role:
            seam_by_role[role] = picture.seam
        for detection in picture.recent_detections:
            detections_by_key[detection.deduplication_key()] = detection
        for bearing in picture.couple_bearings:
            bearings_by_key[bearing.deduplication_key()] = bearing
        if picture.has_calls_key and role:
            role_calls = calls_by_role.setdefault(role, {})
            for call in picture.calls:
                role_calls[call.deduplication_key()] = call
        if picture.session_time_s is not None and record.get("mac_before_s") is not None:
            clock_samples.append(PullClockSample(record["mac_before_s"], record["mac_after_s"], picture.session_time_s))
    detections = list(detections_by_key.values())
    bearings = list(bearings_by_key.values())

    if clock_override is not None:
        clock = manual_offset(*clock_override)
    else:
        clock = estimate_session_to_mac_offset(clock_samples)
    report: dict = {"clip_count": len(clips), "pull_count": len(pull_records), "detection_count": len(detections), "node_id_by_role": node_id_by_role}
    if clock is None:
        report["error"] = "no pull carried both a Mac bracket and a picture session_time_ns; pass --clock-offset-s"
        return report
    report["clock"] = {"offset_s": clock.offset_s, "half_width_s": clock.half_width_s, "samples": clock.sample_count, "offset_spread_s": clock.offset_spread_s, "method": clock.method}
    if offset_search_s:
        refined_offset, refined_matches = refine_offset_by_alignment(detections, clips, clock, settings, label_table, offset_search_s)
        report["clock"]["refined_offset_s"] = refined_offset
        report["clock"]["refined_offset_delta_s"] = refined_offset - clock.offset_s
        report["clock"]["refined_species_matches"] = refined_matches
        if use_refined_offset:
            clock = manual_offset(refined_offset, settings.match_tolerance_s)
            report["clock"]["applied"] = "refined"

    role_by_node_id = {node_id: role for role, node_id in node_id_by_role.items()}
    node_ids = sorted({d.node_id for d in detections if d.node_id is not None} | set(role_by_node_id))
    phones = []
    for node_id in node_ids:
        role = role_by_node_id.get(node_id, f"node {node_id}")
        node_detections = [d for d in detections if d.node_id == node_id]
        phone = score_phone_detections(role, node_id, node_detections, clips, clock, settings, label_table, classifier_by_role.get(role))
        health = phone.classifier
        seam = seam_by_role.get(role)
        phones.append({
            "role": role, "node_id": node_id,
            "bird_clips_played": phone.bird_clips_played, "clips_with_any_detection": phone.clips_with_any_detection,
            "top1_hits": phone.top1_hits, "top1_hit_rate": phone.top1_hit_rate, "any_rank_hits": phone.any_rank_hits,
            "false_detections": phone.false_detections, "wrong_species_detections": phone.wrong_species_detections,
            "unmatched_detections": phone.unmatched_detections, "ambience_detections": phone.ambience_detections,
            "classifier": None if health is None else dataclasses.asdict(health),
            "seam": None if seam is None else dataclasses.asdict(seam),
            "clips": phone.clip_outcomes,
        })
    report["phones"] = phones
    unattributed = [d for d in detections if d.node_id is None]
    if unattributed:
        report["detections_without_node_id"] = len(unattributed)

    if geometry is not None:
        positions_by_role = positions_by_role_from_geometry(geometry)
        positions = {node_id_by_role[role]: xy for role, xy in positions_by_role.items() if role in node_id_by_role}
        report["bearings"] = score_bearings(
            bearings, clips, clock,
            GeometryInput(
                positions, geometry["speaker_xy"], geometry["speed_of_sound_m_per_s"], geometry["sigma_multiple"],
                geometry.get("placement_tolerance_deg", DEFAULT_PLACEMENT_TOLERANCE_DEG),
            ),
            settings, label_table,
        )
        report["bearings"]["sigma_multiple"] = geometry["sigma_multiple"]
        if "positions_by_role" in geometry:
            report["bearings"]["phones"] = [{"role": role, "node_id": node_id_by_role.get(role)} for role in positions_by_role]
        else:
            phone_a_role, phone_b_role = list(positions_by_role)
            report["bearings"]["phone_a"] = {"role": phone_a_role, "node_id": node_id_by_role.get(phone_a_role)}
            report["bearings"]["phone_b"] = {"role": phone_b_role, "node_id": node_id_by_role.get(phone_b_role)}
    else:
        report["bearings"] = {"bearing_count": len(bearings), "note": "pass --phone-a-xy/--phone-b-xy/--speaker-xy to score"}

    slack_s = settings.match_tolerance_s + clock.half_width_s
    if calls_by_role:
        report["calls"] = score_calls(
            {role: list(calls.values()) for role, calls in calls_by_role.items()}, node_id_by_role, bearings, clips, clock, slack_s,
            call_settings or CallMatchSettings(), detections,
        )
    else:
        report["calls"] = {"absent": "no pull carried a calls[] key (pre-round-2 picture)"}
    report["onset_offsets"] = onset_offset_distribution(bearings)
    return report


def _format(value, digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def format_report(report: dict) -> str:
    lines = [f"clips {report['clip_count']}, pulls {report['pull_count']}, unique detections {report['detection_count']}"]
    if "error" in report:
        return "\n".join(lines + [f"ERROR: {report['error']}"])
    clock = report["clock"]
    lines.append(f"clock: mac = session + {clock['offset_s']:.3f} s (±{clock['half_width_s'] * 1e3:.0f} ms, {clock['samples']} samples, spread {clock['offset_spread_s'] * 1e3:.0f} ms, {clock['method']})")
    if "refined_offset_s" in clock:
        lines.append(f"  alignment cross-check: best offset {clock['refined_offset_delta_s']:+.2f} s from bracket ({clock['refined_species_matches']} species matches){' [applied]' if clock.get('applied') else ''}")
    lines.append("")
    lines.append(f"{'phone':10s} {'node':>6s} {'top1':>9s} {'any':>5s} {'false':>6s} {'unmatch':>8s} {'ambnc':>6s} {'lat ms':>8s} {'max ms':>8s} {'drops':>6s} {'windows':>8s}")
    for phone in report["phones"]:
        health = phone["classifier"] or {}
        rate = phone["top1_hit_rate"]
        top1 = f"{phone['top1_hits']}/{phone['bird_clips_played']}" + (f" {rate * 100:.0f}%" if rate is not None else "")
        lines.append(
            f"{phone['role']:10s} {_format(phone['node_id']):>6s} {top1:>9s} {phone['any_rank_hits']:>5d} {phone['false_detections']:>6d} "
            f"{phone['unmatched_detections']:>8d} {phone['ambience_detections']:>6d} {_format(health.get('latency_ms_mean'), 0):>8s} "
            f"{_format(health.get('latency_ms_max'), 0):>8s} {_format(health.get('windows_dropped')):>6s} {_format(health.get('windows_classified')):>8s}"
        )
    for phone in report["phones"]:
        health, seam = phone["classifier"], phone["seam"]
        state = "no classifier block" if health is None else f"classifier {health.get('state') or '-'}, failed {_format(health.get('windows_failed'))}"
        seam_text = "no seam block" if seam is None else ", ".join(f"{name} {_format(seam[name])}" for name in SEAM_COUNTER_NAMES)
        lines.append(f"  {phone['role']} {state}; seam: {seam_text}")
    for phone in report["phones"]:
        lines.append(f"\n{phone['role']} per clip:")
        for clip in phone["clips"]:
            mark = "HIT " if clip["hit"] else ("miss" if clip["top1"] else "none")
            lines.append(f"  {mark} {clip['file']:40s} expected {clip['expected'] or '-':28s} top1 {clip['top1'] or '-'} {_format(clip['top1_score'], 2)}")
    bearings = report["bearings"]
    lines.append(f"\ncouple bearings: {bearings.get('bearing_count', 0)}")
    if "rows" in bearings:
        lines.append(
            f"  scored {bearings['scored_count']}, median |cone error| {_format(bearings['median_abs_cone_error_deg'], 1, '°')} "
            f"(vs midpoint ray {_format(bearings['median_abs_midpoint_cone_error_deg'], 1, '°')}), "
            f"within {bearings.get('sigma_multiple', DEFAULT_SIGMA_MULTIPLE):g}σ {_format(bearings['within_sigma_fraction'], 2)}, τ within σ {_format(bearings['tdoa_within_sigma_fraction'], 2)}, "
            f"nearer_node right {_format(bearings['nearer_node_correct_fraction'], 2)}, species right {_format(bearings['species_correct_fraction'], 2)}"
        )
        lines.append(f"  {'clip':32s} {'rep°':>6s} {'σ°':>5s} {'true°':>6s} {'err°':>6s} {'mid°':>6s} {'left°':>6s} {'right°':>6s} {'side':>8s} {'τ ms':>7s} {'trueτ':>7s} {'near':>5s}")
        for row in bearings["rows"]:
            if "skipped" in row:
                lines.append(f"  skipped ({row['skipped']}): node_a {row['node_a']} node_b {row['node_b']}")
                continue
            side = f"{row['true_side']}{'✓' if row['matched_ray'] == row['true_side'] else '✗'}"
            lines.append(
                f"  {str(row['clip'] or '-')[:32]:32s} {row['reported_cone_deg']:6.1f} {_format(row['reported_sigma_deg']):>5s} {row['true_cone_deg']:6.1f} "
                f"{row['cone_error_deg']:+6.1f} {row['midpoint_cone_error_deg']:+6.1f} {row['left_ray_error_deg']:6.1f} {row['right_ray_error_deg']:6.1f} {side:>8s} "
                f"{_format(row['reported_tdoa_ms'], 3):>7s} {row['true_tdoa_ms']:7.3f} {_format(row['nearer_node_correct']):>5s}"
            )
    elif bearings.get("note"):
        lines.append(f"  {bearings['note']}")
    if "coarse_side" in bearings:
        lines.append(_format_coarse_side(bearings["coarse_side"]))
    lines += _format_calls(report.get("calls", {}))
    lines.append(_format_onset_offsets(report.get("onset_offsets", {})))
    return "\n".join(lines)


def _format_coarse_side(side: dict) -> str:
    placements = ", ".join(f"{name} {count}" for name, count in side["placement_counts"].items()) or "none"
    text = f"  coarse side: speaker placement {placements}"
    if side["end_fire_bearings"]:
        verdict = "OK" if side["end_fire_side_ok"] else "WRONG SIDE"
        text += (f"; end-fire {side['end_fire_bearings']}: nearer_node right {side['nearer_node_correct']}, "
                 f"τ sign right {side['tau_sign_correct']}, both {side['both_correct']} [{verdict}]")
    if "broadside_bearings" in side:
        text += f"; broadside median cone {side['broadside_median_reported_cone_deg']:.1f}°"
    return text


def _format_calls(calls: dict) -> list[str]:
    if "absent" in calls:
        return [f"\ncalls: {calls['absent']}"]
    if not calls:
        return []
    roles = sorted(calls["phones"])
    totals = ", ".join(f"{role} {calls['phones'][role]['calls']} ({calls['phones'][role]['calls_outside_clips']} outside clips)" for role in roles)
    target = calls["bearings_per_call_target_met"]
    lines = [
        f"\ncalls: {totals}; bearings per call ≤ {calls['bearings_per_call_target']:g}: {_format(target)}; "
        f"max bearings on one expected call {_format(calls['max_bearings_per_expected_call'])}; "
        f"bearings with no linked call {_format(calls['bearings_without_linked_call'])}",
    ]
    if calls["clips_with_call_truth"]:
        matches = ", ".join(f"{role} {calls['call_count_matches_by_role'][role]}/{calls['clips_with_call_truth']}" for role in roles)
        lines.append(f"  clips with the expected call count: {matches}")
    header = "  " + f"{'clip':32s} {'exp':>4s} " + " ".join(f"{role + ' calls':>11s}" for role in roles) + f" {'bearings':>8s} {'b/call':>6s} {'lag s':>6s} per expected call: offset " + "/".join(roles) + " calls|bearings"
    lines.append(header)
    for row in calls["clips"]:
        per_call = ""
        if "per_expected_call" in row:
            per_call = "  ".join(
                f"{entry['onset_offset_s']:.1f}s:" + "/".join(str(entry["calls_by_role"][role]) for role in roles) + f"|{entry['bearings']}"
                for entry in row["per_expected_call"]
            )
        counts = " ".join(f"{row['calls_by_role'][role]:>5d} ({row['heard_by_role'][role]:>2d} h)" for role in roles)
        lines.append(
            f"  {row['file'][:32]:32s} {_format(row['expected_call_count']):>4s} {counts} {row['bearings']:>8d} "
            f"{_format(row['bearings_per_call'], 2):>6s} {_format(row.get('playback_lag_s'), 2):>6s} {per_call}"
        )
    return lines


def _format_onset_offsets(distribution: dict) -> str:
    if not distribution.get("count"):
        return f"first_detected_onset_offset_s: none reported ({distribution.get('bearings_without_value', 0)} bearings without it)"
    percentiles = distribution["percentiles_s"]
    return (f"first_detected_onset_offset_s over {distribution['count']} bearings: min {distribution['minimum_s']:.3f}, "
            f"p25 {percentiles['p25']:.3f}, median {percentiles['p50']:.3f}, p75 {percentiles['p75']:.3f}, max {distribution['maximum_s']:.3f} s")


def add_scoring_arguments(parser: argparse.ArgumentParser, include_temperature: bool = True) -> None:
    """Shared with two_phone_session_e2e.py, which has its own --temperature-c."""
    group = parser.add_argument_group("scoring")
    group.add_argument("--classification-window-s", type=float, default=DEFAULT_CLASSIFICATION_WINDOW_S)
    group.add_argument("--match-tolerance-s", type=float, default=DEFAULT_MATCH_TOLERANCE_S, help="extra slack around each clip (plus the clock uncertainty)")
    group.add_argument("--offset-search-s", type=float, help="cross-check the clock offset by species alignment within ±this")
    group.add_argument("--use-refined-offset", action="store_true", help="score with the alignment offset instead of the bracket")
    group.add_argument("--phone-a-xy", type=parse_xy, help="taped east,north of phone A (m)")
    group.add_argument("--phone-b-xy", type=parse_xy, help="taped east,north of phone B (m)")
    group.add_argument("--speaker-xy", type=parse_xy, help="taped east,north of the Mac speaker (m)")
    group.add_argument("--phone-a-role", choices=SESSION_ROLES, default=ROLE_HOST, help="which phone --phone-a-xy is (B is the other)")
    group.add_argument("--phone-xy", type=parse_role_xy, action="append", metavar="ROLE=EAST,NORTH",
                       help="taped position of one phone by role (host, join, join2, ...); repeat per phone, with --speaker-xy")
    if include_temperature:
        group.add_argument("--temperature-c", type=float, default=DEFAULT_TEMPERATURE_C)
    group.add_argument("--sigma-multiple", type=float, default=DEFAULT_SIGMA_MULTIPLE)
    group.add_argument("--placement-tolerance-deg", type=float, default=DEFAULT_PLACEMENT_TOLERANCE_DEG,
                       help="speaker within this of the phone line (beyond an end) counts as end-fire for the side check")


def geometry_from_arguments(arguments: argparse.Namespace) -> dict | None:
    role_positions = getattr(arguments, "phone_xy", None) or []
    common = {
        "speaker_xy": arguments.speaker_xy, "speed_of_sound_m_per_s": speed_of_sound_m_per_s(arguments.temperature_c),
        "sigma_multiple": arguments.sigma_multiple, "placement_tolerance_deg": arguments.placement_tolerance_deg,
    }
    couple = [arguments.phone_a_xy, arguments.phone_b_xy]
    if role_positions:
        if any(value is not None for value in couple):
            raise SystemExit("use --phone-xy or --phone-a-xy/--phone-b-xy, not both")
        if arguments.speaker_xy is None:
            raise SystemExit("--phone-xy needs --speaker-xy")
        positions_by_role = dict(role_positions)
        if len(positions_by_role) != len(role_positions):
            raise SystemExit("--phone-xy names a role twice")
        return {**common, "positions_by_role": positions_by_role}
    supplied = [*couple, arguments.speaker_xy]
    if all(value is None for value in supplied):
        return None
    if any(value is None for value in supplied):
        raise SystemExit("--phone-a-xy, --phone-b-xy and --speaker-xy go together")
    return {**common, "phone_a_xy": arguments.phone_a_xy, "phone_b_xy": arguments.phone_b_xy, "phone_a_role": arguments.phone_a_role}


def score_from_arguments(arguments: argparse.Namespace, pull_records: list[dict], playlist_log: Path) -> dict:
    labels_path = resolve_label_csv_path(getattr(arguments, "labels_csv", None))
    label_table = load_birdnet_v3_label_table(labels_path) if labels_path else None
    clock_override = None
    if getattr(arguments, "clock_offset_s", None) is not None:
        clock_override = (arguments.clock_offset_s, arguments.clock_offset_half_width_s)
    return summarise_session(
        pull_records, read_playlist_log(playlist_log), label_table,
        MatchSettings(arguments.classification_window_s, arguments.match_tolerance_s),
        clock_override, arguments.offset_search_s, arguments.use_refined_offset, geometry_from_arguments(arguments),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--playlist-log", type=Path, required=True, help="JSONL written by play_test_calls.py")
    parser.add_argument("--pulls", type=Path, help="pull JSONL to read (and append to with --pull/--watch-s)")
    parser.add_argument("--raw-dump", action="append", default=[], metavar="ROLE=PATH", help="saved dumpsys text (needs --clock-offset-s)")
    parser.add_argument("--clock-offset-s", type=float, help="manual mac_time = session_time + offset")
    parser.add_argument("--clock-offset-half-width-s", type=float, default=DEFAULT_MANUAL_OFFSET_HALF_WIDTH_S)
    parser.add_argument("--pull", action="store_true", help="pull every session phone once now")
    parser.add_argument("--watch-s", type=float, help="poll every session phone for this long first")
    parser.add_argument("--interval-s", type=float, default=DEFAULT_POLL_INTERVAL_S)
    parser.add_argument("--wifi", action="store_true", help="adb over Wi-Fi (devices.json addresses)")
    add_device_selection_arguments(parser)
    parser.add_argument("--labels-csv", type=Path)
    parser.add_argument("--json", action="store_true", help="print the report as JSON instead of the table")
    parser.add_argument("--json-out", type=Path, help="also write the JSON report here")
    add_scoring_arguments(parser)
    arguments = parser.parse_args()

    pull_records = read_pull_records(arguments.pulls) if arguments.pulls and arguments.pulls.exists() else []
    if arguments.pull or arguments.watch_s:
        if not arguments.pulls:
            raise SystemExit("--pull/--watch-s need --pulls to append to")
        config, devices_by_role = session_devices_from_arguments(arguments)
        deadline = time.time() + (arguments.watch_s or 0.0)
        while True:
            fresh = pull_all(config, devices_by_role)
            append_records(arguments.pulls, fresh)
            pull_records += fresh
            if time.time() >= deadline:
                break
            time.sleep(arguments.interval_s)
    for entry in arguments.raw_dump:
        role, _, path = entry.partition("=")
        if not path:
            raise SystemExit(f"--raw-dump expects ROLE=PATH, got {entry!r}")
        pull_records.append(pull_record_from_raw_dump(role, Path(path).read_text()))
    if not pull_records:
        raise SystemExit("no pulls: give --pulls with data, --pull, --watch-s or --raw-dump")

    report = score_from_arguments(arguments, pull_records, arguments.playlist_log)
    if arguments.json_out:
        arguments.json_out.parent.mkdir(parents=True, exist_ok=True)
        arguments.json_out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2) if arguments.json else format_report(report))
    return 1 if "error" in report else 0


if __name__ == "__main__":
    sys.exit(main())
