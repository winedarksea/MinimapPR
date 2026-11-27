"""SESSION_PICTURE parsing, clock-offset mapping and detection/bearing scoring
(scripts/field_app), on a synthetic two-phone session."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "field_app"))

from score_session import format_report, summarise_session  # noqa: E402
from session_clock_mapping import PullClockSample, estimate_session_to_mac_offset  # noqa: E402
from session_picture_parsing import extract_status_lines, parse_session_picture  # noqa: E402
from session_scoring import MatchSettings  # noqa: E402

TRUE_OFFSET_S = 900.0  # mac = session + 900
HOST_NODE, JOINER_NODE = 11, 22
ROBIN, HOUSE_FINCH, HOUSE_SPARROW = 11173, 4874, 7828
NANOSECONDS = 1e9
SETTINGS = MatchSettings(classification_window_s=3.0, match_tolerance_s=1.0)


def clip_record(index, file, role, start_s, duration_s, common=None, label_id=None):
    return {"type": "clip", "index": index, "file": file, "role": role, "mac_start_s": start_s, "mac_end_s": start_s + duration_s,
            "expected_common_name": common, "expected_scientific_name": None, "expected_label_id": label_id}


PLAYLIST = [
    {"type": "playback_session"},
    clip_record(0, "amro.wav", "bird", 1000.0, 6.0, "American Robin", ROBIN),
    clip_record(1, "hofi.wav", "bird", 1010.0, 4.5, "House Finch", HOUSE_FINCH),
    clip_record(2, "forest.wav", "ambience", 1018.5, 30.0),
]


def session_time_ns(mac_s, jitter_s=0.0):
    return int((mac_s - TRUE_OFFSET_S + jitter_s) * NANOSECONDS)


def detection(node, local_sequence, label_id, score, mac_window_start_s, name=None):
    record = {"node_id": node, "local_sequence": local_sequence, "label_id": label_id, "score": score, "mac_window_start_s": mac_window_start_s}
    if name:
        record["common_name"] = name
    return record


DETECTIONS = [
    detection(HOST_NODE, 1, ROBIN, 0.82, 1000.5),
    detection(HOST_NODE, 2, HOUSE_SPARROW, 0.30, 1002.0),  # wrong, lower score
    detection(JOINER_NODE, 1, HOUSE_SPARROW, 0.55, 1001.0),  # joiner top-1 miss
    detection(HOST_NODE, 3, HOUSE_FINCH, 0.91, 1010.2),
    detection(JOINER_NODE, 2, None, 0.60, 1010.4, name="house finch"),  # name-only match
    detection(HOST_NODE, 4, ROBIN, 0.40, 1060.0),  # after every clip: unmatched
    detection(JOINER_NODE, 3, ROBIN, 0.35, 1025.0),  # inside ambience
]


def bearing(call_id, cone_deg, mac_centre_s, nearer=JOINER_NODE, label_id=HOUSE_FINCH):
    return {"call_id": call_id, "node_a": HOST_NODE, "node_b": JOINER_NODE, "tdoa_s": 0.0, "tdoa_sigma_s": 1e-4, "baseline_m": 1.5,
            "cone_angle_rad": math.radians(cone_deg), "cone_sigma_rad": math.radians(4.0), "nearer_node": nearer,
            "label_id": label_id, "mac_centre_s": mac_centre_s}


def picture(self_node, snapshot_mac_s, detections=DETECTIONS, bearings=(), jitter_s=0.0):
    """``jitter_s`` shifts every session time, as a refitted clock model does between pulls."""
    def with_session_time(record, mac_key):
        record = dict(record)
        record["session_time_ns"] = session_time_ns(record.pop(mac_key), jitter_s)
        return record

    return {"self_node_id": self_node, "host_node_id": HOST_NODE, "session_time_ns": session_time_ns(snapshot_mac_s),
            "nodes": [{"node_id": HOST_NODE, "east_m": 0.0, "north_m": 0.0}, {"node_id": JOINER_NODE, "east_m": 1.5, "north_m": 0.0}],
            "entities": [], "couple_bearings": [with_session_time(b, "mac_centre_s") for b in bearings],
            "recent_detections": [with_session_time(d, "mac_window_start_s") for d in detections],
            "classifier": {"state": "ready", "model_loaded": True, "windows_classified": 40, "windows_dropped": 3, "latency_ms_mean": 150.0, "latency_ms_max": 400.0},
            "seam": {"stage1_triggers_opened": 12, "stage1_onsets": 30, "windows_announced": 41, "windows_on_duty": 40,
                     "detections_reported": 4 if self_node == HOST_NODE else 3, "reports_rejected_not_in_session": 0}}


def pull(role, self_node, snapshot_mac_s, before_lead_s, after_lag_s, **picture_kwargs):
    return {"type": "pull", "role": role, "mac_before_s": snapshot_mac_s - before_lead_s, "mac_after_s": snapshot_mac_s + after_lag_s,
            "session_picture": picture(self_node, snapshot_mac_s, **picture_kwargs), "sync_status": {"node_id": self_node}}


def session_pulls(bearings=()):
    # Jitters straddle millisecond rounding boundaries, as host and joiner
    # clock models do (up to 5 ms apart): a time-based key would split them.
    return [
        pull("host", HOST_NODE, 1030.0, 0.40, 0.60, bearings=bearings, jitter_s=0.0004),  # wide bracket, biased
        pull("join", JOINER_NODE, 1030.5, 0.05, 0.07, bearings=bearings, jitter_s=-0.0047),  # narrowest: wins
        pull("host", HOST_NODE, 1070.0, 0.10, 0.12, bearings=bearings, jitter_s=0.0031),
    ]


def test_clock_offset_picks_narrowest_bracket():
    samples = [PullClockSample(1029.6, 1030.6, 130.0), PullClockSample(1030.45, 1030.57, 130.5)]
    estimate = estimate_session_to_mac_offset(samples)
    assert estimate.offset_s == pytest.approx(TRUE_OFFSET_S + 0.01)
    assert estimate.half_width_s == pytest.approx(0.06)
    assert estimate.offset_spread_s == pytest.approx(0.09)
    assert estimate_session_to_mac_offset([]) is None


def test_parser_accepts_camel_case_and_millisecond_times():
    payload = {"selfNodeId": 5, "sessionTimeMs": 2500.0,
               "recentDetections": [{"nodeId": 5, "labelId": 3, "score": 0.5, "sessionTimeMs": 1500}],
               "coupleBearings": [{"nodeA": 5, "nodeB": 6, "coneAngleRad": 1.0, "nearerNode": 6}]}
    parsed = parse_session_picture(payload)
    assert parsed.self_node_id == 5 and parsed.session_time_s == pytest.approx(2.5)
    assert parsed.recent_detections[0].session_time_s == pytest.approx(1.5)
    assert parsed.couple_bearings[0].nearer_node == 6
    assert parse_session_picture({}, {"node_id": 0}).self_node_id == 0


def test_dumpsys_text_extraction():
    text = f"  SYNC_STATUS {json.dumps({'node_id': 3})}\nnoise\nSESSION_PICTURE {json.dumps({'self_node_id': 3})}\nSESSION_PICTURE {{broken\n"
    statuses = extract_status_lines(text)
    assert statuses["SYNC_STATUS"]["node_id"] == 3
    assert statuses["SESSION_PICTURE"]["self_node_id"] == 3


def phones_by_role(report):
    return {phone["role"]: phone for phone in report["phones"]}


def test_species_scoring_per_phone_with_bracket_offset():
    report = summarise_session(session_pulls(), PLAYLIST, None, SETTINGS)
    assert report["clock"]["offset_s"] == pytest.approx(TRUE_OFFSET_S + 0.01)
    assert report["detection_count"] == len(DETECTIONS)  # deduplicated across 3 pulls
    phones = phones_by_role(report)
    host, joiner = phones["host"], phones["join"]
    assert (host["top1_hits"], host["bird_clips_played"], host["top1_hit_rate"]) == (2, 2, 1.0)
    assert host["wrong_species_detections"] == 1 and host["unmatched_detections"] == 1 and host["false_detections"] == 2
    assert (joiner["top1_hits"], joiner["any_rank_hits"]) == (1, 1)
    assert joiner["wrong_species_detections"] == 1 and joiner["ambience_detections"] == 1
    assert host["classifier"]["windows_dropped"] == 3 and host["classifier"]["state"] == "ready"
    assert "detection_latency_ms_max" not in joiner and "detection_delay_s_median" not in joiner
    assert host["seam"]["detections_reported"] == 4 and joiner["seam"]["windows_on_duty"] == 40
    text = format_report(report)
    assert "HIT" in text and "stage1_triggers_opened 12" in text


def test_deduplication_keeps_latest_copy_across_jittered_pulls():
    early = [detection(HOST_NODE, 7, ROBIN, 0.50, 1000.5)]
    late = [detection(HOST_NODE, 7, ROBIN, 0.70, 1000.5)]  # same detection, re-scored
    pulls = [
        pull("host", HOST_NODE, 1030.0, 0.05, 0.05, detections=early, bearings=[bearing(5, 50.0, 1011.0)], jitter_s=0.0),
        pull("join", JOINER_NODE, 1030.5, 0.05, 0.05, detections=early, bearings=[bearing(5, 52.0, 1011.0)], jitter_s=0.0049),
        pull("host", HOST_NODE, 1031.0, 0.05, 0.05, detections=late, bearings=[bearing(5, 51.0, 1011.0)], jitter_s=-0.0021),
    ]
    report = summarise_session(pulls, PLAYLIST, None, SETTINGS)
    assert report["detection_count"] == 1
    assert report["bearings"]["bearing_count"] == 1
    host = phones_by_role(report)["host"]
    assert host["clips"][0]["top1_score"] == pytest.approx(0.70)
    geometry = {"phone_a_xy": (0.0, 0.0), "phone_b_xy": (1.5, 0.0), "speaker_xy": (0.75, -2.0), "phone_a_role": "host",
                "speed_of_sound_m_per_s": 343.0, "sigma_multiple": 2.0}
    rows = summarise_session(pulls, PLAYLIST, None, SETTINGS, geometry=geometry)["bearings"]["rows"]
    assert len(rows) == 1 and rows[0]["reported_cone_deg"] == pytest.approx(51.0)


def test_bearing_session_time_is_call_centre_not_window_start():
    # 1006.9 is 0.9 s after the robin clip ends: inside its slack. Read as a
    # 3 s window start it would overlap the finch clip (1010) more.
    geometry = {"phone_a_xy": (0.0, 0.0), "phone_b_xy": (1.5, 0.0), "speaker_xy": (0.75, 2.0), "phone_a_role": "host",
                "speed_of_sound_m_per_s": 343.0, "sigma_multiple": 2.0}
    bearings = [bearing(1, 90.0, 1006.9, label_id=ROBIN), bearing(2, 90.0, 1008.0, label_id=ROBIN)]
    rows = summarise_session(session_pulls(bearings), PLAYLIST, None, SETTINGS, geometry=geometry)["bearings"]["rows"]
    by_call = {row["call_id"]: row for row in rows}
    assert by_call[1]["clip"] == "amro.wav" and by_call[1]["species_correct"] is True
    assert by_call[2]["clip"] is None  # between clips, outside both slacks


def test_wrong_manual_offset_is_recovered_by_alignment_search():
    misaligned = summarise_session(session_pulls(), PLAYLIST, None, SETTINGS, clock_override=(TRUE_OFFSET_S + 8.0, 0.1))
    assert phones_by_role(misaligned)["host"]["top1_hits"] < 2
    refined = summarise_session(
        session_pulls(), PLAYLIST, None, SETTINGS, clock_override=(TRUE_OFFSET_S + 8.0, 0.1), offset_search_s=10.0, use_refined_offset=True,
    )
    # Coarse by design: every offset that keeps each window on its clip ties,
    # so the plateau centre is only good to about a window length.
    assert abs(refined["clock"]["refined_offset_s"] - TRUE_OFFSET_S) <= SETTINGS.classification_window_s
    assert phones_by_role(refined)["host"]["top1_hits"] == 2


def test_missing_clock_reports_error():
    pulls = [{"type": "pull", "role": "host", "mac_before_s": None, "mac_after_s": None, "session_picture": picture(HOST_NODE, 1030.0), "sync_status": None}]
    report = summarise_session(pulls, PLAYLIST, None, SETTINGS)
    assert "error" in report


def test_bearing_scoring_against_taped_geometry():
    # Host (phone A) at origin, joiner (B) 1.5 m east, speaker 45° off the A→B axis on the right (south) side.
    speaker = (0.75 + 3.0 * math.cos(math.radians(45)), -3.0 * math.sin(math.radians(45)))
    geometry = {"phone_a_xy": (0.0, 0.0), "phone_b_xy": (1.5, 0.0), "speaker_xy": speaker, "phone_a_role": "host",
                "speed_of_sound_m_per_s": 343.0, "sigma_multiple": 2.0}
    bearings = [bearing(1, 50.0, 1011.0), bearing(2, 44.0, 1011.5, nearer=HOST_NODE)]
    report = summarise_session(session_pulls(bearings), PLAYLIST, None, SETTINGS, geometry=geometry)
    result = report["bearings"]
    assert result["scored_count"] == 2
    first, second = result["rows"]
    assert first["clip"] == "hofi.wav" and first["species_correct"] is True
    # Headline truth: acos(Δr / d), what the phone's acos(c·τ / d) estimates.
    range_difference = math.dist((0.0, 0.0), speaker) - math.dist((1.5, 0.0), speaker)
    true_range_difference_deg = math.degrees(math.acos(range_difference / 1.5))
    assert first["true_cone_deg"] == pytest.approx(true_range_difference_deg)
    assert first["cone_error_deg"] == pytest.approx(50.0 - true_range_difference_deg)
    assert first["true_midpoint_cone_deg"] == pytest.approx(45.0)
    assert first["midpoint_cone_error_deg"] == pytest.approx(5.0)
    assert first["within_sigma"] is True
    assert first["true_side"] == "right" and first["matched_ray"] == "right"
    assert first["right_ray_error_deg"] == pytest.approx(5.0)
    assert first["left_ray_error_deg"] == pytest.approx(95.0)
    assert first["nearer_node_correct"] is True and second["nearer_node_correct"] is False
    assert result["nearer_node_correct_fraction"] == pytest.approx(0.5)
    assert result["median_abs_midpoint_cone_error_deg"] == pytest.approx(3.0)
    assert result["median_abs_cone_error_deg"] == pytest.approx(
        statistics.median([abs(50.0 - true_range_difference_deg), abs(44.0 - true_range_difference_deg)])
    )


def test_phone_a_role_swap_flips_axis():
    # Same physical layout, but A is the joiner: the host→joiner bearing is then measured about the swapped positions.
    speaker = (0.75, 2.0)  # broadside: invariant to the swap
    geometry = {"phone_a_xy": (1.5, 0.0), "phone_b_xy": (0.0, 0.0), "speaker_xy": speaker, "phone_a_role": "join",
                "speed_of_sound_m_per_s": 343.0, "sigma_multiple": 2.0}
    report = summarise_session(session_pulls([bearing(1, 90.0, 1011.0)]), PLAYLIST, None, SETTINGS, geometry=geometry)
    row = report["bearings"]["rows"][0]
    assert row["true_cone_deg"] == pytest.approx(90.0)
    assert report["bearings"]["phone_a"] == {"role": "join", "node_id": JOINER_NODE}
