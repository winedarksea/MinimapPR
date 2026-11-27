"""Round-2 SESSION_PICTURE keys (calls[], call onsets, onset offsets,
display_name) through scripts/field_app parsing and scoring, on a synthetic
two-phone call-spacing session; plus the coarse end-fire side check."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "field_app"))

from couple_bearing_geometry import (  # noqa: E402
    PLACEMENT_BROADSIDE, PLACEMENT_END_FIRE_BEYOND_A, PLACEMENT_END_FIRE_BEYOND_B, PLACEMENT_OBLIQUE, classify_speaker_placement,
)
from score_session import format_report, summarise_session  # noqa: E402
from session_picture_parsing import parse_session_picture  # noqa: E402
from session_scoring import MatchSettings  # noqa: E402

TRUE_OFFSET_S = 900.0  # mac = session + 900
HOST_NODE, JOINER_NODE = 11, 22
CROW, JAY, ROBIN = 2892, 3205, 11173
SETTINGS = MatchSettings(classification_window_s=3.0, match_tolerance_s=1.0)
PLAYBACK_LAG_S = 0.15  # afplay start-up delay the scorer must absorb
SPEED_OF_SOUND = 343.0
# End-fire beyond the joiner (B): it hears first, so τ = t_A − t_B > 0.
END_FIRE_GEOMETRY = {"phone_a_xy": (0.0, 0.0), "phone_b_xy": (0.6, 0.0), "speaker_xy": (1.6, 0.05), "phone_a_role": "host",
                     "speed_of_sound_m_per_s": SPEED_OF_SOUND, "sigma_multiple": 2.0}


def ns(mac_s: float) -> int:
    return int(round((mac_s - TRUE_OFFSET_S) * 1e9))


def truth_clip(index, file, start_s, duration_s, common, label_id, onsets, species=None):
    return {"type": "clip", "index": index, "file": file, "role": "bird", "mac_start_s": start_s, "mac_end_s": start_s + duration_s,
            "expected_common_name": common, "expected_scientific_name": None, "expected_label_id": label_id,
            "expected_call_count": None if onsets is None else len(onsets), "expected_call_onsets_s": onsets,
            "expected_call_species": species}


CROW_ONSETS = [0.5, 2.3, 4.1, 5.9]
JAY_ONSETS = [0.5, 1.2, 1.9, 2.6]
PLAYLIST = [
    {"type": "playback_session"},
    truth_clip(0, "amcr_x4_1800ms.wav", 1000.0, 7.5, "American Crow", CROW, CROW_ONSETS, ["American Crow"] * 4),
    truth_clip(1, "blja_x4_0700ms.wav", 1012.0, 4.0, "Blue Jay", JAY, JAY_ONSETS, ["Blue Jay"] * 4),
    truth_clip(2, "amro_song.wav", 1020.0, 6.0, "American Robin", ROBIN, None),  # species-only clip
]


def call(call_id, label_id, mac_onset_s, node_ids=(HOST_NODE, JOINER_NODE), bearing_call_id=None):
    return {"call_id": call_id, "label_id": label_id, "common_name": None, "best_score": 0.8, "node_ids": list(node_ids),
            "detection_count": len(node_ids), "onset_session_time_ns": ns(mac_onset_s), "localizable": True,
            "bearing_call_id": bearing_call_id}


def bearing(call_id, mac_onset_s, onset_offset_s, tdoa_s=1.5e-3, nearer=JOINER_NODE, label_id=CROW):
    return {"call_id": call_id, "node_a": HOST_NODE, "node_b": JOINER_NODE, "tdoa_s": tdoa_s, "tdoa_sigma_s": 2e-4,
            "baseline_m": 0.6, "cone_angle_rad": math.acos(max(-1.0, min(1.0, SPEED_OF_SOUND * tdoa_s / 0.6))), "cone_sigma_rad": 0.2,
            "nearer_node": nearer, "label_id": label_id, "session_time_ns": ns(mac_onset_s + 0.3),
            "call_onset_session_time_ns": ns(mac_onset_s), "first_detected_onset_offset_s": onset_offset_s}


def crow_onset(index):
    return 1000.0 + CROW_ONSETS[index] + PLAYBACK_LAG_S


def jay_onset(index):
    return 1012.0 + JAY_ONSETS[index] + PLAYBACK_LAG_S


HOST_CALLS = [
    *(call(index + 1, CROW, crow_onset(index) + 0.01 * index, bearing_call_id=index + 1) for index in range(4)),
    # Jay at 0.7 s: calls 2 and 3 shared a window, so the host saw 3 calls.
    call(5, JAY, jay_onset(0), bearing_call_id=5), call(6, JAY, jay_onset(1), node_ids=(HOST_NODE,)), call(7, JAY, jay_onset(3)),
    call(8, ROBIN, 1021.0, bearing_call_id=8),
]
BEARINGS = [
    bearing(1, crow_onset(0), 0.24), bearing(2, crow_onset(1), 0.26), bearing(3, crow_onset(2), 0.25),
    bearing(4, crow_onset(3), 0.22),
    # A second bearing on crow call 4 that no call links to: a duplicate, and wrong side.
    bearing(9, crow_onset(3) + 0.04, 0.31, tdoa_s=-1.4e-3, nearer=HOST_NODE),
    bearing(5, jay_onset(0), 0.27, label_id=JAY),
    bearing(8, 1021.0, None, label_id=ROBIN),
]


def picture(self_node, snapshot_mac_s, calls, bearings, with_round2=True):
    payload = {"self_node_id": self_node, "host_node_id": HOST_NODE, "session_time_ns": ns(snapshot_mac_s),
               "nodes": [{"node_id": HOST_NODE, "east_m": 0.0, "north_m": 0.0, "display_name": "Pixel kitchen"},
                         {"node_id": JOINER_NODE, "east_m": 0.6, "north_m": 0.0}],
               "entities": [], "couple_bearings": bearings, "recent_detections": []}
    if with_round2:
        payload["calls"] = calls
    return payload


def pull(role, self_node, snapshot_mac_s, calls=HOST_CALLS, bearings=BEARINGS, with_round2=True):
    return {"type": "pull", "role": role, "mac_before_s": snapshot_mac_s - 0.03, "mac_after_s": snapshot_mac_s + 0.03,
            "session_picture": picture(self_node, snapshot_mac_s, calls, bearings, with_round2), "sync_status": {"node_id": self_node}}


def round2_pulls():
    # The joiner's mirror lags: its last pull is missing crow call 4.
    joiner_calls = [record for record in HOST_CALLS if record["call_id"] != 4]
    return [pull("host", HOST_NODE, 1030.0), pull("join", JOINER_NODE, 1030.5, calls=joiner_calls)]


def test_parser_reads_round2_keys_and_old_pictures_still_parse():
    parsed = parse_session_picture(picture(HOST_NODE, 1030.0, HOST_CALLS, BEARINGS))
    assert parsed.has_calls_key and len(parsed.calls) == len(HOST_CALLS)
    first = parsed.calls[0]
    assert first.deduplication_key() == (HOST_NODE, 1) and first.node_ids == (HOST_NODE, JOINER_NODE)
    assert first.onset_session_time_s == pytest.approx(crow_onset(0) - TRUE_OFFSET_S) and first.localizable is True
    assert parsed.couple_bearings[0].first_detected_onset_offset_s == pytest.approx(0.24)
    assert parsed.couple_bearings[0].call_time_s() == pytest.approx(crow_onset(0) - TRUE_OFFSET_S)
    assert parsed.nodes[0].display_name == "Pixel kitchen" and parsed.nodes[1].display_name is None
    detection = parse_session_picture({"detections": [{"node_id": 1, "call_id": 7, "anchor_onset_session_time_ns": 2_500_000_000}],
                                       "bearings": [{"call_id": 3}]})
    assert detection.recent_detections[0].call_id == 7
    assert detection.recent_detections[0].anchor_onset_session_time_s == pytest.approx(2.5)
    assert detection.couple_bearings[0].call_id == 3  # contract spelling "bearings"
    old = parse_session_picture(picture(HOST_NODE, 1030.0, [], BEARINGS, with_round2=False))
    assert not old.has_calls_key and old.calls == []
    assert old.couple_bearings[0].call_onset_session_time_s is not None  # bearing keys are per record
    assert parse_session_picture({"calls": []}).has_calls_key  # empty list ≠ absent


def test_calls_per_clip_against_truth_and_bearings_per_call():
    report = summarise_session(round2_pulls(), PLAYLIST, None, SETTINGS)
    calls = report["calls"]
    rows = {row["file"]: row for row in calls["clips"]}
    crow, jay, robin = rows["amcr_x4_1800ms.wav"], rows["blja_x4_0700ms.wav"], rows["amro_song.wav"]
    assert crow["calls_by_role"] == {"host": 4, "join": 3}
    assert crow["call_count_match_by_role"] == {"host": True, "join": False}
    assert crow["playback_lag_s"] == pytest.approx(PLAYBACK_LAG_S, abs=0.03)
    assert [entry["bearings"] for entry in crow["per_expected_call"]] == [1, 1, 1, 2]
    assert [entry["calls_by_role"]["join"] for entry in crow["per_expected_call"]] == [1, 1, 1, 0]
    assert crow["max_bearings_per_call"] == 2 and crow["bearings_per_call_ok"] is False
    assert jay["calls_by_role"] == {"host": 3, "join": 3} and jay["call_count_match_by_role"]["host"] is False
    assert jay["heard_by_role"] == {"host": 3, "join": 2}
    assert [entry["calls_by_role"]["host"] for entry in jay["per_expected_call"]] == [1, 1, 0, 1]
    assert jay["bearings_per_call_ok"] is True
    assert robin["expected_call_count"] is None and robin["bearings_per_call"] == pytest.approx(1.0)
    assert "per_expected_call" not in robin
    assert calls["call_count_matches_by_role"] == {"host": 1, "join": 0}
    assert calls["max_bearings_per_expected_call"] == 2 and calls["bearings_per_call_target_met"] is False
    assert calls["bearings_without_linked_call"] == 1  # bearing 9
    offsets = report["onset_offsets"]
    assert offsets["count"] == 6 and offsets["bearings_without_value"] == 1
    assert offsets["percentiles_s"]["p50"] == pytest.approx(0.255)
    text = format_report(report)
    assert "clips with the expected call count: host 1/2, join 0/2" in text
    assert "first_detected_onset_offset_s over 6 bearings" in text


def test_an_anchorless_call_is_timed_by_its_earliest_detection_window():
    # No onset on the call (a hop window with no Stage-1 onset): like Kotlin's
    # speciesRows, the earliest window start among its detections times it.
    anchorless_robin = {**call(8, ROBIN, 1021.0), "onset_session_time_ns": None}
    detections = [
        {"node_id": node, "local_sequence": sequence, "label_id": ROBIN, "score": 0.8, "session_time_ns": ns(window_start_mac_s), "call_id": 8}
        for node, sequence, window_start_mac_s in ((HOST_NODE, 1, 1020.8), (JOINER_NODE, 1, 1020.5))
    ]
    host_pull = pull("host", HOST_NODE, 1030.0, calls=[anchorless_robin], bearings=[])
    host_pull["session_picture"]["recent_detections"] = detections
    calls = summarise_session([host_pull], PLAYLIST, None, SETTINGS)["calls"]
    assert calls["phones"]["host"] == {"calls": 1, "calls_outside_clips": 0}
    robin = next(row for row in calls["clips"] if row["file"] == "amro_song.wav")
    assert robin["calls_by_role"] == {"host": 1}

    without_detections = pull("host", HOST_NODE, 1030.0, calls=[anchorless_robin], bearings=[])
    assert summarise_session([without_detections], PLAYLIST, None, SETTINGS)["calls"]["phones"]["host"]["calls_outside_clips"] == 1


def test_pre_round2_dump_marks_calls_absent():
    pulls = [pull("host", HOST_NODE, 1030.0, with_round2=False)]
    report = summarise_session(pulls, PLAYLIST, None, SETTINGS)
    assert "absent" in report["calls"] and "phones" in report
    assert "calls: no pull carried a calls[] key" in format_report(report)


def test_end_fire_side_check_flags_the_wrong_side_bearing():
    report = summarise_session(round2_pulls(), PLAYLIST, None, SETTINGS, geometry=END_FIRE_GEOMETRY)
    side = report["bearings"]["coarse_side"]
    assert side["placement_counts"] == {PLACEMENT_END_FIRE_BEYOND_B: len(BEARINGS)}
    assert side["end_fire_bearings"] == len(BEARINGS)
    assert side["nearer_node_correct"] == len(BEARINGS) - 1 and side["tau_sign_correct"] == len(BEARINGS) - 1
    assert side["both_correct"] == len(BEARINGS) - 1 and side["end_fire_side_ok"] is False
    assert "WRONG SIDE" in format_report(report)
    good = [record for record in BEARINGS if record["call_id"] != 9]
    pulls = [pull("host", HOST_NODE, 1030.0, bearings=good), pull("join", JOINER_NODE, 1030.5, bearings=good)]
    assert summarise_session(pulls, PLAYLIST, None, SETTINGS, geometry=END_FIRE_GEOMETRY)["bearings"]["coarse_side"]["end_fire_side_ok"] is True


def test_speaker_placement_classes():
    a, b, tolerance = (0.0, 0.0), (0.6, 0.0), math.radians(15.0)
    assert classify_speaker_placement(a, b, (1.6, 0.1), tolerance) == PLACEMENT_END_FIRE_BEYOND_B
    assert classify_speaker_placement(a, b, (-1.0, -0.1), tolerance) == PLACEMENT_END_FIRE_BEYOND_A
    assert classify_speaker_placement(a, b, (0.35, 1.8), tolerance) == PLACEMENT_BROADSIDE
    assert classify_speaker_placement(a, b, (1.5, 1.5), tolerance) == PLACEMENT_OBLIQUE
    # On the line but between the phones is not end-fire.
    assert classify_speaker_placement(a, b, (0.45, 0.0), tolerance) == PLACEMENT_OBLIQUE


def test_alternation_clip_accepts_either_species():
    from session_scoring import detection_matches_species, played_clips_from_log

    record = truth_clip(0, "alt.wav", 1000.0, 7.5, "American Crow", CROW, CROW_ONSETS, ["American Crow", "Blue Jay"] * 2)
    clip = played_clips_from_log([record])[0]
    assert detection_matches_species(None, ("Blue Jay",), clip, None)
    assert not detection_matches_species(ROBIN, ("American Robin",), clip, None)
    with_ids = played_clips_from_log([{**record, "expected_call_label_ids": [CROW, JAY, CROW, JAY]}])[0]
    assert detection_matches_species(JAY, (), with_ids, None) and not detection_matches_species(ROBIN, (), with_ids, None)
