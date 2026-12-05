"""End-to-end parse of a SESSION_PICTURE dumpsys line written exactly the way
FieldSessionPictureJson.kt writes it (key order, compact separators, Kotlin
Double.toString spellings such as ``1.0E-4``, explicit nulls), through
score_session.summarise_session (scripts/field_app)."""

from __future__ import annotations

import json
import math
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "field_app"))

from score_session import format_report, summarise_session  # noqa: E402
from session_picture_parsing import SESSION_PICTURE_PREFIX, extract_status_lines, parse_session_picture  # noqa: E402
from session_scoring import MatchSettings  # noqa: E402

HOST_NODE, JOINER_NODE = 3_405_691_582, 2_271_560_481  # u32 node ids, printed via toLong()
ROBIN = 11173
TRUE_OFFSET_S = 900.0  # mac = session + 900
SPEED_OF_SOUND = 343.0
PHONE_A_XY, PHONE_B_XY, SPEAKER_XY = (0.0, 0.0), (1.5, 0.0), (1.9, 1.8)
SETTINGS = MatchSettings(classification_window_s=3.0, match_tolerance_s=1.0)
PLAYLIST = [{"type": "clip", "index": 0, "file": "amro.wav", "role": "bird", "mac_start_s": 1000.0, "mac_end_s": 1006.0,
             "expected_common_name": "American Robin", "expected_scientific_name": "Turdus migratorius", "expected_label_id": ROBIN}]


# --- JsonObjectBuilder (field-app/shared/.../json/JsonObjectBuilder.kt) ---------

def kotlin_double(value: float | None) -> str:
    """JVM Double.toString: plain in [1e-3, 1e7), else ``d.dddE±n``; non-finite → null."""
    if value is None or math.isnan(value) or math.isinf(value):
        return "null"
    if value == 0.0:
        return "-0.0" if math.copysign(1.0, value) < 0 else "0.0"
    if 1e-3 <= abs(value) < 1e7:
        text = format(Decimal(repr(value)), "f")
        return text if "." in text else text + ".0"
    sign, digits, exponent = Decimal(repr(value)).normalize().as_tuple()
    mantissa = f"{digits[0]}." + ("".join(map(str, digits[1:])) or "0")
    return f"{'-' if sign else ''}{mantissa}E{exponent + len(digits) - 1}"


def raw(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return kotlin_double(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ",".join(raw(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(key)}:{raw(item)}" for key, item in value.items()) + "}"
    raise TypeError(value)


# --- FieldSessionPictureJson.kt, field for field, in its key order -------------

def ns(mac_s: float, jitter_s: float) -> int:
    return int(round((mac_s - TRUE_OFFSET_S + jitter_s) * 1e9))


def picture_node(node_id, is_self, platform, east, north):
    return {"node_id": node_id, "is_self": is_self, "platform_name": platform, "can_classify": True, "island_id": 1,
            "east_m": east, "north_m": north, "up_m": 0.0, "horizontal_sigma_m": 0.05}


def couple_bearing(jitter_s: float) -> dict:
    # node_a is the joiner (taped at PHONE_A_XY); τ = arrival A − arrival B.
    distance_a, distance_b = math.dist(PHONE_A_XY, SPEAKER_XY), math.dist(PHONE_B_XY, SPEAKER_XY)
    tdoa_s = (distance_a - distance_b) / SPEED_OF_SOUND
    return {"call_id": 4, "island_id": 1, "node_a": JOINER_NODE, "node_b": HOST_NODE, "tdoa_s": tdoa_s, "tdoa_sigma_s": 2.5e-5,
            "baseline_m": 1.5, "baseline_sigma_m": 0.02, "cone_angle_rad": math.acos(SPEED_OF_SOUND * tdoa_s / 1.5),
            "cone_sigma_rad": 0.01, "nearer_node": HOST_NODE, "label_id": ROBIN, "score": 0.8199999928474426,
            "common_name": "American Robin", "scientific_name": "Turdus migratorius", "bird_entity_id": 9,
            "contributing_onset_frames": 6, "session_time_ns": ns(1003.0, jitter_s), "hyperbola_point_count": 64}


def picture_detection(node_id, local_sequence, mac_window_start_s, score, jitter_s):
    return {"node_id": node_id, "local_sequence": local_sequence, "label_id": ROBIN, "score": score,
            "common_name": "American Robin", "scientific_name": "Turdus migratorius",
            "species": [{"label_id": ROBIN, "score": score}, {"label_id": 4874, "score": 1.0e-4}],
            "session_time_ns": ns(mac_window_start_s, jitter_s), "window_first_device_sample_index": 48_000 * local_sequence,
            "window_sample_count": 144_000, "stage1_contrast_db": 9.5}


def session_picture_line(self_node: int, snapshot_mac_s: float, jitter_s: float, with_bearing: bool) -> str:
    picture = {
        "self_node_id": self_node,
        "session_time_ns": ns(snapshot_mac_s, 0.0),
        "host_node_id": HOST_NODE,
        "event_log_head_sequence": 57,
        "nodes": [picture_node(HOST_NODE, self_node == HOST_NODE, "Pixel 7a", 1.5, 0.0),
                  picture_node(JOINER_NODE, self_node == JOINER_NODE, "SM-A037F", 0.0, 0.0)],
        "entities": [{"bird_entity_id": 9, "state": "confirmed", "island_id": 1, "east_m": None, "north_m": None, "up_m": None,
                      "bearing_from_node_id": None, "bearing_azimuth_rad": None, "bearing_sigma_rad": None, "label_id": ROBIN,
                      "common_name": "American Robin", "scientific_name": "Turdus migratorius",
                      "species": [{"label_id": ROBIN, "score": 0.82}], "last_heard_session_time_ns": ns(1003.0, jitter_s)}],
        "couple_bearings": [couple_bearing(jitter_s)] if with_bearing else [],
        "recent_detections": [picture_detection(HOST_NODE, 1, 1000.4, 0.82, jitter_s),
                              picture_detection(JOINER_NODE, 1, 1000.5, 0.64, jitter_s),
                              picture_detection(HOST_NODE, 2, 1003.4, 0.71, jitter_s)],
        "classifier": {"state": "ready", "model_loaded": True, "windows_accepted": 21, "windows_classified": 20, "windows_dropped": 1,
                       "windows_skipped_unavailable": 0, "windows_failed": 0, "window_in_flight": False,
                       "latency_ms_last": 212.0, "latency_ms_mean": 230.5, "latency_ms_max": 410.0} if self_node == HOST_NODE else None,
        "seam": {"stage1_triggers_opened": 5 if self_node == HOST_NODE else 0, "stage1_onsets": 14, "windows_announced": 21,
                 "windows_on_duty": 21 if self_node == HOST_NODE else 0, "detections_reported": 2 if self_node == HOST_NODE else 0,
                 "reports_rejected_not_in_session": 0},
    }
    return f"{SESSION_PICTURE_PREFIX} {raw(picture)}"


def dumpsys_text(self_node, snapshot_mac_s, jitter_s, with_bearing=True) -> str:
    return "\n".join([
        "ACTIVITY MANAGER SERVICES (dumpsys activity services)",
        f'  SYNC_STATUS {{"node_id":{self_node},"state":"aligned"}}',
        session_picture_line(self_node, snapshot_mac_s, jitter_s, with_bearing),
        "",
    ])


def pull(role, self_node, snapshot_mac_s, jitter_s, with_bearing=True) -> dict:
    statuses = extract_status_lines(dumpsys_text(self_node, snapshot_mac_s, jitter_s, with_bearing))
    return {"type": "pull", "role": role, "mac_before_s": snapshot_mac_s - 0.04, "mac_after_s": snapshot_mac_s + 0.04,
            "session_picture": statuses.get("SESSION_PICTURE"), "sync_status": statuses.get("SYNC_STATUS")}


def test_kotlin_double_spellings():
    assert [kotlin_double(v) for v in (1e-4, 2.5e-5, 0.01, 1.5, 0.0, 1e7, float("nan"))] == \
        ["1.0E-4", "2.5E-5", "0.01", "1.5", "0.0", "1.0E7", "null"]


def test_kotlin_line_parses_every_field_the_scorer_reads():
    line = session_picture_line(HOST_NODE, 1010.0, 0.0, True)
    assert '"tdoa_sigma_s":2.5E-5' in line and ", " not in line.split(" ", 1)[1]
    payload = extract_status_lines(f"noise\n{line}\n")["SESSION_PICTURE"]
    picture = parse_session_picture(payload)
    assert picture.self_node_id == HOST_NODE and picture.host_node_id == HOST_NODE
    assert picture.session_time_s == pytest.approx(110.0)
    detection = picture.recent_detections[0]
    assert (detection.node_id, detection.local_sequence, detection.label_id) == (HOST_NODE, 1, ROBIN)
    bearing = picture.couple_bearings[0]
    assert (bearing.call_id, bearing.host_node_id, bearing.nearer_node) == (4, HOST_NODE, HOST_NODE)
    assert bearing.tdoa_sigma_s == pytest.approx(2.5e-5) and bearing.session_time_s == pytest.approx(103.0)
    assert picture.classifier.state == "ready" and picture.classifier.latency_ms_mean == pytest.approx(230.5)
    assert picture.seam.windows_on_duty == 21 and picture.seam.reports_rejected_not_in_session == 0
    joiner = parse_session_picture(extract_status_lines(dumpsys_text(JOINER_NODE, 1010.0, 0.0))["SESSION_PICTURE"])
    assert joiner.classifier is None


def test_kotlin_lines_score_end_to_end_with_jittered_pulls():
    # Both phones mirror the same detections and bearing; each pull's
    # refitted clock shifts every session time by a few ms.
    pulls = [
        pull("host", HOST_NODE, 1010.0, 0.0004, with_bearing=False),
        pull("join", JOINER_NODE, 1010.5, -0.0046),
        pull("host", HOST_NODE, 1012.0, 0.0029),
        pull("join", JOINER_NODE, 1012.5, 0.0013),
    ]
    geometry = {"phone_a_xy": PHONE_A_XY, "phone_b_xy": PHONE_B_XY, "speaker_xy": SPEAKER_XY, "phone_a_role": "join",
                "speed_of_sound_m_per_s": SPEED_OF_SOUND, "sigma_multiple": 2.0}
    report = summarise_session(pulls, PLAYLIST, None, SETTINGS, geometry=geometry)
    assert report["detection_count"] == 3
    phones = {phone["role"]: phone for phone in report["phones"]}
    host, joiner = phones["host"], phones["join"]
    assert host["top1_hits"] == 1 and host["false_detections"] == 0
    assert joiner["top1_hits"] == 1
    assert host["classifier"]["latency_ms_max"] == pytest.approx(410.0) and joiner["classifier"] is None
    assert host["seam"]["detections_reported"] == 2
    assert joiner["seam"]["stage1_triggers_opened"] == 0  # "nothing triggered" on the joiner
    bearings = report["bearings"]
    assert bearings["bearing_count"] == 1 and bearings["scored_count"] == 1
    row = bearings["rows"][0]
    assert row["call_id"] == 4 and row["clip"] == "amro.wav" and row["species_correct"] is True
    assert row["cone_error_deg"] == pytest.approx(0.0, abs=1e-6)  # perfect phone against the range-difference truth
    assert abs(row["midpoint_cone_error_deg"]) > 1.0
    assert row["within_sigma"] is True and row["matched_ray"] == row["true_side"] and row["nearer_node_correct"] is True
    text = format_report(report)
    assert "no classifier block" in text and "windows_on_duty 0" in text


def test_regional_verdicts_and_check_state_parse_and_stay_optional():
    payload = {
        "self_node_id": HOST_NODE, "session_time_ns": 110_000_000_000, "host_node_id": HOST_NODE,
        "recent_detections": [{"node_id": HOST_NODE, "local_sequence": 1, "label_id": ROBIN, "score": 0.8,
                               "regional_likelihood": "unlikely", "occurrence": 0.001}],
        "calls": [{"call_id": 1, "label_id": ROBIN, "best_score": 0.8, "node_ids": [HOST_NODE],
                   "regional_likelihood": "likely", "occurrence": 0.99}],
        "classifier": {"state": "ready", "regional": {"state": "active", "week": 45, "occurrence_threshold": 0.03}},
    }
    picture = parse_session_picture(payload)
    assert (picture.recent_detections[0].regional_likelihood, picture.recent_detections[0].occurrence) == ("unlikely", pytest.approx(0.001))
    assert (picture.calls[0].regional_likelihood, picture.calls[0].occurrence) == ("likely", pytest.approx(0.99))
    regional = picture.classifier.regional
    assert (regional.state, regional.week, regional.occurrence_threshold) == ("active", 45, pytest.approx(0.03))
    # Pictures from builds before the regional check carry none of these keys.
    older = parse_session_picture(extract_status_lines(dumpsys_text(HOST_NODE, 1010.0, 0.0))["SESSION_PICTURE"])
    assert older.recent_detections[0].regional_likelihood is None and older.classifier.regional is None
