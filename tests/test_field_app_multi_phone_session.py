"""Host + N joiner bench tooling (scripts/field_app): devices.json roles,
launch extras, SESSION_ENTRY parsing, session health checks and N-phone
scoring. Pure logic only; nothing here talks to adb."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "field_app"))

from phone_screenshots import parse_night_mode, parse_theme_list, screenshot_file_name  # noqa: E402
from score_session import summarise_session  # noqa: E402
from session_device_roles import (  # noqa: E402
    apply_serial_rules, is_joiner_role, joiner_role_name, parse_serial_overrides, resolve_session_device_names,
)
from session_entry_status import (  # noqa: E402
    SessionEntryLineMissing, parse_session_entry, session_entry_from_dumpsys, wrong_join_code_with_same_lookup,
)
from session_health_checks import (  # noqa: E402
    evaluate_live_ranges, node_pair_tape_distances, pictures_with_wrong_node_count, roles_not_joined, roles_not_sealed,
    roles_without_pictures,
)
from session_launch_extras import SessionEntryOptions, parse_models_argument, session_launch_extras  # noqa: E402
from session_picture_pulls import pull_record_from_raw_dump  # noqa: E402
from session_scoring import MatchSettings  # noqa: E402
import chirp_lab_devices  # noqa: E402
from chirp_lab_devices import DEVICES_FILE, load_lab_config, start_activity  # noqa: E402  (on sys.path via session_device_roles)

RAW_DEVICES = json.loads(DEVICES_FILE.read_text())
HOST_NODE, FIRST_JOINER_NODE, SECOND_JOINER_NODE = 11, 22, 33
ROBIN = 11173
SETTINGS = MatchSettings(classification_window_s=3.0, match_tolerance_s=1.0)
TRUE_OFFSET_S = 900.0
NANOSECONDS = 1e9


# --- devices.json roles -----------------------------------------------------

AM_START_REPLY = """Starting: Intent {{ cmp=com.minimappr.field/.android.debug.ScriptLaunchActivity (has extras) }}
Status: {status}
LaunchState: WARM
Activity: com.minimappr.field/{activity}
Complete
"""


def _start_with_reply(monkeypatch, reply):
    commands = []
    monkeypatch.setattr(chirp_lab_devices, "shell", lambda config, device, command, check=True: commands.append(command) or reply)
    config = load_lab_config()
    start_activity(config, config.session_device("host"), {"mode": "capture"})
    return commands


@pytest.mark.parametrize(
    ("status", "activity"),
    [("ok", ".android.FieldMainActivity"), ("timeout", ".android.debug.ScriptLaunchActivity"), ("ok", "com.other.app.Screen")],
)
def test_a_start_that_missed_the_script_screen_fails_loudly(monkeypatch, status, activity):
    with pytest.raises(RuntimeError, match="did not reach"):
        _start_with_reply(monkeypatch, AM_START_REPLY.format(status=status, activity=activity))


def test_a_start_without_a_report_fails_loudly(monkeypatch):
    with pytest.raises(RuntimeError, match="did not reach"):
        _start_with_reply(monkeypatch, "Error: Activity class does not exist.")


@pytest.mark.parametrize("activity", [".android.debug.ScriptLaunchActivity", "com.minimappr.field.android.debug.ScriptLaunchActivity"])
def test_scripts_start_runs_through_the_debug_only_screen(monkeypatch, activity):
    commands = _start_with_reply(monkeypatch, AM_START_REPLY.format(status="ok", activity=activity))
    assert commands == ["am start -W -n com.minimappr.field/com.minimappr.field.android.debug.ScriptLaunchActivity --es mode capture"]
    debug_manifest = (chirp_lab_devices.REPO_ROOT / "field-app/androidApp/src/debug/AndroidManifest.xml").read_text(encoding="utf-8")
    assert 'android:name=".debug.ScriptLaunchActivity"' in debug_manifest


def test_joiner_role_names_keep_two_phone_name_first():
    assert [joiner_role_name(index) for index in range(3)] == ["join", "join2", "join3"]
    assert is_joiner_role("join") and is_joiner_role("join3")
    assert not is_joiner_role("host") and not is_joiner_role("joinx")
    with pytest.raises(ValueError):
        joiner_role_name(-1)


def test_default_roles_are_the_historic_two_phone_pair():
    assert resolve_session_device_names(RAW_DEVICES) == {"host": RAW_DEVICES["session_roles"]["host"], "join": RAW_DEVICES["session_roles"]["join"]}
    # A single string (old --joiner-device) still works.
    assert resolve_session_device_names(RAW_DEVICES, joiner_device_names="sm_a037f") == {"host": "pixel7a", "join": "sm_a037f"}


def test_all_joiners_gives_the_triangle_bench():
    assert resolve_session_device_names(RAW_DEVICES, use_all_joiners=True) == {"host": "pixel7a", "join": "sm_a037f", "join2": "pixel3a"}


def test_explicit_joiners_keep_order_and_bad_selections_fail_loudly():
    names = resolve_session_device_names(RAW_DEVICES, "sm_a037f", ["pixel3a", "pixel7a"])
    assert names == {"host": "sm_a037f", "join": "pixel3a", "join2": "pixel7a"}
    with pytest.raises(ValueError, match="unknown"):
        resolve_session_device_names(RAW_DEVICES, joiner_device_names=["nope"])
    with pytest.raises(ValueError, match="more than one"):
        resolve_session_device_names(RAW_DEVICES, joiner_device_names=["pixel7a"])
    with pytest.raises(ValueError, match="not both"):
        resolve_session_device_names(RAW_DEVICES, joiner_device_names=["pixel3a"], use_all_joiners=True)
    with pytest.raises(ValueError, match="session_joiners"):
        resolve_session_device_names({key: value for key, value in RAW_DEVICES.items() if key != "session_joiners"}, use_all_joiners=True)


def test_wifi_keeps_an_ip_port_serial_and_overrides_win():
    wifi = apply_serial_rules(load_lab_config(use_wifi=True), RAW_DEVICES, use_wifi=True)
    assert wifi.devices["pixel3a"].serial == RAW_DEVICES["devices"]["pixel3a"]["serial"]
    assert wifi.devices["pixel7a"].serial == f"{RAW_DEVICES['devices']['pixel7a']['wifi_ip']}:{RAW_DEVICES['wifi_adb_port']}"
    usb = apply_serial_rules(load_lab_config(), RAW_DEVICES, use_wifi=False, serial_overrides=parse_serial_overrides(["pixel3a=10.0.0.9:4321"]))
    assert usb.devices["pixel3a"].serial == "10.0.0.9:4321"
    assert usb.devices["pixel7a"].serial == RAW_DEVICES["devices"]["pixel7a"]["serial"]
    with pytest.raises(ValueError):
        parse_serial_overrides(["pixel3a"])
    with pytest.raises(ValueError, match="unknown"):
        apply_serial_rules(load_lab_config(), RAW_DEVICES, False, {"ghost": "1.2.3.4:5"})


# --- launch extras ----------------------------------------------------------

COMMON = {"mode": "session", "run_id": "r1", "periodic_ms": 10_000}


def test_lan_extras_are_unchanged_from_the_historic_contract():
    host = session_launch_extras(COMMON, "host")
    assert host == {**COMMON, "session_role": "host", "host_address": None}
    joiner = session_launch_extras(COMMON, "join2", host_address="192.168.1.30:47480")
    assert joiner["session_role"] == "join" and joiner["host_address"] == "192.168.1.30:47480"
    assert "transport" not in joiner and "relay_url" not in joiner


def test_relay_extras_carry_transport_url_code_and_models():
    entry = SessionEntryOptions(transport="relay", relay_url="http://192.168.1.20:8787", models=parse_models_argument("birdnet, drone_head,"))
    host = session_launch_extras(COMMON, "host", entry)
    assert (host["transport"], host["relay_url"], host["models"]) == ("relay", "http://192.168.1.20:8787", "birdnet,drone_head")
    assert "join_code" not in host
    joiner = session_launch_extras(COMMON, "join", entry, join_code="ABCD-123456")
    assert joiner["join_code"] == "ABCD-123456" and joiner["session_role"] == "join"
    with pytest.raises(ValueError, match="join code"):
        session_launch_extras(COMMON, "join", entry)
    with pytest.raises(ValueError):
        session_launch_extras(COMMON, "host", entry, join_code="ABCD-123456")
    with pytest.raises(ValueError, match="relay_url"):
        SessionEntryOptions(transport="relay")
    with pytest.raises(ValueError):
        SessionEntryOptions(transport="bluetooth")


# --- SESSION_ENTRY ----------------------------------------------------------

def test_session_entry_line_parses_tolerantly():
    payload = {"transport": "relay", "state": "hosting_cellular", "join_code": "ABCD-123456", "member_count": 3,
               "failed_attempts": 1, "maximum_failed_attempts": 5, "relay_connected": True, "extra_future_key": [1]}
    dump = f"FIELD_SERVICE {{\"state\":\"running\"}}\n  SESSION_ENTRY {json.dumps(payload)}\nSYNC_STATUS {{\"joined\":true}}\n"
    entry = session_entry_from_dumpsys(dump)
    assert (entry.transport, entry.state, entry.join_code, entry.member_count) == ("relay", "hosting_cellular", "ABCD-123456", 3)
    assert (entry.failed_attempts, entry.maximum_failed_attempts, entry.relay_connected) == (1, 5, True)
    assert entry.raw["extra_future_key"] == [1]
    camel = parse_session_entry({"transport": "lan", "state": "HostingWifi", "memberCount": "2", "joinCode": None})
    assert (camel.state, camel.member_count, camel.join_code) == ("hosting_wifi", 2, None)
    assert parse_session_entry({"state": "HOSTING_CELLULAR"}).state == "hosting_cellular"
    assert parse_session_entry({}).member_count is None


def test_missing_session_entry_line_fails_loudly():
    with pytest.raises(SessionEntryLineMissing, match="before phase I1"):
        session_entry_from_dumpsys('FIELD_SERVICE {"state":"running"}\nSYNC_STATUS {"joined":true}\n')
    with pytest.raises(SessionEntryLineMissing, match="not running"):
        session_entry_from_dumpsys("")
    with pytest.raises(SessionEntryLineMissing):
        session_entry_from_dumpsys("SESSION_ENTRY {broken\n")


def test_session_entry_reaches_pull_records():
    record = pull_record_from_raw_dump("host", 'SESSION_ENTRY {"transport":"relay","member_count":2}\n')
    assert record["session_entry"] == {"transport": "relay", "member_count": 2}


def test_wrong_join_code_keeps_lookup_and_changes_every_digit():
    assert wrong_join_code_with_same_lookup("ABCD-123459") == "ABCD-234560"
    assert wrong_join_code_with_same_lookup("abcd 000000") == "abcd-111111"
    with pytest.raises(ValueError):
        wrong_join_code_with_same_lookup("ABCD-12345")
    with pytest.raises(ValueError):
        wrong_join_code_with_same_lookup("ABCD-12345X")


# --- health checks ----------------------------------------------------------

def test_join_and_seal_checks_cover_every_joiner():
    statuses = {"host": {"transport_unsealed": False}, "join": {"joined": True, "transport_unsealed": False}, "join2": {"joined": False}}
    assert roles_not_joined(statuses) == ["join2"]
    assert roles_not_sealed(statuses) == ["join2"]  # missing key is not sealed
    assert roles_not_sealed({"host": {"transport_unsealed": True}}) == ["host"]


def test_single_joiner_range_check_matches_the_historic_behaviour():
    passing = evaluate_live_ranges({"peers": [{"node_id": 22, "range_m": 1.02}]}, 1, 1.0, 0.05)
    assert passing.failures == [] and "error +0.0200" in passing.lines[0]
    assert evaluate_live_ranges({"peers": []}, 1, 1.0, 0.05).failures == ["no live range to the joiner"]


def test_triangle_range_check_needs_every_side():
    pairs = [{"first_node_id": 11, "second_node_id": 22, "distance_m": 0.51},
             {"first_node_id": 11, "second_node_id": 33, "distance_m": 0.49},
             {"first_node_id": 22, "second_node_id": 33, "distance_m": 0.58}]
    outcome = evaluate_live_ranges({"ranged_pairs": pairs}, 2, 0.50, 0.05)
    assert len(outcome.lines) == 3 and len(outcome.failures) == 1 and "22-33" in outcome.failures[0]
    short = evaluate_live_ranges({"ranged_pairs": pairs[:2]}, 2, 0.50, 0.05)
    assert any("only 2 of 3" in failure for failure in short.failures)


def ranged_pair(first_node_id, second_node_id, distance_m):
    return {"first_node_id": first_node_id, "second_node_id": second_node_id, "distance_m": distance_m}


TRIANGLE_RANGED_PAIRS = [ranged_pair(11, 22, 0.51), ranged_pair(11, 33, 0.41), ranged_pair(22, 33, 0.58)]


def test_per_pair_tape_distances_score_each_pair_against_its_own_tape():
    tapes = {frozenset((11, 22)): 0.50, frozenset((11, 33)): 0.40, frozenset((22, 33)): 0.60}
    outcome = evaluate_live_ranges({"ranged_pairs": TRIANGLE_RANGED_PAIRS}, 2, None, 0.05, tapes)
    assert outcome.failures == [] and len(outcome.lines) == 3
    assert "11-22" in outcome.lines[0] and "vs tape 0.500" in outcome.lines[0]
    assert "vs tape 0.600" in outcome.lines[2]


def test_per_pair_tape_distance_failure_names_only_the_off_pair():
    tapes = {frozenset((11, 22)): 0.50, frozenset((11, 33)): 0.40, frozenset((22, 33)): 0.80}
    outcome = evaluate_live_ranges({"ranged_pairs": TRIANGLE_RANGED_PAIRS}, 2, None, 0.05, tapes)
    assert len(outcome.failures) == 1 and "22-33" in outcome.failures[0]


def test_pair_without_a_tape_distance_is_unscored_not_failed():
    tapes = {frozenset((11, 22)): 0.50, frozenset((11, 33)): 0.40}
    outcome = evaluate_live_ranges({"ranged_pairs": TRIANGLE_RANGED_PAIRS}, 2, None, 0.05, tapes)
    assert outcome.failures == []
    assert any("22-33" in line and "unscored" in line for line in outcome.lines)


def test_pair_without_a_tape_distance_falls_back_to_the_single_distance_when_given():
    tapes = {frozenset((11, 22)): 0.50}
    outcome = evaluate_live_ranges({"ranged_pairs": TRIANGLE_RANGED_PAIRS}, 2, 0.60, 0.05, tapes)
    assert not any("unscored" in line for line in outcome.lines)
    assert any("22-33" in line and "vs tape 0.600" in line for line in outcome.lines)
    assert len(outcome.failures) == 1 and "11-33" in outcome.failures[0]  # 0.41 m measured against the 0.60 m fallback


def test_per_pair_tape_distance_is_order_independent():
    reversed_pairs = [ranged_pair(22, 11, 0.51), ranged_pair(33, 11, 0.41), ranged_pair(33, 22, 0.58)]
    tapes = {frozenset((11, 22)): 0.50, frozenset((33, 11)): 0.40, frozenset((22, 33)): 0.60}
    assert evaluate_live_ranges({"ranged_pairs": reversed_pairs}, 2, None, 0.05, tapes).failures == []
    assert evaluate_live_ranges({"ranged_pairs": TRIANGLE_RANGED_PAIRS}, 2, None, 0.05, tapes).failures == []


def test_mapped_pair_that_never_ranged_is_a_failure():
    tapes = {frozenset((11, 22)): 0.50, frozenset((11, 33)): 0.40, frozenset((22, 44)): 0.60}
    outcome = evaluate_live_ranges({"ranged_pairs": TRIANGLE_RANGED_PAIRS}, 2, None, 0.05, tapes)
    assert any("22-44" in failure and "no live range" in failure for failure in outcome.failures)


def test_per_pair_mapping_needs_exactly_two_node_ids_per_key():
    with pytest.raises(ValueError):
        evaluate_live_ranges({"ranged_pairs": TRIANGLE_RANGED_PAIRS}, 2, None, 0.05, {frozenset((11,)): 0.5})
    with pytest.raises(ValueError):
        evaluate_live_ranges({"ranged_pairs": TRIANGLE_RANGED_PAIRS}, 2, None, 0.05)


def test_cli_pair_rows_map_device_names_to_node_id_keys():
    node_ids = {"pixel7a": 11, "sm_a037f": 22}
    mapping, failures = node_pair_tape_distances([("sm_a037f", "pixel7a", 0.5)], node_ids)
    assert mapping == {frozenset((11, 22)): 0.5} and failures == []
    mapping, failures = node_pair_tape_distances([("pixel7a", "pixel3a", 0.5)], node_ids)
    assert mapping == {} and "pixel3a" in failures[0]


def node_picture(node_ids):
    return {"self_node_id": node_ids[0], "nodes": [{"node_id": node_id} for node_id in node_ids]}


def test_every_picture_must_show_every_node_after_the_join():
    records = [
        {"type": "pull", "role": "join2", "mac_before_s": 5.0, "session_picture": node_picture([33])},  # before the window
        {"type": "pull", "role": "host", "mac_before_s": 20.0, "session_picture": node_picture([11, 22, 33])},
        {"type": "pull", "role": "join", "mac_before_s": 20.1, "session_picture": node_picture([22, 11])},
        {"type": "pull", "role": "join2", "mac_before_s": 20.2, "session_picture": None},
    ]
    offenders = pictures_with_wrong_node_count(records, 3, not_before_mac_s=10.0)
    assert [(row["role"], row["node_count"]) for row in offenders] == [("join", 2)]
    assert roles_without_pictures(records, ["host", "join", "join2"], not_before_mac_s=10.0) == ["join2"]


# --- N-joiner scoring -------------------------------------------------------

def session_time_ns(mac_s):
    return int((mac_s - TRUE_OFFSET_S) * NANOSECONDS)


def three_phone_pull(role, self_node, snapshot_mac_s, detections, bearings):
    picture = {
        "self_node_id": self_node, "host_node_id": HOST_NODE, "session_time_ns": session_time_ns(snapshot_mac_s),
        "nodes": [{"node_id": node} for node in (HOST_NODE, FIRST_JOINER_NODE, SECOND_JOINER_NODE)],
        "recent_detections": [{"node_id": node, "local_sequence": 1, "label_id": ROBIN, "score": 0.8, "session_time_ns": session_time_ns(mac)}
                              for node, mac in detections],
        "couple_bearings": bearings,
    }
    return {"type": "pull", "role": role, "mac_before_s": snapshot_mac_s - 0.05, "mac_after_s": snapshot_mac_s + 0.05,
            "session_picture": picture, "sync_status": {"node_id": self_node}}


def test_three_phone_session_scores_every_phone_and_every_pair():
    playlist = [{"type": "clip", "index": 0, "file": "amro.wav", "role": "bird", "mac_start_s": 1000.0, "mac_end_s": 1006.0,
                 "expected_common_name": "American Robin", "expected_scientific_name": None, "expected_label_id": ROBIN}]
    # Equilateral 0.5 m triangle; speaker far along +north.
    positions = {"host": (0.0, 0.0), "join": (0.5, 0.0), "join2": (0.25, 0.25 * math.sqrt(3))}
    speaker = (0.25, 5.0)
    bearings = [
        {"call_id": 1, "node_a": HOST_NODE, "node_b": FIRST_JOINER_NODE, "cone_angle_rad": math.radians(90.0), "label_id": ROBIN,
         "session_time_ns": session_time_ns(1002.0)},
        {"call_id": 2, "node_a": FIRST_JOINER_NODE, "node_b": SECOND_JOINER_NODE, "cone_angle_rad": math.radians(60.0), "label_id": ROBIN,
         "session_time_ns": session_time_ns(1002.0)},
    ]
    detections = [(HOST_NODE, 1000.5), (FIRST_JOINER_NODE, 1000.5), (SECOND_JOINER_NODE, 1000.5)]
    pulls = [
        three_phone_pull("host", HOST_NODE, 1030.0, detections, bearings),
        three_phone_pull("join", FIRST_JOINER_NODE, 1030.2, [], []),
        three_phone_pull("join2", SECOND_JOINER_NODE, 1030.4, [], []),
    ]
    geometry = {"positions_by_role": positions, "speaker_xy": speaker, "speed_of_sound_m_per_s": 343.0, "sigma_multiple": 2.0}
    report = summarise_session(pulls, playlist, None, SETTINGS, geometry=geometry)
    assert report["node_id_by_role"] == {"host": HOST_NODE, "join": FIRST_JOINER_NODE, "join2": SECOND_JOINER_NODE}
    assert {phone["role"]: phone["top1_hits"] for phone in report["phones"]} == {"host": 1, "join": 1, "join2": 1}
    scored = [row for row in report["bearings"]["rows"] if "skipped" not in row]
    assert {(row["node_a"], row["node_b"]) for row in scored} == {(HOST_NODE, FIRST_JOINER_NODE), (FIRST_JOINER_NODE, SECOND_JOINER_NODE)}
    assert [phone["role"] for phone in report["bearings"]["phones"]] == ["host", "join", "join2"]


# --- screenshots ------------------------------------------------------------

def test_screenshot_helpers():
    assert parse_theme_list("light,dark") == ["light", "dark"]
    assert parse_theme_list("current") == ["current"]
    for bad in ("", "sepia", "current,dark"):
        with pytest.raises(ValueError):
            parse_theme_list(bad)
    assert parse_night_mode("Night mode: yes\n") == "yes"
    assert parse_night_mode("garbage") is None
    assert screenshot_file_name("join2", "pixel3a", "dark", "live screen") == "join2_pixel3a_dark_live-screen.png"
