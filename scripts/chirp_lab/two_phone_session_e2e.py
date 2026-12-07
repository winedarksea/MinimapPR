#!/usr/bin/env python3
"""Live session end to end (plan B.5), host + one or more joiners: the Pixel
hosts, the joiners join over Wi-Fi (NSD by default, or --host-address), and
the host's SYNC_STATUS is polled over dumpsys until enough chirp rounds have
completed. Asserts every joiner joined, rounds keep completing and the live
range is within --tolerance-m of --tape-distance-m (one joiner: the host's
peer range; N joiners: every side of the N+1-phone figure in ranged_pairs,
e.g. the 50 cm triangle; --pair-tape-distance-m DEVICE_A DEVICE_B METRES gives each pair its own tape). With --lock the screens are turned off after the
join and the run continues (the 15-minute locked run).

Joiners: repeat --joiner-device (``--joiner-device sm_a037f --joiner-device
pixel3a``) or pass --all-joiners for devices.json session_joiners. With
neither, session_roles.join joins as before. For the cloud relay use
scripts/field_app/relay_session_e2e.py.

Writes every poll to data/field_phase1/<date>_<label>_session/polls.jsonl;
with --shadow-wav both phones also record chirp-lab bundles, so
`sync_spike analyse` can cross-check the live numbers. Standard library only.

App flow (opt-in, scripts/field_app): --install-apk, --push-model and
--wake-screens prepare both phones; --play-calls plays the known test calls
from the Mac once --play-after-rounds chirp rounds have completed, polls
SESSION_PICTURE throughout, then scores species and (with --phone-a-xy
--phone-b-xy --speaker-xy, or --phone-xy ROLE=x,y per phone) the bearings.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time

from pathlib import Path

from chirp_lab_devices import REPO_ROOT, broadcast, service_status, shell, start_activity

sys.path.insert(0, str(REPO_ROOT / "scripts" / "field_app"))
from field_app_flow import (  # noqa: E402
    DEFAULT_DEBUG_APK_PATH, DEFAULT_SETTLE_AFTER_PLAYBACK_S, BackgroundPlayback, install_debug_apk, push_birdnet_model, wake_screen,
)
from play_test_calls import add_playlist_arguments, playback_options_from_arguments, playlist_from_arguments  # noqa: E402
from score_session import add_scoring_arguments, format_report, score_from_arguments  # noqa: E402
from session_device_roles import ROLE_HOST, add_device_selection_arguments, joiner_devices, session_devices_from_arguments  # noqa: E402
from session_health_checks import (  # noqa: E402
    evaluate_live_ranges, node_pair_tape_distances, peer_rows, roles_not_joined, stale_diagnostics_failure,
)
from session_launch_extras import SessionEntryOptions, parse_models_argument, session_launch_extras  # noqa: E402
from session_picture_pulls import read_pull_records  # noqa: E402

POLL_INTERVAL_S = 2.0
JOIN_TIMEOUT_S = 60.0
# Host advertises (NSD) before the first joiner looks for it.
HOST_START_LEAD_S = 3.0
# Enough chirp rounds for a live baseline before the first test call.
DEFAULT_PLAY_AFTER_ROUNDS = 3


def parse_pair_tape_distance_arguments(parser: argparse.ArgumentParser, rows: list[list[str]] | None) -> list[tuple[str, str, float]]:
    parsed = []
    for first_name, second_name, metres_text in rows or []:
        try:
            parsed.append((first_name, second_name, float(metres_text)))
        except ValueError:
            parser.error(f"--pair-tape-distance-m METRES must be a number, got {metres_text!r}")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wifi", action="store_true")
    parser.add_argument("--label", default="session")
    parser.add_argument("--tape-distance-m", type=float, help="single tape distance for every side (or the fallback for pairs without --pair-tape-distance-m)")
    parser.add_argument(
        "--pair-tape-distance-m", nargs=3, action="append", metavar=("DEVICE_A", "DEVICE_B", "METRES"),
        help="tape distance for one pair of devices.json names; repeat per pair (3-phone bench). Works with or without --tape-distance-m",
    )
    parser.add_argument("--tolerance-m", type=float, default=0.05)
    parser.add_argument("--minimum-rounds", type=int, default=10)
    parser.add_argument("--duration-s", type=float, default=120.0)
    parser.add_argument("--temperature-c", type=float, default=20.0)
    parser.add_argument("--periodic-ms", type=int, default=5_000)
    parser.add_argument("--lead-ms", type=int, default=1_000)
    parser.add_argument("--host-address", help="ip:port for the joiner (skips NSD)")
    parser.add_argument("--lock", action="store_true", help="screens off after the join")
    parser.add_argument("--shadow-wav", action="store_true")
    parser.add_argument("--models", help="comma-separated chain member ids to enable (launch extra `models`; needs an I1+ APK)")
    flow = parser.add_argument_group("app flow (opt-in)")
    add_device_selection_arguments(flow)
    flow.add_argument("--install-apk", nargs="?", const=DEFAULT_DEBUG_APK_PATH, type=Path, help="adb install -r -g (default: the debug APK)")
    flow.add_argument("--push-model", action="store_true", help="field-app/scripts/push_birdnet_model.sh on both phones")
    flow.add_argument("--wake-screens", action="store_true")
    flow.add_argument("--play-calls", action="store_true", help="play test calls after the join, poll SESSION_PICTURE, score")
    flow.add_argument("--play-after-rounds", type=int, default=DEFAULT_PLAY_AFTER_ROUNDS)
    flow.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_AFTER_PLAYBACK_S, help="keep polling this long after the last clip")
    add_playlist_arguments(parser)
    add_scoring_arguments(parser, include_temperature=False)
    arguments = parser.parse_args()
    if arguments.tape_distance_m is None and not arguments.pair_tape_distance_m:
        parser.error("give --tape-distance-m, --pair-tape-distance-m, or both")
    pair_tape_distances = parse_pair_tape_distance_arguments(parser, arguments.pair_tape_distance_m)

    config, devices_by_role = session_devices_from_arguments(arguments)
    device_names_in_session = {device.name for device in devices_by_role.values()}
    for first_name, second_name, _ in pair_tape_distances:
        if {first_name, second_name} - device_names_in_session:
            parser.error(f"--pair-tape-distance-m names a device not in this session: {first_name} {second_name}")
    if len({frozenset((first_name, second_name)) for first_name, second_name, _ in pair_tape_distances}) != len(pair_tape_distances):
        parser.error("--pair-tape-distance-m given twice for the same pair")
    host, joiners_by_role = devices_by_role[ROLE_HOST], joiner_devices(devices_by_role)
    print("roles: " + ", ".join(f"{role}={device.name} ({device.serial})" for role, device in devices_by_role.items()))
    for device in devices_by_role.values():
        if arguments.install_apk:
            print(f"installing {arguments.install_apk.name} on {device.name}")
            install_debug_apk(config, device, arguments.install_apk)
        if arguments.push_model:
            print(f"pushing BirdNET model to {device.name}")
            push_birdnet_model(config, device)
        if arguments.wake_screens:
            wake_screen(config, device)
    run_id = f"{dt.datetime.now():%Y%m%d_%H%M%S}_{arguments.label}"
    output_directory = REPO_ROOT / "data" / "field_phase1" / f"{dt.date.today():%Y%m%d}_{arguments.label}_session"
    output_directory.mkdir(parents=True, exist_ok=True)
    common = {
        "mode": "session",
        "run_id": run_id,
        "temperature_c": arguments.temperature_c,
        "periodic_ms": arguments.periodic_ms,
        "lead_ms": arguments.lead_ms,
        "shadow_wav": arguments.shadow_wav,
    }
    entry = SessionEntryOptions(models=parse_models_argument(arguments.models))
    start_activity(config, host, session_launch_extras(common, ROLE_HOST, entry))
    time.sleep(HOST_START_LEAD_S)
    for role, joiner in joiners_by_role.items():
        start_activity(config, joiner, session_launch_extras(common, role, entry, host_address=arguments.host_address))

    polls = (output_directory / "polls.jsonl").open("a")
    playback = None
    if arguments.play_calls:
        playback = BackgroundPlayback(
            config, devices_by_role, playlist_from_arguments(arguments), playback_options_from_arguments(arguments, dry_run=False),
            output_directory / f"{run_id}_playback.jsonl", output_directory / f"{run_id}_pulls.jsonl", arguments.settle_s,
        )
    failures: list[str] = []
    started = time.time()
    joined_at = None
    joined_at_by_role: dict[str, float] = {}
    locked = False
    last_host_status: dict = {}
    node_id_by_role: dict[str, int] = {}
    while time.time() - started < arguments.duration_s or (playback is not None and playback.started and not playback.done):
        time.sleep(POLL_INTERVAL_S)
        statuses = {role: service_status(config, device).get("SYNC_STATUS", {}) for role, device in devices_by_role.items()}
        node_id_by_role.update({role: status["node_id"] for role, status in statuses.items() if status.get("node_id") is not None})
        host_status = statuses[ROLE_HOST]
        # "joiner" stays the first joiner's status so old polls.jsonl readers keep working.
        polls.write(json.dumps({"t": time.time() - started, "host": host_status, "joiner": statuses.get("join", {}),
                                "joiners": {role: statuses[role] for role in joiners_by_role}}) + "\n")
        polls.flush()
        last_host_status = host_status or last_host_status
        for role in joiners_by_role:
            joiner_status = statuses[role]
            if role not in joined_at_by_role and joiner_status.get("joined"):
                joined_at_by_role[role] = time.time() - started
                print(f"{role} ({joiners_by_role[role].name}) joined after {joined_at_by_role[role]:.1f} s (session clock offset {joiner_status.get('session_clock_offset_ms')} ms, best RTT {joiner_status.get('session_clock_best_round_trip_ms')} ms)")
        if joined_at is None and not roles_not_joined(statuses):
            joined_at = time.time() - started
            if arguments.lock and not locked:
                for device in devices_by_role.values():
                    shell(config, device, "input keyevent KEYCODE_SLEEP")
                locked = True
                print("screens locked")
        if joined_at is None and time.time() - started > JOIN_TIMEOUT_S:
            missing = roles_not_joined(statuses)
            failures.append(f"joiner(s) {missing} did not join within {JOIN_TIMEOUT_S:.0f} s: {[statuses[role] for role in missing]}")
            break
        if playback is not None and not playback.started and joined_at is not None and host_status.get("rounds_completed", 0) >= arguments.play_after_rounds:
            print("starting test-call playback")
            playback.start()
        rows = peer_rows(host_status)
        ranges = ", ".join(f"{row['node_id']}: {row.get('range_m')} m, θ {row.get('round_clock_offset_us')} µs, {row.get('rate_offset_ppm')} ppm" for row in rows)
        print(f"t={time.time() - started:6.1f}s rounds={host_status.get('rounds_completed')} {ranges}")
    if playback is not None:
        playback.join()
    for device in [*joiners_by_role.values(), host]:
        broadcast(config, device, "SESSION_STOP")

    scoring_report = None
    if playback is not None:
        if not playback.started:
            failures.append(f"test calls never played (needs every joiner joined and {arguments.play_after_rounds} rounds)")
        elif playback.error is not None:
            failures.append(f"playback failed: {playback.error}")
        else:
            scoring_report = score_from_arguments(arguments, read_pull_records(playback.pulls_path), playback.playlist_log_path)
            (output_directory / f"{run_id}_score.json").write_text(json.dumps(scoring_report, indent=2))
            print(format_report(scoring_report))
            if "error" in scoring_report:
                failures.append(f"scoring: {scoring_report['error']}")

    rounds = last_host_status.get("rounds_completed", 0)
    if rounds < arguments.minimum_rounds:
        failures.append(f"only {rounds} rounds completed (need {arguments.minimum_rounds})")
    pair_tape_distance_by_node_pair = None
    if pair_tape_distances:
        node_id_by_device_name = {device.name: node_id_by_role[role] for role, device in devices_by_role.items() if role in node_id_by_role}
        pair_tape_distance_by_node_pair, pair_failures = node_pair_tape_distances(pair_tape_distances, node_id_by_device_name)
        failures += pair_failures
    ranges = evaluate_live_ranges(
        last_host_status, len(joiners_by_role), arguments.tape_distance_m, arguments.tolerance_m, pair_tape_distance_by_node_pair,
    )
    for line in ranges.lines:
        print(f"final {line}")
    failures += ranges.failures
    stale = stale_diagnostics_failure(last_host_status)
    if stale:
        failures.append(stale)
    if last_host_status.get("muted_node_ids"):
        failures.append(f"muted nodes: {last_host_status['muted_node_ids']}")
    summary = {
        "run_id": run_id, "tape_distance_m": arguments.tape_distance_m, "locked": locked, "joined_after_s": joined_at,
        "devices_by_role": {role: device.name for role, device in devices_by_role.items()}, "joined_after_s_by_role": joined_at_by_role,
        "final_host_status": last_host_status, "scoring": scoring_report, "failures": failures,
    }
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=2))
    print("PASS" if not failures else "FAIL:\n  " + "\n  ".join(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
