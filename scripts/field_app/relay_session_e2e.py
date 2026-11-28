#!/usr/bin/env python3
"""Cloud-relay session end to end (plan verification 4.3), host + N joiners.

Needs the local relay running (run_local_relay.sh prints --relay-url) and an
APK with the phase-I1 relay transport (launch extras ``transport relay``,
``relay_url``, ``join_code``; dumpsys line ``SESSION_ENTRY``, see
session_entry_status.py for the expected keys).

Steps:
1. GET <relay>/v1/health from the Mac (fails fast when the relay is down).
2. Host starts with ``transport relay``; its SESSION_ENTRY must show a join
   code within --entry-timeout-s. A missing SESSION_ENTRY line fails loudly.
3. Wrong-code check (skip with --skip-wrong-code-check): the first joiner
   types the code with every secret digit changed; the host's
   ``failed_attempts`` must rise and that joiner must not join. It is then
   stopped and relaunched with the right code.
4. Every joiner starts with the real code. Asserts: all joined, every phone
   sealed (SYNC_STATUS ``transport_unsealed`` false), host ``member_count``
   = N+1, and every SESSION_PICTURE from every phone after the join (plus
   --picture-grace-s) lists N+1 nodes.
5. --relay-restart-check: pauses for you to restart run_local_relay.sh, then
   requires every phone to be joined again with rounds advancing.

The "no cloud session appears in any Join list" item is a by-hand UI check.
Writes polls to data/field_phase1/<date>_<label>_relay_session/. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from field_app_flow import DEFAULT_DEBUG_APK_PATH, install_debug_apk, push_birdnet_model, wake_screen
from phone_screenshots import THEME_CURRENT, capture_screenshots_for_themes, parse_theme_list
from session_device_roles import ROLE_HOST, add_device_selection_arguments, joiner_devices, session_devices_from_arguments
from session_entry_status import (
    TRANSPORT_RELAY, SessionEntryStatus, session_entry_from_dumpsys, session_entry_from_pull_record, wrong_join_code_with_same_lookup,
)
from session_health_checks import (
    evaluate_live_ranges, pictures_with_wrong_node_count, roles_not_joined, roles_not_sealed, roles_without_pictures,
)
from session_launch_extras import SessionEntryOptions, parse_models_argument, session_launch_extras
from session_picture_pulls import append_records, dumpsys_command, pull_all, read_pull_records
from chirp_lab_devices import REPO_ROOT, Device, LabConfig, broadcast, shell, start_activity  # noqa: E402  (path set by session_picture_pulls)

RELAY_HEALTH_PATH = "/v1/health"  # minimappr-relay-wire HEALTH_PATH
RELAY_HEALTH_TIMEOUT_S = 5.0
POLL_INTERVAL_S = 2.0
DEFAULT_ENTRY_TIMEOUT_S = 60.0
DEFAULT_JOIN_TIMEOUT_S = 90.0
DEFAULT_WRONG_CODE_TIMEOUT_S = 45.0
# A stopped joiner's foreground service needs a moment before the next start intent.
JOINER_RESTART_PAUSE_S = 3.0
# Joiners learn the full membership a little after their own join is accepted.
DEFAULT_PICTURE_GRACE_S = 10.0
DEFAULT_MINIMUM_ROUNDS = 5


def relay_is_healthy(relay_url: str) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(relay_url.rstrip("/") + RELAY_HEALTH_PATH, timeout=RELAY_HEALTH_TIMEOUT_S) as response:
            body = response.read().decode(errors="replace").strip()
            return response.status == 200 and body == "ok", f"HTTP {response.status} {body!r}"
    except (urllib.error.URLError, OSError) as error:
        return False, str(error)


def read_session_entry(config: LabConfig, device: Device) -> SessionEntryStatus:
    return session_entry_from_dumpsys(shell(config, device, dumpsys_command(config), check=False))


def wait_until(probe: Callable[[], object], accept: Callable[[object], bool], timeout_s: float, description: str,
               describe: Callable[[object], object] = lambda value: value):
    """Poll ``probe`` until ``accept``; TimeoutError carries ``describe(last value)``."""
    deadline = time.time() + timeout_s
    while True:
        last = probe()
        if accept(last):
            return last
        if time.time() >= deadline:
            raise TimeoutError(f"{description} not reached within {timeout_s:.0f} s; last: {describe(last)}")
        time.sleep(POLL_INTERVAL_S)


def statuses_by_role(records: list[dict]) -> dict[str, dict]:
    return {record["role"]: record.get("sync_status") or {} for record in records}


def host_member_count(records: list[dict]) -> int | None:
    host_record = next((record for record in records if record["role"] == ROLE_HOST), {})
    entry = session_entry_from_pull_record(host_record)
    return None if entry is None else entry.member_count


def join_progress(records: list[dict]) -> dict:
    """Compact view for timeout messages (full pull records are far too long)."""
    return {"host_member_count": host_member_count(records),
            "joined": {role: status.get("joined") for role, status in statuses_by_role(records).items()},
            "errors": {record["role"]: record["error"] for record in records if record.get("error")}}


def wrong_code_check(config: LabConfig, host: Device, role: str, joiner: Device, launch: Callable[[str, Device, str], None],
                     host_entry: SessionEntryStatus, timeout_s: float) -> list[str]:
    failures = []
    wrong_code = wrong_join_code_with_same_lookup(host_entry.join_code)
    attempts_before = host_entry.failed_attempts or 0
    print(f"wrong-code check: {role} ({joiner.name}) types {wrong_code} (host failed_attempts {attempts_before})")
    launch(role, joiner, wrong_code)
    try:
        after = wait_until(lambda: read_session_entry(config, host), lambda entry: (entry.failed_attempts or 0) > attempts_before,
                           timeout_s, "host failed_attempts increase")
        print(f"host failed_attempts {attempts_before} -> {after.failed_attempts} of {after.maximum_failed_attempts}")
    except TimeoutError as error:
        failures.append(f"wrong code did not raise the host attempt count: {error}")
    joiner_records = pull_all(config, {role: joiner})
    if (joiner_records[0].get("sync_status") or {}).get("joined"):
        failures.append(f"{role} joined with a wrong code")
    broadcast(config, joiner, "SESSION_STOP")
    time.sleep(JOINER_RESTART_PAUSE_S)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--relay-url", required=True, help="e.g. http://192.168.1.20:8787 (printed by run_local_relay.sh)")
    parser.add_argument("--wifi", action="store_true", help="adb over Wi-Fi (devices.json addresses)")
    add_device_selection_arguments(parser)
    parser.add_argument("--label", default="relay")
    parser.add_argument("--duration-s", type=float, default=120.0, help="keep polling this long after everyone joined")
    parser.add_argument("--minimum-rounds", type=int, default=DEFAULT_MINIMUM_ROUNDS)
    parser.add_argument("--temperature-c", type=float, default=20.0)
    parser.add_argument("--periodic-ms", type=int, help="chirp round interval (default: the app's)")
    parser.add_argument("--lead-ms", type=int)
    parser.add_argument("--models", help="comma-separated chain member ids to enable (launch extra `models`)")
    parser.add_argument("--tape-distance-m", type=float, help="also check every live range against the tape")
    parser.add_argument("--tolerance-m", type=float, default=0.05)
    parser.add_argument("--entry-timeout-s", type=float, default=DEFAULT_ENTRY_TIMEOUT_S)
    parser.add_argument("--join-timeout-s", type=float, default=DEFAULT_JOIN_TIMEOUT_S)
    parser.add_argument("--wrong-code-timeout-s", type=float, default=DEFAULT_WRONG_CODE_TIMEOUT_S)
    parser.add_argument("--picture-grace-s", type=float, default=DEFAULT_PICTURE_GRACE_S)
    parser.add_argument("--skip-wrong-code-check", action="store_true")
    parser.add_argument("--relay-restart-check", action="store_true", help="pause for a manual relay restart, then require a resume")
    parser.add_argument("--screenshots", nargs="?", const="light,dark", help=f"capture every phone after the join: light,dark | {THEME_CURRENT}")
    parser.add_argument("--install-apk", nargs="?", const=DEFAULT_DEBUG_APK_PATH, type=Path)
    parser.add_argument("--push-model", action="store_true")
    parser.add_argument("--wake-screens", action="store_true")
    arguments = parser.parse_args()

    healthy, health_detail = relay_is_healthy(arguments.relay_url)
    if not healthy:
        print(f"FAIL: relay at {arguments.relay_url} is not healthy ({health_detail}); start scripts/field_app/run_local_relay.sh")
        return 1
    config, devices_by_role = session_devices_from_arguments(arguments)
    host, joiners_by_role = devices_by_role[ROLE_HOST], joiner_devices(devices_by_role)
    phone_count = len(devices_by_role)
    print("roles: " + ", ".join(f"{role}={device.name} ({device.serial})" for role, device in devices_by_role.items()))
    for device in devices_by_role.values():
        if arguments.install_apk:
            install_debug_apk(config, device, arguments.install_apk)
        if arguments.push_model:
            push_birdnet_model(config, device)
        if arguments.wake_screens:
            wake_screen(config, device)

    run_id = f"{dt.datetime.now():%Y%m%d_%H%M%S}_{arguments.label}"
    output_directory = REPO_ROOT / "data" / "field_phase1" / f"{dt.date.today():%Y%m%d}_{arguments.label}_relay_session"
    output_directory.mkdir(parents=True, exist_ok=True)
    pulls_path = output_directory / f"{run_id}_pulls.jsonl"
    common = {"run_id": run_id, "temperature_c": arguments.temperature_c, "periodic_ms": arguments.periodic_ms, "lead_ms": arguments.lead_ms}
    entry_options = SessionEntryOptions(transport=TRANSPORT_RELAY, relay_url=arguments.relay_url, models=parse_models_argument(arguments.models))

    def launch_joiner(role: str, device: Device, join_code: str) -> None:
        start_activity(config, device, session_launch_extras(common, role, entry_options, join_code=join_code))

    failures: list[str] = []
    summary: dict = {"run_id": run_id, "relay_url": arguments.relay_url, "devices_by_role": {role: device.name for role, device in devices_by_role.items()}}
    try:
        start_activity(config, host, session_launch_extras(common, ROLE_HOST, entry_options))
        host_entry = wait_until(lambda: read_session_entry(config, host), lambda entry: entry.join_code is not None,
                                arguments.entry_timeout_s, "host join code in SESSION_ENTRY")
        print(f"host entry: transport {host_entry.transport}, state {host_entry.state}, code {host_entry.join_code}")
        summary["host_entry_at_start"] = host_entry.raw
        if host_entry.transport != TRANSPORT_RELAY:
            failures.append(f"host SESSION_ENTRY transport is {host_entry.transport!r}, expected {TRANSPORT_RELAY!r}")

        if not arguments.skip_wrong_code_check:
            first_role, first_joiner = next(iter(joiners_by_role.items()))
            failures += wrong_code_check(config, host, first_role, first_joiner, launch_joiner, host_entry, arguments.wrong_code_timeout_s)
            host_entry = read_session_entry(config, host)  # the code may have been re-issued

        for role, joiner in joiners_by_role.items():
            launch_joiner(role, joiner, host_entry.join_code)

        def pull_and_record() -> list[dict]:
            records = pull_all(config, devices_by_role)
            append_records(pulls_path, records)
            return records

        def everyone_joined(records: list[dict]) -> bool:
            return not roles_not_joined(statuses_by_role(records)) and host_member_count(records) == phone_count

        wait_until(pull_and_record, everyone_joined, arguments.join_timeout_s,
                   f"all {len(joiners_by_role)} joiners joined + host member_count {phone_count}", join_progress)
        joined_mac_s = time.time()
        print(f"all joined; polling {arguments.duration_s:.0f} s")
        if arguments.screenshots:
            directory = capture_screenshots_for_themes(config, devices_by_role, output_directory / f"{run_id}_screens", parse_theme_list(arguments.screenshots))
            print(f"screenshots in {directory}")
        deadline = time.time() + arguments.duration_s
        while time.time() < deadline:
            records = pull_and_record()
            host_status = statuses_by_role(records).get(ROLE_HOST, {})
            print(f"t+{time.time() - joined_mac_s:5.0f}s rounds={host_status.get('rounds_completed')} members={host_member_count(records)}")
            time.sleep(POLL_INTERVAL_S)

        restart_window = None
        if arguments.relay_restart_check:
            input("Restart run_local_relay.sh now (Ctrl-C it, start it again), then press Enter... ")
            restart_started_mac_s = time.time()
            rounds_before = statuses_by_role(pull_and_record()).get(ROLE_HOST, {}).get("rounds_completed", 0)
            try:
                wait_until(pull_and_record, lambda records: everyone_joined(records)
                           and statuses_by_role(records).get(ROLE_HOST, {}).get("rounds_completed", 0) > rounds_before,
                           arguments.join_timeout_s, "resume after relay restart (all joined, rounds advancing)", join_progress)
                restart_window = (restart_started_mac_s, time.time() + arguments.picture_grace_s)
                print("resumed after relay restart")
            except TimeoutError as error:
                failures.append(str(error))

        final_records = pull_and_record()
        final_statuses = statuses_by_role(final_records)
        summary["final_statuses"] = final_statuses
        summary["final_host_entry"] = next((record.get("session_entry") for record in final_records if record["role"] == ROLE_HOST), None)
        missing = roles_not_joined(final_statuses)
        if missing:
            failures.append(f"not joined at the end: {missing}")
        unsealed = roles_not_sealed(final_statuses)
        if unsealed:
            failures.append(f"transport not sealed (transport_unsealed != false) on: {unsealed}")
        rounds = final_statuses.get(ROLE_HOST, {}).get("rounds_completed", 0)
        if rounds < arguments.minimum_rounds:
            failures.append(f"only {rounds} rounds completed (need {arguments.minimum_rounds})")
        if arguments.tape_distance_m is not None:
            ranges = evaluate_live_ranges(final_statuses.get(ROLE_HOST, {}), len(joiners_by_role), arguments.tape_distance_m, arguments.tolerance_m)
            for line in ranges.lines:
                print(line)
            failures += ranges.failures

        all_records = read_pull_records(pulls_path)
        checked_from_mac_s = joined_mac_s + arguments.picture_grace_s
        checked_records = [record for record in all_records if restart_window is None
                           or not (restart_window[0] <= (record.get("mac_before_s") or 0.0) <= restart_window[1])]
        offenders = pictures_with_wrong_node_count(checked_records, phone_count, checked_from_mac_s)
        if offenders:
            failures.append(f"{len(offenders)} pictures without {phone_count} nodes, first: {offenders[0]}")
        silent = roles_without_pictures(checked_records, list(devices_by_role), checked_from_mac_s)
        if silent:
            failures.append(f"no SESSION_PICTURE after the join from: {silent}")
    except Exception as error:  # SessionEntryLineMissing, adb errors: report, still stop the phones
        failures.append(f"{type(error).__name__}: {error}")
    finally:
        for device in [*joiners_by_role.values(), host]:
            broadcast(config, device, "SESSION_STOP")

    summary["failures"] = failures
    (output_directory / f"{run_id}_summary.json").write_text(json.dumps(summary, indent=2))
    print("PASS" if not failures else "FAIL:\n  " + "\n  ".join(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
