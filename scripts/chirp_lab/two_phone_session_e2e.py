#!/usr/bin/env python3
"""Two-phone live session end to end (plan B.5): the Pixel hosts, the A03s
joins (NSD by default, or --host-address), and the host's SYNC_STATUS is
polled over dumpsys until enough chirp rounds have completed. Asserts the
joiner joined, rounds keep completing and the live range is within
--tolerance-m of --tape-distance-m. With --lock the screens are turned off
after the join and the run continues (the 15-minute locked run).

Writes every poll to data/field_phase1/<date>_<label>_session/polls.jsonl;
with --shadow-wav both phones also record chirp-lab bundles, so
`sync_spike analyse` can cross-check the live numbers. Standard library only.

App flow (opt-in, scripts/field_app): --install-apk, --push-model and
--wake-screens prepare both phones; --play-calls plays the known test calls
from the Mac once --play-after-rounds chirp rounds have completed, polls
SESSION_PICTURE throughout, then scores species and (with --phone-a-xy
--phone-b-xy --speaker-xy) the couple bearing. --joiner-device sm_a037f
joins the A03s instead of devices.json's session_roles.join.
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
from session_picture_pulls import load_lab_config_with_roles, read_pull_records  # noqa: E402

POLL_INTERVAL_S = 2.0
JOIN_TIMEOUT_S = 60.0
# Round ids start at 0 and the last round may still be in flight at the
# final poll, so the newest solved round may trail the count by two.
MAXIMUM_DIAGNOSTICS_LAG_ROUNDS = 2
# Enough chirp rounds for a live baseline before the first test call.
DEFAULT_PLAY_AFTER_ROUNDS = 3


def peer_rows(status: dict) -> list[dict]:
    """Rows carrying a range. Which row holds it depends on which phone the
    round solver picked as clock reference, so look at every row."""
    return [peer for peer in status.get("peers", []) if peer.get("range_m") is not None]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wifi", action="store_true")
    parser.add_argument("--label", default="session")
    parser.add_argument("--tape-distance-m", type=float, required=True)
    parser.add_argument("--tolerance-m", type=float, default=0.05)
    parser.add_argument("--minimum-rounds", type=int, default=10)
    parser.add_argument("--duration-s", type=float, default=120.0)
    parser.add_argument("--temperature-c", type=float, default=20.0)
    parser.add_argument("--periodic-ms", type=int, default=5_000)
    parser.add_argument("--lead-ms", type=int, default=1_000)
    parser.add_argument("--host-address", help="ip:port for the joiner (skips NSD)")
    parser.add_argument("--lock", action="store_true", help="screens off after the join")
    parser.add_argument("--shadow-wav", action="store_true")
    flow = parser.add_argument_group("app flow (opt-in)")
    flow.add_argument("--host-device", help="devices.json name of the host (default session_roles.host)")
    flow.add_argument("--joiner-device", help="devices.json name of the joiner, e.g. sm_a037f (default session_roles.join)")
    flow.add_argument("--install-apk", nargs="?", const=DEFAULT_DEBUG_APK_PATH, type=Path, help="adb install -r -g (default: the debug APK)")
    flow.add_argument("--push-model", action="store_true", help="field-app/scripts/push_birdnet_model.sh on both phones")
    flow.add_argument("--wake-screens", action="store_true")
    flow.add_argument("--play-calls", action="store_true", help="play test calls after the join, poll SESSION_PICTURE, score")
    flow.add_argument("--play-after-rounds", type=int, default=DEFAULT_PLAY_AFTER_ROUNDS)
    flow.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_AFTER_PLAYBACK_S, help="keep polling this long after the last clip")
    add_playlist_arguments(parser)
    add_scoring_arguments(parser, include_temperature=False)
    arguments = parser.parse_args()

    config, devices_by_role = load_lab_config_with_roles(arguments.wifi, arguments.host_device, arguments.joiner_device)
    host, joiner = devices_by_role["host"], devices_by_role["join"]
    for device in (host, joiner):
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
    start_activity(config, host, {**common, "session_role": "host"})
    time.sleep(3.0)
    start_activity(config, joiner, {**common, "session_role": "join", "host_address": arguments.host_address})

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
    locked = False
    last_host_status: dict = {}
    while time.time() - started < arguments.duration_s or (playback is not None and playback.started and not playback.done):
        time.sleep(POLL_INTERVAL_S)
        host_status = service_status(config, host).get("SYNC_STATUS", {})
        joiner_status = service_status(config, joiner).get("SYNC_STATUS", {})
        polls.write(json.dumps({"t": time.time() - started, "host": host_status, "joiner": joiner_status}) + "\n")
        polls.flush()
        last_host_status = host_status or last_host_status
        if joined_at is None and joiner_status.get("joined"):
            joined_at = time.time() - started
            print(f"joiner joined after {joined_at:.1f} s (session clock offset {joiner_status.get('session_clock_offset_ms')} ms, best RTT {joiner_status.get('session_clock_best_round_trip_ms')} ms)")
            if arguments.lock and not locked:
                for device in (host, joiner):
                    shell(config, device, "input keyevent KEYCODE_SLEEP")
                locked = True
                print("screens locked")
        if joined_at is None and time.time() - started > JOIN_TIMEOUT_S:
            failures.append(f"joiner did not join within {JOIN_TIMEOUT_S:.0f} s: {joiner_status}")
            break
        if playback is not None and not playback.started and joined_at is not None and host_status.get("rounds_completed", 0) >= arguments.play_after_rounds:
            print("starting test-call playback")
            playback.start()
        rows = peer_rows(host_status)
        ranges = ", ".join(f"{row['node_id']}: {row.get('range_m')} m, θ {row.get('round_clock_offset_us')} µs, {row.get('rate_offset_ppm')} ppm" for row in rows)
        print(f"t={time.time() - started:6.1f}s rounds={host_status.get('rounds_completed')} {ranges}")
    if playback is not None:
        playback.join()
    for device in (joiner, host):
        broadcast(config, device, "SESSION_STOP")

    scoring_report = None
    if playback is not None:
        if not playback.started:
            failures.append(f"test calls never played (needs a join and {arguments.play_after_rounds} rounds)")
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
    rows = peer_rows(last_host_status)
    if not rows or rows[0].get("range_m") is None:
        failures.append("no live range to the joiner")
    else:
        error = rows[0]["range_m"] - arguments.tape_distance_m
        print(f"final range {rows[0]['range_m']:.4f} m vs tape {arguments.tape_distance_m:.3f} m: error {error:+.4f} m")
        if abs(error) > arguments.tolerance_m:
            failures.append(f"range error {error:+.3f} m exceeds ±{arguments.tolerance_m} m")
    freshest_round = max((row.get("last_round_id", -1) for row in last_host_status.get("peers", [])), default=-1)
    if rounds and freshest_round < rounds - MAXIMUM_DIAGNOSTICS_LAG_ROUNDS:
        failures.append(f"peer diagnostics are stale: last solved round {freshest_round} of {rounds} completed (rounds finish without an island solve)")
    if last_host_status.get("muted_node_ids"):
        failures.append(f"muted nodes: {last_host_status['muted_node_ids']}")
    summary = {"run_id": run_id, "tape_distance_m": arguments.tape_distance_m, "locked": locked, "joined_after_s": joined_at, "final_host_status": last_host_status, "scoring": scoring_report, "failures": failures}
    (output_directory / "summary.json").write_text(json.dumps(summary, indent=2))
    print("PASS" if not failures else "FAIL:\n  " + "\n  ".join(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
