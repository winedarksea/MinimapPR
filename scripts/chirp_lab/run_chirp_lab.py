#!/usr/bin/env python3
"""Drive a two-phone Phase 1 chirp-lab run from the laptop.

  prep                 device check, media volume, auto-rotate off, sound
                       effects off, audio-hardening dump (dumpsys audio)
  start                launch chirp lab on both phones (A at k·P, B at k·P + P/2)
  mark <label>         marker on both phones (foam | hand | table | free text)
  lock / unlock        screen off / on on both phones (+ hardening dump on lock)
  status               print each phone's CHIRP_LAB_STATUS
  stop                 stop chirp lab on both phones
  pull                 pull both bundles, write run_manifest.json, validate
  analyse <run_dir>    run the offline analyser

The run in progress is remembered in data/field_phase1/.current_run.json so
mark/lock/stop/pull need no run id. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

from chirp_lab_devices import REPO_ROOT, Device, LabConfig, adb, broadcast, external_files_directory, is_connected, load_lab_config, service_status, shell, start_activity

DATA_ROOT = REPO_ROOT / "data" / "field_phase1"
CURRENT_RUN_FILE = DATA_ROOT / ".current_run.json"
MUSIC_STREAM = 3
DEFAULT_MEDIA_VOLUME_INDEX = 12
BUNDLE_FILES = ("capture.wav", "session.json", "events.jsonl")


def both_devices(config: LabConfig):
    return [("A", config.device_for_role("A")), ("B", config.device_for_role("B"))]


def dump_hardening(config: LabConfig, tag: str, output_directory: Path) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    for role, device in both_devices(config):
        text = shell(config, device, "dumpsys audio", check=False)
        (output_directory / f"dumpsys_audio_{device.name}_{tag}.txt").write_text(text)
        print(f"{role} {device.name}: saved dumpsys audio ({tag}, {len(text)} bytes)")


def read_stream_volume(config: LabConfig, device: Device, query: str) -> int:
    """`cmd audio get-stream-volume|get-max-volume` prints `... -> <index>`."""
    output = shell(config, device, f"cmd audio {query} {MUSIC_STREAM}")
    return int(output.strip().rsplit("->", 1)[-1])


def command_prep(config: LabConfig, arguments: argparse.Namespace) -> int:
    missing = [device.name for _, device in both_devices(config) if not is_connected(config, device)]
    if missing:
        print(f"not connected: {', '.join(missing)}", file=sys.stderr)
        return 1
    for role, device in both_devices(config):
        shell(config, device, "settings put system accelerometer_rotation 0")
        shell(config, device, "settings put system user_rotation 0")
        shell(config, device, "settings put system sound_effects_enabled 0")
        # `cmd media_session volume --set` returns success but changes nothing
        # on Android 17 (Pixel 7a sat at 19/25 through the 2026-11-25 soak);
        # `cmd audio set-volume` sets the stream index directly. Read it back.
        shell(config, device, f"cmd audio set-volume {MUSIC_STREAM} {arguments.volume}")
        volume_index = read_stream_volume(config, device, "get-stream-volume")
        volume_maximum = read_stream_volume(config, device, "get-max-volume")
        if volume_index != arguments.volume:
            print(f"{role} {device.name}: media volume reads {volume_index}/{volume_maximum} after setting {arguments.volume}", file=sys.stderr)
            return 1
        version = shell(config, device, "getprop ro.build.version.sdk").strip()
        print(f"{role} {device.name} ({device.serial}): SDK {version}, rotation locked, sound effects off, media volume {volume_index}/{volume_maximum}")
    dump_hardening(config, "prep", DATA_ROOT / "prep" / dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    return 0

# Each phone counts its schedule from its own playback start, so the A/B
# spacing is whatever the two app launches happened to be; 2026-11-27 a
# Pixel 3a and an A03s landed 60 ms apart and each chirp hid the other's.
# Phone wall clocks are a second apart too, so the check maps each phone's
# emission times onto the laptop clock through a measured offset.
PHASE_CHECK_EMISSIONS = 2
PHASE_CHECK_TIMEOUT_S = 30.0
PHASE_CHECK_ATTEMPTS = 4
MINIMUM_SPACING_FRACTION_OF_PERIOD = 0.25
CLOCK_OFFSET_SAMPLES = 5


def phone_minus_laptop_clock_s(config: LabConfig, device: Device) -> float:
    """Phone wall clock − laptop clock, from the lowest-RTT `date` sample."""
    best: tuple[float, float] | None = None
    for _ in range(CLOCK_OFFSET_SAMPLES):
        sent = time.time()
        phone_ns = int(shell(config, device, "date +%s%N").strip())
        received = time.time()
        sample = (phone_ns / 1e9 - (sent + received) / 2, received - sent)
        if best is None or sample[1] < best[1]:
            best = sample
    return best[0]


def emission_laptop_times_s(config: LabConfig, device: Device, run_id: str, clock_offset_s: float) -> list[float]:
    """Played emissions' target times on the laptop clock (±RTT/2)."""
    text = adb(config, device, "exec-out", "cat", f"{external_files_directory(config, run_id)}/events.jsonl", check=False)
    events = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    anchors = [event for event in events if event.get("type") == "capture_timestamp" and event.get("wall_ms")]
    if not anchors:
        return []
    wall_minus_monotonic_s = anchors[-1]["wall_ms"] / 1e3 - anchors[-1]["t_ns"] / 1e9
    return [event["target_ns"] / 1e9 + wall_minus_monotonic_s - clock_offset_s
            for event in events if event.get("type") == "emission" and event.get("played")]


def emission_spacing_fraction(config: LabConfig, run_id: str, period_s: float, offsets: dict[str, float]) -> float | None:
    """B's emission phase minus A's, as a fraction of the period (0..1)."""
    deadline = time.time() + PHASE_CHECK_TIMEOUT_S
    while time.time() < deadline:
        times = {role: emission_laptop_times_s(config, device, run_id, offsets[role]) for role, device in both_devices(config)}
        if all(len(values) >= PHASE_CHECK_EMISSIONS for values in times.values()):
            return ((times["B"][-1] - times["A"][-1]) / period_s) % 1.0
        time.sleep(1.0)
    return None


def spacing_is_safe(fraction: float) -> bool:
    distance_from_collision = min(fraction, 1.0 - fraction)
    return distance_from_collision >= MINIMUM_SPACING_FRACTION_OF_PERIOD


def command_start(config: LabConfig, arguments: argparse.Namespace) -> int:
    run_id = arguments.run_id or f"{dt.datetime.now():%Y%m%d_%H%M%S}_{arguments.label}"
    common = {
        "mode": "chirp_lab",
        "run_id": run_id,
        "period_ms": arguments.period_ms,
        "waveform": arguments.waveform,
        "band_low_hz": float(arguments.band[0]),
        "band_high_hz": float(arguments.band[1]),
        "duration_s": arguments.duration_s,
        "level_dbfs": arguments.level_dbfs,
        "lead_ms": arguments.lead_ms,
    }
    per_role = {
        role: {
            "role": role,
            "channel": getattr(arguments, f"channel_{role.lower()}") or device.chirp_channel,
            "source": getattr(arguments, f"source_{role.lower()}"),
            # None is skipped by start_activity: the app then plays `channel` only.
            "channel_cycle": getattr(arguments, f"channel_cycle_{role.lower()}"),
        }
        for role, device in both_devices(config)
    }
    for role, device in both_devices(config):
        # A dark screen refuses the mic foreground-service start; a secure
        # keyguard (PIN/fingerprint) can't be dismissed from adb, so say so.
        shell(config, device, "input keyevent KEYCODE_WAKEUP")
        shell(config, device, "wm dismiss-keyguard", check=False)
    time.sleep(1)
    locked = [device.name for _, device in both_devices(config) if "isKeyguardShowing=true" in shell(config, device, "dumpsys window", check=False)]
    if locked:
        print(f"keyguard still showing on {', '.join(locked)}: unlock by hand (svc power stayon usb keeps it awake after)", file=sys.stderr)
        return 1
    started_wall = time.time()
    for role, device in both_devices(config):
        output = start_activity(config, device, {**common, **per_role[role]})
        print(f"{role} {device.name}: {output.strip().splitlines()[-1] if output.strip() else 'started'}")
    if not arguments.skip_phase_check:
        offsets = {role: phone_minus_laptop_clock_s(config, device) for role, device in both_devices(config)}
        print("clock offsets vs laptop: " + ", ".join(f"{role} {offsets[role]:+.3f} s" for role in offsets))
        period_s = arguments.period_ms / 1000.0
        device_b = config.device_for_role("B")
        for attempt in range(PHASE_CHECK_ATTEMPTS):
            fraction = emission_spacing_fraction(config, run_id, period_s, offsets)
            if fraction is None:
                print("phase check: no emissions logged in time (check the phones)", file=sys.stderr)
                return 1
            print(f"phase check: B chirps {fraction:.2f} of a period after A")
            if spacing_is_safe(fraction):
                break
            # Restarting B moves its phase by its launch latency plus the wait;
            # half a period of wait shifts a collision to roughly opposite.
            print(f"phase check: A and B chirps collide; restarting B ({attempt + 1}/{PHASE_CHECK_ATTEMPTS})")
            broadcast(config, device_b, "CHIRP_LAB_STOP")
            time.sleep(2.0 + period_s / 2)
            start_activity(config, device_b, {**common, **per_role["B"]})
        else:
            print("phase check: could not separate the two schedules", file=sys.stderr)
            return 1
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    role_devices = {role: config.roles[role] for role in ("A", "B")}
    CURRENT_RUN_FILE.write_text(json.dumps({"run_id": run_id, "label": arguments.label, "started_wall_s": started_wall, "role_devices": role_devices, "settings": {**common, "per_role": per_role}}, indent=2))
    print(f"run {run_id} started")
    return 0


def current_run() -> dict:
    if not CURRENT_RUN_FILE.exists():
        raise SystemExit("no run in progress (start one first)")
    return json.loads(CURRENT_RUN_FILE.read_text())


def command_mark(config: LabConfig, arguments: argparse.Namespace) -> int:
    for role, device in both_devices(config):
        broadcast(config, device, "CHIRP_LAB_MARK", {"label": arguments.label})
        print(f"{role} {device.name}: marker {arguments.label!r}")
    run = current_run()
    run.setdefault("markers", []).append({"label": arguments.label, "wall_s": time.time()})
    CURRENT_RUN_FILE.write_text(json.dumps(run, indent=2))
    return 0


def command_lock(config: LabConfig, arguments: argparse.Namespace) -> int:
    keycode = "KEYCODE_SLEEP" if arguments.lock else "KEYCODE_WAKEUP"
    for role, device in both_devices(config):
        shell(config, device, f"input keyevent {keycode}")
        print(f"{role} {device.name}: {keycode}")
    if arguments.lock:
        time.sleep(2)
        dump_hardening(config, "locked", DATA_ROOT / "prep" / current_run()["run_id"])
    return 0


def command_status(config: LabConfig, arguments: argparse.Namespace) -> int:
    for role, device in both_devices(config):
        print(f"{role} {device.name}: {json.dumps(service_status(config, device).get('CHIRP_LAB_STATUS'))}")
    return 0


def command_stop(config: LabConfig, arguments: argparse.Namespace) -> int:
    for role, device in both_devices(config):
        broadcast(config, device, "CHIRP_LAB_STOP")
        print(f"{role} {device.name}: stop sent")
    return 0


STEREO_CHANNELS = ("left", "right", "both")


def channel_cycle(text: str) -> str:
    """argparse type: `left,right,both` → the same string, validated."""
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in STEREO_CHANNELS]
    if not names or unknown:
        raise argparse.ArgumentTypeError(f"channel cycle needs names from {STEREO_CHANNELS}, got {text!r}")
    return ",".join(names)


def parse_channel_values(pairs: list[str], components: int) -> dict[str, object]:
    """`right=0.16` or `right=0.16,0,0` (repeatable) → {channel: value}."""
    values: dict[str, object] = {}
    for pair in pairs:
        channel, _, text = pair.partition("=")
        numbers = [float(part) for part in text.split(",")]
        if channel not in STEREO_CHANNELS or len(numbers) != components:
            raise SystemExit(f"expected channel=value with {components} number(s) and channel in {STEREO_CHANNELS}: {pair!r}")
        values[channel] = numbers[0] if components == 1 else numbers
    return values


def parse_marker_surfaces(pairs: list[str]) -> dict[str, str]:
    surfaces = {}
    for pair in pairs:
        label, _, surface = pair.partition("=")
        surfaces[label] = surface
    return surfaces


def run_sync_spike(*arguments: str) -> int:
    command = ["cargo", "run", "--quiet", "--release", "-p", "minimappr-sync-spike", "--bin", "sync_spike", "--", *arguments]
    return subprocess.run(command, cwd=REPO_ROOT).returncode


def command_pull(config: LabConfig, arguments: argparse.Namespace) -> int:
    run = current_run()
    run_id = arguments.run_id or run["run_id"]
    run_directory = DATA_ROOT / f"{dt.date.today():%Y%m%d}_{arguments.label or run.get('label', run_id)}"
    roles = {}
    for role, device in both_devices(config):
        phone_directory = run_directory / device.name
        phone_directory.mkdir(parents=True, exist_ok=True)
        remote = external_files_directory(config, run_id)
        for name in BUNDLE_FILES:
            adb(config, device, "pull", f"{remote}/{name}", str(phone_directory / name), timeout_s=600)
        print(f"{role} {device.name}: pulled {remote} → {phone_directory}")
        roles[role] = {
            "serial": device.serial,
            "dir": device.name,
            "self_path_m": getattr(arguments, f"self_path_{role.lower()}"),
            "pose": getattr(arguments, f"pose_{role.lower()}") or "",
        }
        speaker_offset = getattr(arguments, f"speaker_offset_{role.lower()}")
        if speaker_offset is not None:
            roles[role]["speaker_offset_world_m"] = speaker_offset
        self_path_by_channel = parse_channel_values(getattr(arguments, f"self_path_by_channel_{role.lower()}"), 1)
        if self_path_by_channel:
            roles[role]["self_path_m_by_channel"] = self_path_by_channel
        speaker_offset_by_channel = parse_channel_values(getattr(arguments, f"speaker_offset_by_channel_{role.lower()}"), 3)
        if speaker_offset_by_channel:
            roles[role]["speaker_offset_world_m_by_channel"] = speaker_offset_by_channel
    manifest = {
        "label": arguments.label or run.get("label", run_id),
        "matrix_run": arguments.matrix_run,
        "tape_distance_m": arguments.tape_distance_m,
        "temperature_c": arguments.temperature_c,
        "surface": arguments.surface,
        "marker_surfaces": parse_marker_surfaces(arguments.marker_surface),
        "roles": roles,
        "notes": arguments.notes,
        "run_id": run_id,
        "laptop_markers": run.get("markers", []),
    }
    (run_directory / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest → {run_directory / 'run_manifest.json'}")
    return run_sync_spike("validate", str(run_directory))


def command_analyse(config: LabConfig, arguments: argparse.Namespace) -> int:
    return run_sync_spike("analyse", str(Path(arguments.run_directory).resolve()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wifi", action="store_true", help="use <ip>:5555 serials (after adb_wifi.sh)")
    parser.add_argument("--device-a", help="devices.json name for role A (default: roles.A; later commands reuse the running run's choice)")
    parser.add_argument("--device-b", help="devices.json name for role B (default: roles.B)")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prep")
    prep.add_argument("--volume", type=int, default=DEFAULT_MEDIA_VOLUME_INDEX)
    start = sub.add_parser("start")
    start.add_argument("--label", default="lab")
    start.add_argument("--run-id")
    start.add_argument("--period-ms", type=int, default=4_000)
    start.add_argument("--waveform", choices=["updown_hfm", "hfm", "lfm"], default="updown_hfm")
    start.add_argument("--band", type=float, nargs=2, default=[12_000.0, 18_000.0], metavar=("LOW_HZ", "HIGH_HZ"))
    start.add_argument("--duration-s", type=float, default=0.05)
    start.add_argument("--level-dbfs", type=float, default=-6.0)
    start.add_argument("--lead-ms", type=int, default=300)
    start.add_argument("--skip-phase-check", action="store_true", help="don't verify the A/B chirps are spaced apart")
    for role in ("a", "b"):
        start.add_argument(f"--channel-{role}", choices=["left", "right", "both"], help="default: the phone's bottom-speaker channel from devices.json")
        start.add_argument(f"--channel-cycle-{role}", type=channel_cycle, metavar="CH,CH,...",
                           help="rotate channels per emission inside one stream (emission k plays item k %% n), e.g. left,right,both")
        start.add_argument(f"--source-{role}", choices=["unprocessed", "voice_recognition", "mic", "camcorder", "default"], default="voice_recognition")
    mark = sub.add_parser("mark")
    mark.add_argument("label")
    sub.add_parser("lock").set_defaults(lock=True)
    sub.add_parser("unlock").set_defaults(lock=False)
    sub.add_parser("status")
    sub.add_parser("stop")
    pull = sub.add_parser("pull")
    pull.add_argument("--run-id")
    pull.add_argument("--label")
    pull.add_argument("--matrix-run", default="")
    pull.add_argument("--tape-distance-m", type=float)
    pull.add_argument("--temperature-c", type=float)
    pull.add_argument("--surface", default="")
    pull.add_argument("--pose-a")
    pull.add_argument("--pose-b")
    pull.add_argument("--self-path-a", type=float)
    pull.add_argument("--self-path-b", type=float)
    for role in ("a", "b"):
        pull.add_argument(f"--speaker-offset-{role}", type=float, nargs=3, metavar=("X", "Y", "Z"),
                          help="speaker minus ranging mic in the run frame (A's mic at the origin, B's at +x tape), m")
        pull.add_argument(f"--self-path-by-channel-{role}", action="append", default=[], metavar="CH=M",
                          help="d_ii for one channel of a channel-cycle run, repeatable (falls back to --self-path)")
        pull.add_argument(f"--speaker-offset-by-channel-{role}", action="append", default=[], metavar="CH=X,Y,Z",
                          help="speaker offset for one channel, repeatable (falls back to --speaker-offset)")
    pull.add_argument("--marker-surface", action="append", default=[], help="label=surface, repeatable")
    pull.add_argument("--notes", default="")
    analyse = sub.add_parser("analyse")
    analyse.add_argument("run_directory")
    return parser


COMMANDS = {
    "prep": command_prep,
    "start": command_start,
    "mark": command_mark,
    "lock": command_lock,
    "unlock": command_lock,
    "status": command_status,
    "stop": command_stop,
    "pull": command_pull,
    "analyse": command_analyse,
}


def apply_role_devices(config: LabConfig, arguments: argparse.Namespace) -> None:
    """`start --device-a/--device-b` picks the pair; mark/stop/pull reuse the
    pair saved with the run in progress, so a three-phone bench can range
    any two phones without editing devices.json."""
    saved = {}
    if arguments.command != "start" and CURRENT_RUN_FILE.exists():
        saved = json.loads(CURRENT_RUN_FILE.read_text()).get("role_devices", {})
    for role in ("A", "B"):
        name = getattr(arguments, f"device_{role.lower()}") or saved.get(role)
        if name:
            if name not in config.devices:
                raise SystemExit(f"unknown device {name!r}; devices.json has {sorted(config.devices)}")
            config.roles[role] = name


def main() -> int:
    arguments = build_parser().parse_args()
    config = load_lab_config(use_wifi=arguments.wifi)
    apply_role_devices(config, arguments)
    return COMMANDS[arguments.command](config, arguments)


if __name__ == "__main__":
    sys.exit(main())
