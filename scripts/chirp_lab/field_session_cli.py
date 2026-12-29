"""`run_chirp_lab.py session` and `session-recover`."""

from __future__ import annotations

import argparse
from pathlib import Path

from chirp_lab_devices import REPO_ROOT, LabConfig
from field_session_phones import SessionPhone
from field_session_runner import SessionRequest, recover_field_session, run_field_session
from field_session_schedule import SessionTiming, SweepParameters
from field_session_server import CaptureServer

DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data" / "field_sessions"


def _numbers(text: str, count: int, what: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part) for part in text.split(","))
    except ValueError:
        values = ()
    if len(values) != count:
        raise SystemExit(f"{what}: expected {count} comma-separated numbers, got {text!r}")
    return values


def _by_phone(pairs: list[str], option: str, names: list[str]) -> dict[str, str]:
    values = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator or name not in names:
            raise SystemExit(f"{option} {pair!r}: expected NAME=... with NAME one of the --phone names {names}")
        values[name] = value
    return values


def session_phones(config: LabConfig, arguments: argparse.Namespace) -> tuple[SessionPhone, ...]:
    names = arguments.phone
    if len(set(names)) != len(names):
        raise SystemExit(f"a phone is listed twice: {names}")
    unknown = [name for name in names if name not in config.devices]
    if unknown:
        raise SystemExit(f"unknown device {unknown}; devices.json has {sorted(config.devices)}")
    taped = _by_phone(arguments.taped, "--taped", names)
    self_paths = _by_phone(arguments.self_path, "--self-path", names)
    speaker_offsets = _by_phone(arguments.speaker_offset, "--speaker-offset", names)
    phones = []
    for name in names:
        fields: dict = {}
        if name in taped:
            position, separator, accuracy = taped[name].partition("@")
            if not separator or not float(accuracy) > 0:
                raise SystemExit(f"--taped {name}: say how good the tape is, as X,Y,Z@STD_M")
            fields["taped_position_m"] = _numbers(position, 3, f"--taped {name}")
            fields["position_std_m"] = float(accuracy)
        if name in self_paths:
            length, separator, accuracy = self_paths[name].partition("@")
            fields["self_path_m"] = float(length)
            if separator:
                fields["self_path_std_m"] = float(accuracy)
        if name in speaker_offsets:
            fields["speaker_offset_world_m"] = _numbers(speaker_offsets[name], 3, f"--speaker-offset {name}")
        phones.append(SessionPhone(config.devices[name], **fields))
    return tuple(phones)


def command_session(config: LabConfig, arguments: argparse.Namespace) -> int:
    request = SessionRequest(
        phones=session_phones(config, arguments),
        sweep=SweepParameters(
            band_low_hz=arguments.band[0], band_high_hz=arguments.band[1], duration_s=arguments.sweep_seconds, level_dbfs=arguments.level_dbfs
        ),
        timing=SessionTiming(capture_length_s=arguments.capture_seconds, maximum_travel_distance_m=arguments.max_distance_m),
        label=arguments.label,
        output_root=arguments.output_root,
        media_volume=arguments.volume,
    )
    return run_field_session(config, CaptureServer(arguments.server), request)


def command_session_recover(config: LabConfig, arguments: argparse.Namespace) -> int:
    return recover_field_session(config, arguments.session_directory)


def add_session_parsers(sub) -> None:
    sweep, timing = SweepParameters(), SessionTiming()
    session = sub.add_parser("session", help="server capture + N phones in time slots + pull, in one command")
    session.add_argument("--server", required=True, help="e.g. http://host:8000")
    session.add_argument("--phone", action="append", required=True, help="devices.json name, repeatable; order gives the slots")
    session.add_argument("--label", default="field")
    session.add_argument("--taped", action="append", default=[], metavar="NAME=X,Y,Z@STD_M", help="taped position in the server's local frame")
    session.add_argument("--self-path", action="append", default=[], metavar="NAME=M[@STD_M]", help="speaker to own mic")
    session.add_argument("--speaker-offset", action="append", default=[], metavar="NAME=X,Y,Z")
    session.add_argument("--capture-seconds", type=float, default=timing.capture_length_s)
    session.add_argument("--max-distance-m", type=float, default=timing.maximum_travel_distance_m)
    session.add_argument("--band", type=float, nargs=2, default=[sweep.band_low_hz, sweep.band_high_hz], metavar=("LOW_HZ", "HIGH_HZ"))
    session.add_argument("--sweep-seconds", type=float, default=sweep.duration_s)
    session.add_argument("--level-dbfs", type=float, default=sweep.level_dbfs)
    session.add_argument("--volume", type=int, help="set each phone's media volume (default: leave it)")
    session.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    recover = sub.add_parser("session-recover", help="pull and fetch what a session folder still lacks")
    recover.add_argument("session_directory", type=Path)


SESSION_COMMANDS = {"session": command_session, "session-recover": command_session_recover}
