"""Which phones play which session role: one host plus N joiners.

Role names are the keys of every ``devices_by_role`` dict and the ``role``
field of every pull record. The first joiner keeps the historic name
``join`` so two-phone pulls, scores and CLI flags mean what they always
did; further joiners are ``join2``, ``join3``, ...

``devices.json`` keys used here::

    "session_roles":   {"host": "pixel7a", "join": "pixel10proxl"}   # two-phone default
    "session_joiners": ["sm_a037f", "pixel3a"]                       # N-joiner default (--all-joiners)

A device whose ``serial`` already is ``ip:port`` (the Pixel 3a, which is
only reachable over Wi-Fi adb on a port that changes per pairing) keeps that
serial under ``--wifi`` instead of being rewritten to ``wifi_ip:wifi_adb_port``.
``--device-serial NAME=SERIAL`` overrides a serial for one run (the 3a's new
port) without editing devices.json.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

CHIRP_LAB_DIRECTORY = Path(__file__).resolve().parent.parent / "chirp_lab"
if str(CHIRP_LAB_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(CHIRP_LAB_DIRECTORY))

from chirp_lab_devices import DEVICES_FILE, Device, LabConfig, load_lab_config  # noqa: E402

ROLE_HOST = "host"
ROLE_FIRST_JOINER = "join"
SESSION_JOINERS_KEY = "session_joiners"
WIFI_SERIAL_SEPARATOR = ":"


def joiner_role_name(joiner_index: int) -> str:
    """0 → ``join`` (backward compatible), 1 → ``join2``, 2 → ``join3``."""
    if joiner_index < 0:
        raise ValueError(f"joiner index must be >= 0, got {joiner_index}")
    return ROLE_FIRST_JOINER if joiner_index == 0 else f"{ROLE_FIRST_JOINER}{joiner_index + 1}"


def is_joiner_role(role: str) -> bool:
    return role == ROLE_FIRST_JOINER or (role.startswith(ROLE_FIRST_JOINER) and role[len(ROLE_FIRST_JOINER):].isdigit())


def resolve_session_device_names(
    raw_devices_json: dict,
    host_device_name: str | None = None,
    joiner_device_names: list[str] | str | None = None,
    use_all_joiners: bool = False,
) -> dict[str, str]:
    """{role: devices.json name}, host first, joiners in the given order.

    Precedence for joiners: explicit names, then ``session_joiners`` (with
    ``use_all_joiners``), then ``session_roles.join``. Unknown names and a
    phone listed twice fail loudly: a silently dropped phone would make an
    N-phone run quietly test N-1.
    """
    known_devices = raw_devices_json["devices"]
    session_roles = raw_devices_json["session_roles"]
    if isinstance(joiner_device_names, str):
        joiner_device_names = [joiner_device_names]
    if joiner_device_names and use_all_joiners:
        raise ValueError("give explicit joiner devices or --all-joiners, not both")
    host_name = host_device_name or session_roles[ROLE_HOST]
    if joiner_device_names:
        joiner_names = list(joiner_device_names)
    elif use_all_joiners:
        if SESSION_JOINERS_KEY not in raw_devices_json:
            raise ValueError(f"devices.json has no {SESSION_JOINERS_KEY!r} list")
        joiner_names = list(raw_devices_json[SESSION_JOINERS_KEY])
    else:
        joiner_names = [session_roles[ROLE_FIRST_JOINER]]
    all_names = [host_name, *joiner_names]
    unknown = [name for name in all_names if name not in known_devices]
    if unknown:
        raise ValueError(f"unknown devices.json device(s) {unknown}; known: {sorted(known_devices)}")
    duplicated = sorted({name for name in all_names if all_names.count(name) > 1})
    if duplicated:
        raise ValueError(f"device(s) {duplicated} given more than one session role")
    names_by_role = {ROLE_HOST: host_name}
    for index, name in enumerate(joiner_names):
        names_by_role[joiner_role_name(index)] = name
    return names_by_role


def parse_serial_overrides(entries: list[str] | None) -> dict[str, str]:
    overrides = {}
    for entry in entries or []:
        name, separator, serial = entry.partition("=")
        if not separator or not name or not serial:
            raise ValueError(f"--device-serial expects NAME=SERIAL, got {entry!r}")
        overrides[name] = serial
    return overrides


def apply_serial_rules(
    config: LabConfig, raw_devices_json: dict, use_wifi: bool, serial_overrides: dict[str, str] | None = None
) -> LabConfig:
    """Keep ``ip:port`` serials under --wifi and apply per-run overrides."""
    serial_overrides = serial_overrides or {}
    unknown = sorted(set(serial_overrides) - set(config.devices))
    if unknown:
        raise ValueError(f"--device-serial names unknown device(s) {unknown}")
    devices = {}
    for name, device in config.devices.items():
        configured_serial = raw_devices_json["devices"][name]["serial"]
        serial = device.serial
        if use_wifi and WIFI_SERIAL_SEPARATOR in configured_serial:
            serial = configured_serial
        serial = serial_overrides.get(name, serial)
        devices[name] = dataclasses.replace(device, serial=serial)
    return dataclasses.replace(config, devices=devices)


def load_session_devices(
    use_wifi: bool,
    host_device_name: str | None = None,
    joiner_device_names: list[str] | str | None = None,
    use_all_joiners: bool = False,
    serial_overrides: dict[str, str] | None = None,
    devices_file: Path = DEVICES_FILE,
) -> tuple[LabConfig, dict[str, Device]]:
    raw_devices_json = json.loads(devices_file.read_text())
    config = apply_serial_rules(load_lab_config(use_wifi=use_wifi), raw_devices_json, use_wifi, serial_overrides)
    names_by_role = resolve_session_device_names(raw_devices_json, host_device_name, joiner_device_names, use_all_joiners)
    return config, {role: config.devices[name] for role, name in names_by_role.items()}


def joiner_devices(devices_by_role: dict[str, Device]) -> dict[str, Device]:
    return {role: device for role, device in devices_by_role.items() if role != ROLE_HOST}


def add_device_selection_arguments(parser, host_help: str = "devices.json name of the host (default session_roles.host)") -> None:
    """Shared by the session scripts: --host-device, repeatable --joiner-device,
    --all-joiners, --device-serial."""
    parser.add_argument("--host-device", help=host_help)
    parser.add_argument(
        "--joiner-device", action="append",
        help="devices.json name of a joiner; repeat for N joiners (default session_roles.join, e.g. sm_a037f)",
    )
    parser.add_argument("--all-joiners", action="store_true", help=f"join every phone in devices.json {SESSION_JOINERS_KEY}")
    parser.add_argument("--device-serial", action="append", metavar="NAME=SERIAL", help="override one phone's adb serial (the 3a's Wi-Fi port)")


def session_devices_from_arguments(arguments) -> tuple[LabConfig, dict[str, Device]]:
    return load_session_devices(
        arguments.wifi, arguments.host_device, arguments.joiner_device, arguments.all_joiners,
        parse_serial_overrides(arguments.device_serial),
    )
