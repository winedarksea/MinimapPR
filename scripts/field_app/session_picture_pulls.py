"""Pull ``SESSION_PICTURE`` / ``SYNC_STATUS`` / ``SESSION_ENTRY`` from every
session phone (host + N joiners) over adb, and store each pull as one JSONL
record with its Mac wall-time bracket.

Pull record (one per phone per pull; roles per session_device_roles.py)::

    {"type": "pull", "role": "host", "device": "pixel7a", "serial": "...",
     "mac_before_s": 1795790867.81, "mac_after_s": 1795790867.93,
     "session_picture": {...} | null, "sync_status": {...} | null,
     "session_entry": {...} | null}

``recent_detections`` is a rolling list on the phone, so poll during
playback (``SessionPicturePoller``) rather than once at the end.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from session_picture_parsing import SESSION_ENTRY_PREFIX, SESSION_PICTURE_PREFIX, SYNC_STATUS_PREFIX, extract_status_lines

CHIRP_LAB_DIRECTORY = Path(__file__).resolve().parent.parent / "chirp_lab"
if str(CHIRP_LAB_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(CHIRP_LAB_DIRECTORY))

from chirp_lab_devices import Device, LabConfig, shell  # noqa: E402
from session_device_roles import load_session_devices  # noqa: E402

DEFAULT_POLL_INTERVAL_S = 2.0
PULL_RECORD_TYPE = "pull"


def dumpsys_command(config: LabConfig) -> str:
    return f"dumpsys activity service {config.package}/{config.service}"


def load_lab_config_with_roles(
    use_wifi: bool, host_device_name: str | None = None, joiner_device_name: list[str] | str | None = None
) -> tuple[LabConfig, dict[str, Device]]:
    """devices.json config plus {"host": Device, "join": Device[, "join2": ...]};
    names override session_roles (e.g. ``--joiner-device sm_a037f`` for the A03s).
    Kept for older callers; session_device_roles.load_session_devices is the full form."""
    return load_session_devices(use_wifi, host_device_name, joiner_device_name)


def pull_device(config: LabConfig, role: str, device: Device, clock: Callable[[], float] = time.time) -> dict:
    before = clock()
    try:
        output = shell(config, device, dumpsys_command(config), check=False)
        error = None
    except Exception as exception:  # adb timeout or a vanished device must not kill the poller
        output, error = "", f"{type(exception).__name__}: {exception}"
    after = clock()
    statuses = extract_status_lines(output)
    record = {
        "type": PULL_RECORD_TYPE,
        "role": role,
        "device": device.name,
        "serial": device.serial,
        "mac_before_s": before,
        "mac_after_s": after,
        "session_picture": statuses.get(SESSION_PICTURE_PREFIX),
        "sync_status": statuses.get(SYNC_STATUS_PREFIX),
        "session_entry": statuses.get(SESSION_ENTRY_PREFIX),
    }
    if error:
        record["error"] = error
    return record


def pull_all(config: LabConfig, devices_by_role: dict[str, Device]) -> list[dict]:
    return [pull_device(config, role, device) for role, device in devices_by_role.items()]


def append_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def read_pull_records(path: Path) -> list[dict]:
    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("type") == PULL_RECORD_TYPE:
            records.append(record)
    return records


def pull_record_from_raw_dump(role: str, dump_text: str) -> dict:
    """A saved ``dumpsys`` text file has no Mac bracket; the caller must
    supply ``--clock-offset-s``."""
    statuses = extract_status_lines(dump_text)
    return {
        "type": PULL_RECORD_TYPE,
        "role": role,
        "device": None,
        "serial": None,
        "mac_before_s": None,
        "mac_after_s": None,
        "session_picture": statuses.get(SESSION_PICTURE_PREFIX),
        "sync_status": statuses.get(SYNC_STATUS_PREFIX),
        "session_entry": statuses.get(SESSION_ENTRY_PREFIX),
    }


@dataclass
class SessionPicturePoller:
    """Background thread appending a pull of every phone each interval."""

    config: LabConfig
    devices_by_role: dict[str, Device]
    output_path: Path
    interval_s: float = DEFAULT_POLL_INTERVAL_S

    def __post_init__(self) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="session-picture-poller", daemon=True)
        self.pull_count = 0

    def _run(self) -> None:
        while not self._stop.is_set():
            append_records(self.output_path, pull_all(self.config, self.devices_by_role))
            self.pull_count += 1
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
