"""What a field session does to one phone over adb."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from chirp_lab_devices import Device, LabConfig, adb, broadcast, external_files_directory, is_connected, service_status, shell, start_activity

BUNDLE_FILES = ("capture.wav", "session.json", "events.jsonl")
MICROPHONE_PERMISSION = "android.permission.RECORD_AUDIO"
MUSIC_STREAM = 3
CLOCK_OFFSET_SAMPLES = 5
RUNNING_TIMEOUT_S = 15.0
STOPPED_TIMEOUT_S = 15.0
STATUS_POLL_S = 0.5
PULL_TIMEOUT_S = 600

# Everything an adb call can raise: a phone problem, never a reason to abandon the other phones.
PHONE_ERRORS = (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired)


class PhoneError(RuntimeError):
    pass


@dataclass(frozen=True)
class SessionPhone:
    device: Device
    taped_position_m: tuple[float, float, float] | None = None
    position_std_m: float | None = None
    self_path_m: float | None = None
    self_path_std_m: float | None = None
    speaker_offset_world_m: tuple[float, float, float] | None = None

    @property
    def name(self) -> str:
        return self.device.name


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


def media_volume(config: LabConfig, device: Device, query: str = "get-stream-volume") -> int:
    """`cmd audio get-stream-volume` prints `... -> <index>`."""
    return int(shell(config, device, f"cmd audio {query} {MUSIC_STREAM}").strip().rsplit("->", 1)[-1])


def prepare_phone(config: LabConfig, device: Device, volume: int | None) -> int:
    """Connected, awake, unlocked, at the asked volume; returns the media volume in use."""
    if not is_connected(config, device):
        raise PhoneError("not connected")
    if "package:" not in shell(config, device, f"pm path {config.package}", check=False):
        raise PhoneError(f"{config.package} is not installed")
    if f"{MICROPHONE_PERMISSION}: granted=false" in shell(config, device, f"dumpsys package {config.package}", check=False):
        raise PhoneError(f"{config.package} may not use the microphone: grant it in the app")
    # A dark screen refuses the mic foreground-service start.
    shell(config, device, "input keyevent KEYCODE_WAKEUP")
    shell(config, device, "wm dismiss-keyguard", check=False)
    time.sleep(STATUS_POLL_S)
    if "isKeyguardShowing=true" in shell(config, device, "dumpsys window", check=False):
        raise PhoneError("the keyguard is showing: unlock by hand")
    if volume is not None:
        # `cmd media_session volume --set` silently does nothing on Android 17.
        shell(config, device, f"cmd audio set-volume {MUSIC_STREAM} {volume}")
    current = media_volume(config, device)
    if volume is not None and current != volume:
        raise PhoneError(f"media volume reads {current} after setting {volume}")
    if current == 0:
        raise PhoneError("media volume is 0: the sweeps would be silent (pass --volume)")
    return current


def chirp_lab_status(config: LabConfig, device: Device) -> dict | None:
    """None when no run is in the service (which `dumpsys` shows as nothing at all)."""
    if not is_connected(config, device):
        raise PhoneError("not connected")
    return service_status(config, device, check=True).get("CHIRP_LAB_STATUS")


def _status_or_adb_error(config: LabConfig, device: Device) -> tuple[dict | None, Exception | None]:
    """For polling: one failed adb call says nothing about the run, so the caller asks again."""
    try:
        return chirp_lab_status(config, device), None
    except PHONE_ERRORS as error:
        return None, error


def require_no_run(config: LabConfig, device: Device) -> None:
    status = chirp_lab_status(config, device)
    if status and status.get("running"):
        raise PhoneError(f"already running {status.get('run_id')!r}")


def start_phone(config: LabConfig, device: Device, extras: dict[str, object]) -> None:
    """Returns once the app says this run is recording."""
    start_activity(config, device, extras)
    deadline = time.monotonic() + RUNNING_TIMEOUT_S
    while True:
        status, adb_error = _status_or_adb_error(config, device)
        if status and status.get("run_id") == extras["run_id"]:
            if status.get("failure"):
                raise PhoneError(f"the run failed: {status['failure']}")
            if status.get("running"):
                return
        if time.monotonic() >= deadline:
            raise PhoneError(f"not recording {RUNNING_TIMEOUT_S:.0f} s after the start (last status {adb_error or status})")
        time.sleep(STATUS_POLL_S)


def check_running(config: LabConfig, device: Device, run_id: str) -> None:
    status = chirp_lab_status(config, device)
    if not status or status.get("run_id") != run_id or not status.get("running"):
        raise PhoneError(f"stopped recording during the session (status {status})")
    if status.get("failure"):
        raise PhoneError(f"still recording, but {status['failure']}")


def _runs_something_else(status: dict | None, run_id: str) -> bool:
    return bool(status and status.get("running") and status.get("run_id") != run_id)


def stop_phone(config: LabConfig, device: Device, run_id: str) -> None:
    """Returns once the app has closed the run's files. The stop names no run, so a later session's is left alone."""
    status, _ = _status_or_adb_error(config, device)
    if _runs_something_else(status, run_id):
        return
    broadcast(config, device, "CHIRP_LAB_STOP")
    deadline = time.monotonic() + STOPPED_TIMEOUT_S
    while True:
        status, adb_error = _status_or_adb_error(config, device)
        if adb_error is None and (not (status and status.get("running")) or _runs_something_else(status, run_id)):
            return
        if time.monotonic() >= deadline:
            raise PhoneError(f"not known to have stopped {STOPPED_TIMEOUT_S:.0f} s after stop ({adb_error or 'still recording'})")
        time.sleep(STATUS_POLL_S)


def pull_run(config: LabConfig, device: Device, run_id: str, destination: Path) -> None:
    """Every file is tried, so one bad file does not leave the others on the phone.

    A file gets its real name only when all of it arrived; a broken pull leaves ``<name>.partial``.
    """
    destination.mkdir(parents=True, exist_ok=True)
    remote = external_files_directory(config, run_id)
    failures = []
    for name in BUNDLE_FILES:
        try:
            partial = destination / f"{name}.partial"
            adb(config, device, "pull", f"{remote}/{name}", str(partial), timeout_s=PULL_TIMEOUT_S)
            if partial.stat().st_size == 0:
                failures.append(f"{name} is empty")
            else:
                partial.replace(destination / name)
        except PHONE_ERRORS as error:
            failures.append(f"{name}: {error}")
    if failures:
        raise PhoneError(f"pull of {remote}: " + "; ".join(failures))
