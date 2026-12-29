"""Phone layout, stimulus generation and adb playback for the tetra bearing test.

One phone plays at a time (round-robin over phones per repeat); each clip is
logged as a JSONL ``clip`` record with Mac wall-clock start/end. Dry runs use
a virtual clock and issue no adb commands.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import time
import wave
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from tetra_bearing_math import compass_bearing_deg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adb_executable import find_adb_executable  # noqa: E402

REMOTE_CLIP_DIRECTORY = "/sdcard/Download/mmpr_live"
MUSIC_STREAM_INDEX = 3
ADB_COMMAND_TIMEOUT_S = 30.0
DEFAULT_STOP_PACKAGE = "com.google.android.apps.youtube.music"
VOLUME_GET_PATTERN = re.compile(r"volume is (\d+) in range \[(\d+)\.\.(\d+)\]")
REMOTE_NAME_UNSAFE_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]+")
LOG_RECORD_SESSION = "tetra_phone_session"
LOG_RECORD_CLIP = "clip"
STIMULUS_PINK_NOISE = "pink_noise"
STIMULUS_BIRD = "bird"

# Pink-noise burst: inside the array's ~50 Hz–3.27 kHz localization band.
PINK_NOISE_SAMPLE_RATE_HZ = 48_000
PINK_NOISE_DURATION_S = 1.0
PINK_NOISE_LOW_HZ = 100.0
PINK_NOISE_HIGH_HZ = 3200.0
PINK_NOISE_FADE_S = 0.020
PINK_NOISE_PEAK_FULL_SCALE = 0.89  # about -1 dBFS
PINK_NOISE_SEED = 20261207
PCM16_FULL_SCALE = 32767
PCM16_SAMPLE_WIDTH_BYTES = 2

DEFAULT_NODE_ID = "sirith-tetra-6b9b"


@dataclass(frozen=True)
class PhonePlacement:
    name: str
    serial: str
    east_m: float
    north_m: float
    up_m: float = 0.0
    component: str | None = None
    stop_package: str | None = None
    volume: int | None = None

    @property
    def truth_bearing_deg(self) -> float:
        return compass_bearing_deg(self.east_m, self.north_m)


DEFAULT_PHONES = (
    PhonePlacement("pixel7a", "192.168.1.16:34531", -1.958, -0.085),
    PhonePlacement("pixel3a", "adb-94AAY0LSDM-jDawzX._adb-tls-connect._tcp", 0.063, 1.449),
    PhonePlacement("a03s", "R9ZRC0JQ8ZR", 0.964, 0.530),
)


@dataclass(frozen=True)
class Layout:
    node_id: str = DEFAULT_NODE_ID
    phones: tuple[PhonePlacement, ...] = DEFAULT_PHONES


def load_layout(path: Path | None) -> Layout:
    """JSON: {"node_id": ..., "phones": [{"name", "serial", "east_m", "north_m", "up_m"?,
    "component"?, "stop_package"?, "volume"?}, ...]}; either key may be omitted."""
    if path is None:
        return Layout()
    data = json.loads(path.read_text())
    phones = tuple(PhonePlacement(**phone) for phone in data["phones"]) if "phones" in data else DEFAULT_PHONES
    return Layout(node_id=data.get("node_id", DEFAULT_NODE_ID), phones=phones)


@dataclass(frozen=True)
class Stimulus:
    kind: str
    local_path: Path
    duration_s: float
    expected_common_name: str | None = None
    extra_fields: dict = field(default_factory=dict)

    @property
    def remote_name(self) -> str:
        return REMOTE_NAME_UNSAFE_CHARACTERS.sub("_", self.local_path.name)


def pink_noise_samples(seed: int = PINK_NOISE_SEED) -> np.ndarray:
    """1/f power spectrum, zeroed outside the band, raised-cosine fades, -1 dBFS peak."""
    sample_count = int(round(PINK_NOISE_SAMPLE_RATE_HZ * PINK_NOISE_DURATION_S))
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(sample_count))
    frequencies = np.fft.rfftfreq(sample_count, d=1.0 / PINK_NOISE_SAMPLE_RATE_HZ)
    in_band = (frequencies >= PINK_NOISE_LOW_HZ) & (frequencies <= PINK_NOISE_HIGH_HZ)
    shaping = np.zeros_like(frequencies)
    shaping[in_band] = 1.0 / np.sqrt(frequencies[in_band])
    samples = np.fft.irfft(spectrum * shaping, n=sample_count)
    fade_count = int(round(PINK_NOISE_FADE_S * PINK_NOISE_SAMPLE_RATE_HZ))
    fade = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_count))
    samples[:fade_count] *= fade
    samples[-fade_count:] *= fade[::-1]
    return samples * (PINK_NOISE_PEAK_FULL_SCALE / float(np.max(np.abs(samples))))


def write_pink_noise_wav(output_directory: Path) -> Stimulus:
    output_directory.mkdir(parents=True, exist_ok=True)
    path = output_directory / "mmpr_pink_noise_1s.wav"
    pcm = np.round(pink_noise_samples() * PCM16_FULL_SCALE).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(PCM16_SAMPLE_WIDTH_BYTES)
        handle.setframerate(PINK_NOISE_SAMPLE_RATE_HZ)
        handle.writeframes(pcm.tobytes())
    return Stimulus(STIMULUS_PINK_NOISE, path, PINK_NOISE_DURATION_S)


def connected_serials(runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> set[str]:
    output = runner([find_adb_executable(), "devices"], capture_output=True, text=True, check=True, timeout=ADB_COMMAND_TIMEOUT_S).stdout
    serials = set()
    for line in output.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) == 2 and parts[1].strip() == "device":
            serials.add(parts[0].strip())
    return serials


def parse_volume_output(output: str) -> tuple[int, int, int] | None:
    """``volume is 18 in range [0..25]`` -> (18, 0, 25)."""
    match = VOLUME_GET_PATTERN.search(output)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3))) if match else None


class AdbPhone:
    """Thin adb wrapper for one serial; ``dry_run`` records commands instead of running them."""

    def __init__(self, placement: PhonePlacement, dry_run: bool, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run):
        self.placement = placement
        self.dry_run = dry_run
        self.runner = runner
        self.issued_commands: list[list[str]] = []

    def _adb(self, *arguments: str) -> str:
        executable = "adb" if self.dry_run else find_adb_executable()
        command = [executable, "-s", self.placement.serial, *arguments]
        self.issued_commands.append(command)
        if self.dry_run:
            return ""
        return self.runner(command, capture_output=True, text=True, check=True, timeout=ADB_COMMAND_TIMEOUT_S).stdout

    def push(self, stimulus: Stimulus) -> None:
        self._adb("shell", "mkdir", "-p", REMOTE_CLIP_DIRECTORY)
        self._adb("push", str(stimulus.local_path), f"{REMOTE_CLIP_DIRECTORY}/{stimulus.remote_name}")

    def wake(self) -> None:
        self._adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")

    def music_volume(self) -> tuple[int, int, int] | None:
        return parse_volume_output(self._adb("shell", "cmd", "media_session", "volume", "--stream", str(MUSIC_STREAM_INDEX), "--get"))

    def set_music_volume(self, volume: int) -> None:
        self._adb("shell", "cmd", "media_session", "volume", "--stream", str(MUSIC_STREAM_INDEX), "--set", str(volume))

    def play(self, stimulus: Stimulus, component: str | None) -> None:
        arguments = ["shell", "am", "start", "-a", "android.intent.action.VIEW",
                     "-d", f"file://{REMOTE_CLIP_DIRECTORY}/{stimulus.remote_name}", "-t", "audio/wav"]
        if component:
            arguments += ["-n", component]
        self._adb(*arguments)

    def stop(self, stop_package: str | None) -> None:
        self._adb("shell", "input", "keyevent", "KEYCODE_MEDIA_STOP")
        if stop_package:
            self._adb("shell", "am", "force-stop", stop_package)


@dataclass(frozen=True)
class PlaybackOptions:
    volume: int
    repeats: int
    gap_s: float
    play_margin_s: float
    lead_in_s: float
    maximum_clip_s: float | None
    component: str | None
    stop_package: str | None
    dry_run: bool


def _stop_package_for(placement: PhonePlacement, options: PlaybackOptions) -> str | None:
    component = placement.component or options.component
    if placement.stop_package:
        return placement.stop_package
    if component and "/" in component:
        return component.split("/", 1)[0]
    return options.stop_package


def run_playback(
    layout: Layout, phones: list[AdbPhone], stimuli: list[Stimulus], options: PlaybackOptions, log_path: Path,
    after_clip: Callable[[dict], None] | None = None,
    clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Push, then play every stimulus ``repeats`` times on each phone in turn."""
    virtual_time_s = clock()

    def now() -> float:
        return virtual_time_s if options.dry_run else clock()

    def wait(seconds: float) -> None:
        nonlocal virtual_time_s
        if options.dry_run:
            virtual_time_s += seconds
        else:
            sleep(seconds)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    previous_volumes: dict[str, tuple[int, int, int] | None] = {}
    applied_volumes: dict[str, int] = {}
    for phone in phones:
        for stimulus in stimuli:
            phone.push(stimulus)
        previous_volumes[phone.placement.name] = phone.music_volume()
        requested = phone.placement.volume if phone.placement.volume is not None else options.volume
        volume_range = previous_volumes[phone.placement.name]
        applied_volumes[phone.placement.name] = min(max(requested, volume_range[1]), volume_range[2]) if volume_range else requested
    records: list[dict] = []
    total = options.repeats * len(stimuli) * len(phones)
    with log_path.open("a") as log:
        header = {
            "type": LOG_RECORD_SESSION, "mac_host": socket.gethostname(), "started_mac_time_s": now(),
            "node_id": layout.node_id, "volume": options.volume, "applied_volumes": applied_volumes,
            "previous_volumes": {name: (value[0] if value else None) for name, value in previous_volumes.items()},
            "gap_s": options.gap_s, "play_margin_s": options.play_margin_s, "repeats": options.repeats,
            "stimuli": [stimulus.local_path.name for stimulus in stimuli],
            "phones": [asdict(phone.placement) | {"truth_bearing_deg": phone.placement.truth_bearing_deg} for phone in phones],
            "dry_run": options.dry_run,
        }
        log.write(json.dumps(header) + "\n")
        try:
            for phone in phones:
                phone.wake()
                phone.set_music_volume(applied_volumes[phone.placement.name])
            wait(options.lead_in_s)
            index = 0
            for repeat_index in range(options.repeats):
                for stimulus in stimuli:
                    for phone in phones:
                        placement = phone.placement
                        played_s = stimulus.duration_s if options.maximum_clip_s is None else min(stimulus.duration_s, options.maximum_clip_s)
                        phone.wake()
                        started_s = now()
                        phone.play(stimulus, placement.component or options.component)
                        # Launch latency of the player app is unknown, hence the margin.
                        wait(played_s + options.play_margin_s)
                        phone.stop(_stop_package_for(placement, options))
                        ended_s = now()
                        record = {
                            "type": LOG_RECORD_CLIP, "index": index, "repeat_index": repeat_index,
                            "phone": placement.name, "serial": placement.serial,
                            "east_m": placement.east_m, "north_m": placement.north_m, "up_m": placement.up_m,
                            "truth_bearing_deg": placement.truth_bearing_deg,
                            "clip_name": stimulus.local_path.name, "clip_kind": stimulus.kind,
                            "expected_common_name": stimulus.expected_common_name,
                            "clip_duration_s": stimulus.duration_s, "played_duration_s": played_s,
                            "mac_start_s": started_s, "mac_end_s": ended_s,
                            "volume": applied_volumes[placement.name], "dry_run": options.dry_run,
                            **stimulus.extra_fields,
                        }
                        log.write(json.dumps(record) + "\n")
                        log.flush()
                        records.append(record)
                        index += 1
                        print(f"[{index}/{total}] {placement.name:8s} {stimulus.local_path.name} ({played_s:.1f} s, truth {placement.truth_bearing_deg:.1f}°)")
                        if after_clip is not None:
                            after_clip(record)
                        if index < total:
                            wait(options.gap_s)
        finally:
            for phone in phones:
                previous = previous_volumes.get(phone.placement.name)
                if previous is not None:
                    phone.set_music_volume(previous[0])
    return records
