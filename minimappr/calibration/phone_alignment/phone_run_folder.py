"""One phone's chirp-lab run folder: capture.wav, session.json, events.jsonl."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.app_sweep_waveform import AppSweepSpec
from minimappr.calibration.phone_alignment.capture_breaks import CaptureTimestamp
from minimappr.calibration.phone_alignment.phone_gnss_fixes import PhoneGnssFix, parse_gnss_fixes

_WAV_FORMAT_PCM = 1
_PCM16_BITS = 16
_PCM16_BYTES = 2
_PCM16_FULL_SCALE = 32_767.0
_NANOSECONDS_PER_MILLISECOND = 1_000_000


class PhoneRunFolderError(ValueError):
    """The run folder cannot be used; the message says what is missing."""


@dataclass(frozen=True, slots=True)
class PlayedSweep:
    emission_index: int
    output_frame_index: int
    # The app's predicted play time (System.nanoTime); used only to know where to look.
    target_nano_time: int


@dataclass(frozen=True, slots=True)
class PhoneRunFolder:
    directory: Path
    samples: NDArray[np.float32]
    sample_rate_hz: int
    sweep: AppSweepSpec
    played_sweeps: tuple[PlayedSweep, ...]
    capture_timestamps: tuple[CaptureTimestamp, ...]
    # Phone wall clock minus System.nanoTime; None when the log has no wall time.
    wall_minus_nano_ns: int | None
    gnss_fixes: tuple[PhoneGnssFix, ...]
    unusable_gnss_event_count: int
    unparsed_event_line_count: int
    events: tuple[Mapping[str, Any], ...]


def read_app_wav(path: Path) -> tuple[NDArray[np.float32], int]:
    """Mono PCM16. A killed app leaves a short header, so the file length is trusted."""
    content = path.read_bytes()
    if len(content) < 12 or content[:4] != b"RIFF" or content[8:12] != b"WAVE":
        raise PhoneRunFolderError(f"{path}: not a RIFF/WAVE file")
    cursor = 12
    sample_rate_hz: int | None = None
    while cursor + 8 <= len(content):
        chunk_id = content[cursor : cursor + 4]
        chunk_size = int.from_bytes(content[cursor + 4 : cursor + 8], "little")
        body = cursor + 8
        if chunk_id == b"fmt ":
            fields = np.frombuffer(content[body : body + 16], dtype="<u2")
            if fields[0] != _WAV_FORMAT_PCM or fields[1] != 1 or fields[7] != _PCM16_BITS:
                raise PhoneRunFolderError(f"{path}: expected mono PCM16")
            sample_rate_hz = int.from_bytes(content[body + 4 : body + 8], "little")
        if chunk_id == b"data":
            if sample_rate_hz is None:
                raise PhoneRunFolderError(f"{path}: data chunk before fmt chunk")
            usable_bytes = (len(content) - body) // _PCM16_BYTES * _PCM16_BYTES
            pcm = np.frombuffer(content, dtype="<i2", offset=body, count=usable_bytes // _PCM16_BYTES)
            return pcm.astype(np.float32) / np.float32(_PCM16_FULL_SCALE), sample_rate_hz
        cursor = body + chunk_size + (chunk_size & 1)
    raise PhoneRunFolderError(f"{path}: no data chunk")


def _read_events(path: Path) -> tuple[list[Mapping[str, Any]], int]:
    events: list[Mapping[str, Any]] = []
    unparsed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:  # a killed app truncates its last line
            unparsed += 1
            continue
        if isinstance(event, dict) and "type" in event:
            events.append(event)
        else:
            unparsed += 1
    return events, unparsed


def _sweep_spec(session: Mapping[str, Any], directory: Path) -> AppSweepSpec:
    waveform = (session.get("schedule") or {}).get("waveform") or {}
    try:
        return AppSweepSpec(
            kind=str(waveform["kind"]),
            band_low_hz=float(waveform["band_low_hz"]),
            band_high_hz=float(waveform["band_high_hz"]),
            duration_s=float(waveform["duration_s"]),
        )
    except KeyError as exc:
        raise PhoneRunFolderError(f"{directory}: session.json names no sweep waveform ({exc})") from exc


def load_phone_run_folder(directory: Path) -> PhoneRunFolder:
    directory = Path(directory)
    for name in ("capture.wav", "session.json", "events.jsonl"):
        if not (directory / name).is_file():
            raise PhoneRunFolderError(f"{directory}: {name} is missing")
    session = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    samples, sample_rate_hz = read_app_wav(directory / "capture.wav")
    events, unparsed = _read_events(directory / "events.jsonl")

    stamps: list[CaptureTimestamp] = []
    wall_minus_nano: list[int] = []
    played: list[PlayedSweep] = []
    for event in events:
        if event["type"] == "capture_timestamp" and event.get("frame_position") is not None and event.get("nano_time"):
            stamps.append(CaptureTimestamp(int(event["frame_position"]), int(event["nano_time"])))
            if event.get("wall_ms"):
                wall_minus_nano.append(int(event["wall_ms"]) * _NANOSECONDS_PER_MILLISECOND - int(event["t_ns"]))
        elif event["type"] == "emission" and event.get("played", True) and event.get("target_ns") is not None:
            played.append(
                PlayedSweep(int(event["emission_index"]), int(event["output_frame_index"]), int(event["target_ns"]))
            )
    if not stamps:
        raise PhoneRunFolderError(f"{directory}: events.jsonl holds no capture_timestamp")
    fixes, unusable_fixes = parse_gnss_fixes(events)
    return PhoneRunFolder(
        directory=directory,
        samples=samples,
        sample_rate_hz=sample_rate_hz,
        sweep=_sweep_spec(session, directory),
        played_sweeps=tuple(sorted(played, key=lambda sweep: sweep.output_frame_index)),
        capture_timestamps=tuple(stamps),
        wall_minus_nano_ns=int(np.median(wall_minus_nano)) if wall_minus_nano else None,
        gnss_fixes=tuple(fixes),
        unusable_gnss_event_count=unusable_fixes,
        unparsed_event_line_count=unparsed,
        events=tuple(events),
    )
