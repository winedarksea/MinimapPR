"""One phone's chirp-lab run folder: capture.wav, session.json, events.jsonl."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.app_sweep_waveform import AppSweepSpec, app_sweep_samples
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

    @property
    def missing_end_seconds(self) -> float:
        """Audio the phone captured, by its timestamps, that capture.wav does not hold."""
        last_captured = max(stamp.frame_position for stamp in self.capture_timestamps)
        return max(0.0, (last_captured - self.samples.shape[0]) / self.sample_rate_hz)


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
            if fields.shape[0] < 8:
                raise PhoneRunFolderError(f"{path}: the fmt chunk is cut short")
            if fields[0] != _WAV_FORMAT_PCM or fields[1] != 1 or fields[7] != _PCM16_BITS:
                raise PhoneRunFolderError(f"{path}: expected mono PCM16")
            sample_rate_hz = int.from_bytes(content[body + 4 : body + 8], "little")
        if chunk_id == b"data":
            if sample_rate_hz is None:
                raise PhoneRunFolderError(f"{path}: data chunk before fmt chunk")
            if sample_rate_hz <= 0:
                raise PhoneRunFolderError(f"{path}: the header states no sample rate")
            usable_bytes = (len(content) - body) // _PCM16_BYTES * _PCM16_BYTES
            pcm = np.frombuffer(content, dtype="<i2", offset=body, count=usable_bytes // _PCM16_BYTES)
            return pcm.astype(np.float32) / np.float32(_PCM16_FULL_SCALE), sample_rate_hz
        cursor = body + chunk_size + (chunk_size & 1)
    raise PhoneRunFolderError(f"{path}: no data chunk")


def _read_events(path: Path) -> tuple[list[Mapping[str, Any]], int]:
    events: list[Mapping[str, Any]] = []
    unparsed = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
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
    try:
        waveform = session["schedule"]["waveform"]
        spec = AppSweepSpec(
            kind=str(waveform["kind"]),
            band_low_hz=float(waveform["band_low_hz"]),
            band_high_hz=float(waveform["band_high_hz"]),
            duration_s=float(waveform["duration_s"]),
        )
        app_sweep_samples(spec)  # refuses what the app cannot have played
        return spec
    except (KeyError, TypeError, ValueError) as exc:
        raise PhoneRunFolderError(f"{directory}: session.json names no usable sweep waveform ({exc!r})") from exc


def _read_session(directory: Path) -> Mapping[str, Any]:
    try:
        session = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    except ValueError as exc:
        raise PhoneRunFolderError(f"{directory}: session.json is not valid JSON ({exc})") from exc
    if not isinstance(session, dict):
        raise PhoneRunFolderError(f"{directory}: session.json is not a JSON object")
    return session


def _wall_minus_nano_ns(events: list[Mapping[str, Any]], session: Mapping[str, Any]) -> int | None:
    """Phone wall clock minus System.nanoTime: from the timestamps, else from the run's start."""
    differences = [
        int(event["wall_ms"]) * _NANOSECONDS_PER_MILLISECOND - int(event["t_ns"])
        for event in events
        if event["type"] == "capture_timestamp" and event.get("wall_ms") and event.get("t_ns") is not None
    ]
    if not differences and session.get("started_wall_ms") and session.get("started_ns") is not None:
        differences = [int(session["started_wall_ms"]) * _NANOSECONDS_PER_MILLISECOND - int(session["started_ns"])]
    return int(np.median(differences)) if differences else None


def _stamps_and_played_sweeps(events: list[Mapping[str, Any]]) -> tuple[list[CaptureTimestamp], list[PlayedSweep]]:
    stamps: list[CaptureTimestamp] = []
    played: list[PlayedSweep] = []
    for event in events:
        if event["type"] == "capture_timestamp" and event.get("frame_position") is not None and event.get("nano_time"):
            stamps.append(CaptureTimestamp(int(event["frame_position"]), int(event["nano_time"])))
        elif event["type"] == "emission" and event.get("played", True) and event.get("target_ns") is not None:
            played.append(
                PlayedSweep(int(event["emission_index"]), int(event["output_frame_index"]), int(event["target_ns"]))
            )
    return stamps, played


def load_phone_run_folder(directory: Path) -> PhoneRunFolder:
    directory = Path(directory)
    for name in ("capture.wav", "session.json", "events.jsonl"):
        if not (directory / name).is_file():
            raise PhoneRunFolderError(f"{directory}: {name} is missing")
    session = _read_session(directory)
    samples, sample_rate_hz = read_app_wav(directory / "capture.wav")
    if samples.shape[0] == 0:
        raise PhoneRunFolderError(f"{directory}: capture.wav holds no audio")
    events, unparsed = _read_events(directory / "events.jsonl")

    try:
        stamps, played = _stamps_and_played_sweeps(events)
        wall_minus_nano_ns = _wall_minus_nano_ns(events, session)
    except (KeyError, TypeError, ValueError) as exc:
        raise PhoneRunFolderError(f"{directory}: events.jsonl or session.json holds an unusable value ({exc!r})") from exc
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
        wall_minus_nano_ns=wall_minus_nano_ns,
        gnss_fixes=tuple(fixes),
        unusable_gnss_event_count=unusable_fixes,
        unparsed_event_line_count=unparsed,
        events=tuple(events),
    )
