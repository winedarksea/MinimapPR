#!/usr/bin/env python3
"""Turn calibration captures into a dataset bundle that holds no coordinates.

usage: python scripts/pack_outdoor_captures.py CAPTURE_DIR ... --archive OUT.tar
           --location-period NAME [--firmware-build NODE=BUILD ...]

A capture is a ``<session>_calibration`` folder of the server (``POST /api/v1/recordings``).
Per node the bundle gets ``<session>_<node>.wav``, unchanged, and a JSON file built from an
allow-list: copying the server's files and removing the known coordinate fields would let any
new one through. The JSON also lists where audio is missing. The server fills lost packets
with zeros, which look like very quiet, perfectly shared noise.

``--location-period`` and ``--firmware-build`` keep captures apart when a node was moved or
reflashed between them: both change the noise and possibly the channel order.
Write the archive below localization_dataset/, which git ignores: it holds private audio.
The archive is byte-identical for the same input, so its hash identifies the content.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SCHEMA_VERSION = 1
MINIMUM_ZERO_RUN_SECONDS = 0.001
UNKNOWN_FIRMWARE = "unknown"
# From the manifest's node entry; channel offsets are relative to the node, not a site position.
COPIED_NODE_FIELDS = ("node_id", "node_type", "sample_rate_hz", "channel_sensor_ids", "sensor_offsets_m", "audio_start_time_ns")
COPIED_DETECTION_FIELDS = ("label", "label_confidence", "report_window_start_ns", "report_window_end_ns")


def zero_filled_runs(samples: np.ndarray, sample_rate_hz: int) -> list[tuple[int, int]]:
    """Stretches where every channel is exactly zero, as (first, past-the-last) sample."""
    is_zero = np.concatenate(([False], np.all(samples == 0, axis=1), [False])).astype(np.int8)
    edges = np.diff(is_zero)
    runs = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    shortest = MINIMUM_ZERO_RUN_SECONDS * sample_rate_hz
    return [(int(first), int(end)) for first, end in runs if end - first >= shortest]


def frame_timing_gaps(frames: list[dict], sample_count: int) -> list[tuple[int, int]]:
    """Samples no received packet covers."""
    gaps, covered_until = [], 0
    for frame in sorted(frames, key=lambda frame: frame["sample_offset"]):
        if frame["sample_offset"] > covered_until:
            gaps.append((covered_until, frame["sample_offset"]))
        covered_until = max(covered_until, frame["sample_offset"] + frame["sample_count"])
    if covered_until < sample_count:
        gaps.append((covered_until, sample_count))
    return gaps


def joined_runs(runs: list[tuple[int, int]]) -> list[list[int]]:
    joined: list[list[int]] = []
    for first, end in sorted(runs):
        if joined and first <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([first, end])
    return joined


def describe_node_capture(
    capture_dir: Path, node: dict, manifest: dict, *, location_period: str, firmware_builds: dict[str, str]
) -> tuple[Path, dict]:
    """(WAV path, JSON content) of one node of a capture."""
    wav_path = capture_dir / node["audio_file"]
    sample_rate_hz, samples = wavfile.read(wav_path)
    if samples.ndim != 2 or samples.shape[1] != len(node["channel_sensor_ids"]):
        raise ValueError(f"{wav_path}: {samples.shape} samples do not fit {len(node['channel_sensor_ids'])} channels")
    if sample_rate_hz != round(node["sample_rate_hz"]):
        raise ValueError(f"{wav_path}: {sample_rate_hz} Hz, but the manifest says {node['sample_rate_hz']}")
    frames = json.loads((capture_dir / node["frame_timing_file"]).read_text(encoding="utf-8"))["frames"]
    detections = json.loads((capture_dir / "detections.json").read_text(encoding="utf-8"))["detections"]
    missing = joined_runs(frame_timing_gaps(frames, len(samples)) + zero_filled_runs(samples, sample_rate_hz))
    return wav_path, {
        "schema_version": SCHEMA_VERSION,
        "session_id": manifest["session_id"],
        "created_utc": manifest["created_utc"],
        "location_period": location_period,
        "firmware_build": firmware_builds.get(node["node_id"], UNKNOWN_FIRMWARE),
        **{key: node[key] for key in COPIED_NODE_FIELDS},
        "temperature_c": manifest["environment"]["temperature_c"],
        "sample_count": len(samples),
        "missing_audio_samples": missing,
        "missing_audio_fraction": sum(end - first for first, end in missing) / len(samples),
        "detections": [{key: row.get(key) for key in COPIED_DETECTION_FIELDS} for row in detections],
    }


def _add_file(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    entry = tarfile.TarInfo(name)  # owner, mode and time stay at fixed defaults
    entry.size = len(content)
    archive.addfile(entry, io.BytesIO(content))


def pack(capture_dirs: list[Path], archive_path: Path, *, location_period: str, firmware_builds: dict[str, str]) -> int:
    """Write the archive; returns the number of recordings in it."""
    entries: dict[str, bytes] = {}
    for capture_dir in capture_dirs:
        manifest = json.loads((capture_dir / "manifest.json").read_text(encoding="utf-8"))
        for node in manifest["nodes"]:
            wav_path, description = describe_node_capture(
                capture_dir, node, manifest, location_period=location_period, firmware_builds=firmware_builds
            )
            stem = f"{manifest['session_id']}_{node['node_id']}"
            if f"{stem}.wav" in entries:
                raise ValueError(f"{stem} appears twice")
            entries[f"{stem}.wav"] = wav_path.read_bytes()
            entries[f"{stem}.json"] = (json.dumps(description, indent=1, sort_keys=True) + "\n").encode()
    with tarfile.open(archive_path, "x", format=tarfile.USTAR_FORMAT) as archive:
        for name in sorted(entries):
            _add_file(archive, name, entries[name])
    return len(entries) // 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--location-period", required=True)
    parser.add_argument("--firmware-build", nargs="*", default=(), metavar="NODE=BUILD")
    args = parser.parse_args(argv)
    firmware_builds = dict(text.split("=", 1) for text in args.firmware_build)
    count = pack(args.captures, args.archive, location_period=args.location_period, firmware_builds=firmware_builds)
    print(f"{count} recordings -> {args.archive}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
