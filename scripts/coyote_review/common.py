"""Shared constants, file layout and audio helpers for the coyote review scripts.

Recordings may contain speech, so everything derived from them stays in one
data directory outside git (``--data-dir``, default ``~/mini250_fixes/coyote``).

    rows.jsonl.gz          detection rows and saved embeddings (read-only export)
    clips/<id>.wav         copied recordings
    scores/<id>.npz        per-frame model evidence from score_clips.py
    round<N>/selection.json   which clips, why and in what order: never served to the labeller
    round<N>/media/        opaque-named audio and spectrograms the review page serves
    round<N>/answers.json  the labeller's answers
"""

from __future__ import annotations

import datetime
import gzip
import json
import os
import struct
import zlib
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import soundfile
from scipy.signal import butter, sosfiltfilt

DEFAULT_DATA_DIRECTORY = Path.home() / "mini250_fixes" / "coyote"
SITE_TIME_ZONE = ZoneInfo("America/Chicago")
# The indoor test node joined the live server at this time; anything it heard is not field audio.
EXCLUDED_NODE_ID = "sirith-tetra-d100"
COYOTE_LABEL = "coyote"

NANOSECONDS_PER_SECOND = 1_000_000_000
# Coyote fundamentals sit at roughly 400-2000 Hz with harmonics above; the wind that fills
# these recordings is almost all below the lower edge and would otherwise set the level.
CALL_BAND_HZ = (300.0, 6000.0)
_CALL_BAND_FILTER_ORDER = 4
LISTENING_TARGET_RMS = 0.08
LISTENING_PEAK = 0.95
EXCERPT_SECONDS = 6.0


def load_page_items(round_directory: Path) -> list[dict[str, Any]]:
    """The clips the page plays. Item names repeat when a round is chosen again, so media built for an
    earlier selection would credit each answer to another clip: refuse it."""
    items = json.loads((round_directory / "page_items.json").read_text(encoding="utf-8"))
    selection = json.loads((round_directory / "selection.json").read_text(encoding="utf-8"))["items"]
    detection_by_item = {entry["item"]: entry["detection_id"] for entry in selection}
    for entry in items:
        # Rounds built before the id was recorded have none to compare.
        if "detection_id" in entry and detection_by_item.get(entry["item"]) != entry["detection_id"]:
            raise RuntimeError(f"{round_directory}: the media was built for another selection; run build_media again")
    return items


def read_clip(path: Path) -> tuple[np.ndarray, int]:
    samples, sample_rate_hz = soundfile.read(str(path), dtype="float32", always_2d=True)
    return samples.mean(axis=1), int(sample_rate_hz)


def isolate_call_band(samples: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    upper_hz = min(CALL_BAND_HZ[1], 0.45 * sample_rate_hz)
    sections = butter(
        _CALL_BAND_FILTER_ORDER, (CALL_BAND_HZ[0], upper_hz), "bandpass", fs=sample_rate_hz, output="sos"
    )
    return sosfiltfilt(sections, samples).astype(np.float32)


def normalise_for_listening(samples: np.ndarray) -> np.ndarray:
    """Raise a faint clip to a comfortable level; the soft limiter keeps one gust from setting the gain."""
    root_mean_square = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    if root_mean_square <= 0.0:
        return samples
    return (LISTENING_PEAK * np.tanh(samples * (LISTENING_TARGET_RMS / root_mean_square) / LISTENING_PEAK)).astype(
        np.float32
    )


def load_detection_rows(data_directory: Path) -> dict[str, dict[str, Any]]:
    with gzip.open(data_directory / "rows.jsonl.gz", "rt", encoding="utf-8") as lines:
        return {row["id"]: row for row in map(json.loads, lines)}


def used_excluded_node(row: dict[str, Any]) -> bool:
    fields = (row.get("source_node_id"), row.get("source_sensors_json"), row.get("reference_sensor"))
    return any(EXCLUDED_NODE_ID in (field or "") for field in fields)


def local_time(timestamp_ns: int) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(timestamp_ns / NANOSECONDS_PER_SECOND, SITE_TIME_ZONE)


def night_of(timestamp_ns: int) -> str:
    """Noon-to-noon date, so one night of calling is not split at midnight."""
    return (local_time(timestamp_ns) - datetime.timedelta(hours=12)).date().isoformat()


def write_json_atomically(path: Path, document: Any) -> None:
    """Replace ``path`` in one step, so a crash leaves the old or the new file and never half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=1)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_path, path)


def encode_greyscale_png(pixels: np.ndarray) -> bytes:
    """8-bit greyscale PNG from ``[rows, columns]`` uint8 (the environment has no imaging package)."""
    height, width = pixels.shape

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    scanlines = np.concatenate([np.zeros((height, 1), np.uint8), pixels.astype(np.uint8)], axis=1).tobytes()
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b"")
