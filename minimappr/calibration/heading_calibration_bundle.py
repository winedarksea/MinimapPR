"""Read one node's audio and reported geometry from a calibration bundle (directory or .zip)."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
from numpy.typing import NDArray

BUNDLE_KIND = "minimappr_calibration_bundle"


@dataclass(frozen=True, slots=True)
class BundleNodeRecording:
    node_id: str
    audio: NDArray[np.float64]  # (samples, channels)
    sample_rate_hz: int
    sensor_offsets_m: NDArray[np.float64]  # (channels, 3), body frame, as captured
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


def _read_member(bundle_path: Path, member: str) -> bytes:
    if bundle_path.is_dir():
        return (bundle_path / member).read_bytes()
    with zipfile.ZipFile(bundle_path) as archive:
        return archive.read(member)


def load_bundle_node_recording(bundle_path: Path, node_id: str | None = None) -> BundleNodeRecording:
    """``node_id`` may be omitted when the bundle holds exactly one node."""
    bundle_path = Path(bundle_path)
    manifest = json.loads(_read_member(bundle_path, "manifest.json"))
    if manifest.get("kind") != BUNDLE_KIND:
        raise ValueError(f"{bundle_path} is not a minimappr calibration bundle")
    nodes = manifest.get("nodes") or []
    if node_id is None:
        if len(nodes) != 1:
            raise ValueError(f"{bundle_path} holds {len(nodes)} nodes; pass the node id")
        node = nodes[0]
    else:
        matches = [entry for entry in nodes if entry.get("node_id") == node_id]
        if not matches:
            raise ValueError(f"node {node_id!r} is not in {bundle_path}")
        node = matches[0]
    audio, sample_rate_hz = soundfile.read(
        io.BytesIO(_read_member(bundle_path, node["audio_file"])), always_2d=True, dtype="float64"
    )
    offsets = np.asarray(node.get("sensor_offsets_m") or [], dtype=np.float64)
    if offsets.shape != (audio.shape[1], 3):
        raise ValueError(
            f"{bundle_path}: {offsets.shape[0] if offsets.ndim else 0} sensor offsets for {audio.shape[1]} audio channels"
        )
    orientation = node.get("orientation") or {}
    return BundleNodeRecording(
        node_id=str(node["node_id"]),
        audio=audio,
        sample_rate_hz=int(sample_rate_hz),
        sensor_offsets_m=offsets,
        yaw_deg=float(orientation.get("yaw_deg", 0.0)),
        pitch_deg=float(orientation.get("pitch_deg", 0.0)),
        roll_deg=float(orientation.get("roll_deg", 0.0)),
    )
