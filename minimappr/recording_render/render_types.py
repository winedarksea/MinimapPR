"""Shared data shapes and rate constants for the offline recording render."""

from __future__ import annotations

from dataclasses import dataclass

SAMPLE_RATE_HZ = 16_000      # Default fallback; actual rate read from segment headers
OUTPUT_RATE_HZ = 48_000      # Target rate for IAMF encode, loudness, and WAV output
SAMPLES_PER_FRAME = 512      # IAMF codec frame size at OUTPUT_RATE_HZ
SUBTRACT_BLOCK = 512         # Block size (at capture rate) for time-varying subtraction


@dataclass
class TrackTrajectory:
    track_id: str
    waypoints: list[tuple[int, tuple[float, float, float]]]
    """List of (sample_offset, (x, y, z)) waypoints at the capture sample rate."""
    label: str = ""
    tqi: float = 0.0
    label_confidence: float = 0.0
    localization_confidence: float = 0.0


@dataclass
class LoudnessMeasurement:
    integrated_lufs: float
    true_peak_dbfs: float


@dataclass(frozen=True)
class IamfStreamGroupLayout:
    group_index: int
    group_type: str
    stream_indices: tuple[int, ...]


@dataclass(frozen=True)
class RecordingSource:
    stream_key: str
    channel_count: int
    sample_rate_hz: int
    role: str
    coverage_ratio: float
