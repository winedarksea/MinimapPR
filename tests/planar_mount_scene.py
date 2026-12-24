"""One 5-mic planar board at any orientation hearing one distant broadband source."""

from __future__ import annotations

import math

import numpy as np

from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.models import NodeOrientation
from minimappr.spatial_audio.geometry import orientation_rotation_matrix
from tests.helpers import synthesize_delayed_array_channels

SAMPLE_RATE_HZ = 48_000
_CORNER_M = 0.025 * math.sqrt(0.5)
PLANAR_OFFSETS_M: list[tuple[float, float, float]] = [
    (_CORNER_M, _CORNER_M, 0.0),
    (-_CORNER_M, _CORNER_M, 0.0),
    (-_CORNER_M, -_CORNER_M, 0.0),
    (_CORNER_M, -_CORNER_M, 0.0),
    (0.0, 0.0, 0.0),
]
# Rendered longer than the window kept, so the propagation delay's empty lead-in is cut off.
_LEAD_IN_SAMPLES = 8_192


def planar_sensor_positions_m(orientation: NodeOrientation, *, origin_m) -> np.ndarray:
    return np.asarray(origin_m) + np.asarray(PLANAR_OFFSETS_M) @ orientation_rotation_matrix(orientation).T


def planar_channels(sensor_positions_m, *, source_position_m, sample_count: int = 4_096, seed: int = 11) -> np.ndarray:
    """Channels-first white noise from ``source_position_m`` with true propagation delays."""
    source = np.random.default_rng(seed).normal(0.0, 0.1, size=_LEAD_IN_SAMPLES + sample_count)
    channels = synthesize_delayed_array_channels(
        source,
        SAMPLE_RATE_HZ,
        source_position_m=tuple(source_position_m),
        sensor_offsets_m=[tuple(position) for position in sensor_positions_m],
        sound_speed_mps=speed_of_sound_mps(temperature_c=20.0, humidity_fraction=0.5),
    )
    return channels[:, _LEAD_IN_SAMPLES:]


def bearing_error_deg(offset_from_node_m, true_direction) -> float:
    offset = np.asarray(offset_from_node_m, dtype=np.float64)
    true_unit = np.asarray(true_direction, dtype=np.float64) / np.linalg.norm(true_direction)
    return math.degrees(math.acos(float(np.clip(offset @ true_unit / np.linalg.norm(offset), -1.0, 1.0))))
