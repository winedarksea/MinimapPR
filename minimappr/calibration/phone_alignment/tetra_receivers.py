"""The bundle's own nodes as timed receivers: audio, GPS time per sample, position, clock error."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.calibration.frame_timing import NodeFrameTimingTable
from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig
from minimappr.config import Settings
from minimappr.core.sound_speed import (
    SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS,
    default_environment_sound_speed_mps,
    speed_of_sound_mps,
)

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class BundleReceiver:
    """One bundle node. Times are seconds after the session reference time."""

    node_id: str
    audio: NDArray[np.float32]  # (channels, samples)
    sample_rate_hz: int
    frame_first_samples: NDArray[np.int64]
    frame_sample_counts: NDArray[np.int64]
    frame_start_seconds: NDArray[np.float64]
    clock_std_seconds: float
    worst_time_quality: str | None
    position_m: NDArray[np.float64]
    position_std_m: float
    position_std_was_stated: bool
    sensor_offsets_m: NDArray[np.float64]
    orientation: Mapping[str, float]

    def time_at_sample(self, sample: float) -> float | None:
        """Packet time of a sample; None in a gap (no packet vouches for it).

        Uses the frame that holds the sample, so timestamp steps and drift are
        followed instead of averaged away.
        """
        index = int(np.searchsorted(self.frame_first_samples, sample, side="right")) - 1
        if index < 0:
            return None
        offset = sample - self.frame_first_samples[index]
        # Up to one sample past the last one: arrivals fall between samples.
        if offset > self.frame_sample_counts[index]:
            return None
        return float(self.frame_start_seconds[index] + offset / self.sample_rate_hz)

    def covers_time(self, seconds: float) -> bool:
        index = int(np.searchsorted(self.frame_start_seconds, seconds, side="right")) - 1
        if index < 0:
            return False
        return seconds - self.frame_start_seconds[index] <= self.frame_sample_counts[index] / self.sample_rate_hz


@dataclass(frozen=True, slots=True)
class SessionSoundSpeed:
    speed_mps: float
    std_mps: float
    temperature_was_measured: bool


def session_sound_speed(manifest: Mapping[str, Any], config: ClockSolveConfig) -> SessionSoundSpeed:
    """The bundle's air; without a live reading the speed is the default and far less certain."""
    environment = manifest.get("environment") or {}
    temperature_c = environment.get("temperature_c")
    humidity = environment.get("humidity_fraction")
    measured = environment.get("source") != "fallback" and temperature_c is not None
    speed = (
        speed_of_sound_mps(temperature_c, 0.5 if humidity is None else humidity)
        if temperature_c is not None
        else default_environment_sound_speed_mps()
    )
    temperature_std_c = config.live_temperature_std_c if measured else config.fallback_temperature_std_c
    return SessionSoundSpeed(speed, temperature_std_c * SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS, measured)


def _clock_std_seconds(table: NodeFrameTimingTable | None, settings: Settings) -> tuple[float, str | None]:
    """The node's worst clock class over the session, on the server's own scale."""
    unknown = settings.localization_clock_unknown_uncertainty_seconds
    if table is None or not table.frames:
        return unknown, None
    by_class = settings.localization_clock_class_uncertainty_seconds
    qualities = {frame.time_quality for frame in table.frames}
    if None in qualities:
        return unknown, None
    worst = max(qualities, key=lambda quality: by_class.get(quality, unknown))
    return float(by_class.get(worst, unknown)), worst


def load_bundle_receivers(
    bundle: CalibrationBundle, *, reference_time_ns: int, config: ClockSolveConfig
) -> list[BundleReceiver]:
    settings = Settings()
    receivers = []
    for node in bundle.manifest.get("nodes", []):
        node_id = str(node["node_id"])
        if node.get("position_m") is None:
            continue
        audio, sample_rate_hz = bundle.node_audio(node_id)
        table = bundle.node_frame_timing(node_id)
        clock_std, worst_quality = _clock_std_seconds(table, settings)
        if table is not None and table.frames:
            first_samples = np.asarray([frame.sample_offset for frame in table.frames], dtype=np.int64)
            counts = np.asarray([frame.sample_count for frame in table.frames], dtype=np.int64)
            starts = np.asarray([frame.start_time_ns - reference_time_ns for frame in table.frames], dtype=np.float64)
        else:
            first_samples = np.zeros(1, dtype=np.int64)
            counts = np.asarray([audio.shape[1]], dtype=np.int64)
            starts = np.asarray([int(node.get("audio_start_time_ns") or 0) - reference_time_ns], dtype=np.float64)
        stated_std = node.get("position_std_m")
        assumed_std = (
            config.unstated_operator_position_std_m
            if node.get("position_source") == "operator_override"
            else config.unstated_node_position_std_m
        )
        offsets = node.get("sensor_offsets_m") or [[0.0, 0.0, 0.0]] * audio.shape[0]
        receivers.append(
            BundleReceiver(
                node_id=node_id,
                audio=audio,
                sample_rate_hz=sample_rate_hz,
                frame_first_samples=first_samples,
                frame_sample_counts=counts,
                frame_start_seconds=starts / NANOSECONDS_PER_SECOND,
                clock_std_seconds=clock_std,
                worst_time_quality=worst_quality,
                position_m=np.asarray(node["position_m"], dtype=np.float64),
                position_std_m=float(assumed_std if stated_std is None else stated_std),
                position_std_was_stated=stated_std is not None,
                sensor_offsets_m=np.asarray(offsets, dtype=np.float64),
                orientation=dict(node.get("orientation") or {}),
            )
        )
    return receivers
