"""When a rendered flyby is audible: in-band SNR timeline from rendered audio.

Drone power comes from the drone-only companion render (no ambient beds, no
ambient noise, near-silent mics); noise power from the ambient-only gate scene
(same site, devices, beds and duration). Both are band-passed to
``AudibilityConfig.band_*``, averaged over each node's mics in fixed windows,
and the SNR at a window is the best node's ``drone / ambient`` power ratio.
The flyby is audible from the start of the first run of above-threshold
windows lasting ``audible_minimum_run_seconds`` to the end of the last such run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from minimappr.calibration.bundle import CalibrationBundle
from minimappr.sim.drone_flyby_gate_config import AudibilityConfig

NANOSECONDS_PER_SECOND = 1_000_000_000
# Floor on power ratios so silent windows give a finite (very low) SNR.
POWER_FLOOR = 1e-30


@dataclass(frozen=True, slots=True)
class AudibilityTimeline:
    window_start_ns: tuple[int, ...]
    window_seconds: float
    best_node_snr_db: tuple[float, ...]
    threshold_db: float
    minimum_run_windows: int = 1

    @property
    def audible_window_indices(self) -> list[int]:
        """Windows above the threshold inside runs of at least ``minimum_run_windows``."""
        indices: list[int] = []
        run: list[int] = []
        for index, snr_db in enumerate((*self.best_node_snr_db, float("-inf"))):
            if snr_db >= self.threshold_db:
                run.append(index)
                continue
            if len(run) >= self.minimum_run_windows:
                indices.extend(run)
            run = []
        return indices

    @property
    def audible_start_ns(self) -> int | None:
        indices = self.audible_window_indices
        return self.window_start_ns[indices[0]] if indices else None

    @property
    def audible_end_ns(self) -> int | None:
        indices = self.audible_window_indices
        if not indices:
            return None
        return self.window_start_ns[indices[-1]] + int(round(self.window_seconds * NANOSECONDS_PER_SECOND))

    @property
    def peak_snr_db(self) -> float | None:
        return max(self.best_node_snr_db) if self.best_node_snr_db else None

    @property
    def audible_seconds(self) -> float:
        return len(self.audible_window_indices) * self.window_seconds


def windowed_band_power(channels_first: np.ndarray, sample_rate_hz: int, config: AudibilityConfig) -> np.ndarray:
    """Mean in-band power over channels for each whole window."""
    sos = butter(
        config.band_filter_order,
        [config.band_low_hz, config.band_high_hz],
        btype="bandpass",
        fs=sample_rate_hz,
        output="sos",
    )
    filtered = sosfiltfilt(sos, np.asarray(channels_first, dtype=np.float64), axis=-1)
    window_samples = int(round(config.window_seconds * sample_rate_hz))
    window_count = filtered.shape[-1] // window_samples
    trimmed = filtered[..., : window_count * window_samples]
    per_channel = np.mean(np.square(trimmed).reshape(filtered.shape[0], window_count, window_samples), axis=-1)
    return per_channel.mean(axis=0)


def best_node_snr_db(drone_power_by_node: list[np.ndarray], ambient_power_by_node: list[np.ndarray]) -> np.ndarray:
    """Per window, the highest node SNR (dB); windows truncated to the shortest series."""
    window_count = min(len(series) for series in [*drone_power_by_node, *ambient_power_by_node])
    snr_by_node = [
        10.0
        * np.log10(np.maximum(drone[:window_count], POWER_FLOOR) / np.maximum(ambient[:window_count], POWER_FLOOR))
        for drone, ambient in zip(drone_power_by_node, ambient_power_by_node)
    ]
    return np.max(np.vstack(snr_by_node), axis=0)


def audibility_timeline(
    drone_only_bundle: CalibrationBundle, ambient_only_bundle: CalibrationBundle, config: AudibilityConfig
) -> AudibilityTimeline:
    node_ids = [node["node_id"] for node in drone_only_bundle.manifest["nodes"]]
    drone_power, ambient_power = [], []
    for node_id in node_ids:
        drone_audio, drone_rate_hz = drone_only_bundle.node_audio(node_id)
        ambient_audio, ambient_rate_hz = ambient_only_bundle.node_audio(node_id)
        if drone_rate_hz != ambient_rate_hz:
            raise ValueError(f"node {node_id}: drone-only {drone_rate_hz} Hz vs ambient {ambient_rate_hz} Hz")
        drone_power.append(windowed_band_power(drone_audio, drone_rate_hz, config))
        ambient_power.append(windowed_band_power(ambient_audio, ambient_rate_hz, config))
    snr_db = best_node_snr_db(drone_power, ambient_power)
    audio_start_ns = int(drone_only_bundle.node_manifest(node_ids[0]).get("audio_start_time_ns") or 0)
    window_ns = int(round(config.window_seconds * NANOSECONDS_PER_SECOND))
    return AudibilityTimeline(
        window_start_ns=tuple(audio_start_ns + index * window_ns for index in range(len(snr_db))),
        window_seconds=config.window_seconds,
        best_node_snr_db=tuple(float(value) for value in snr_db),
        threshold_db=config.audible_snr_threshold_db,
        minimum_run_windows=max(1, int(round(config.audible_minimum_run_seconds / config.window_seconds))),
    )
