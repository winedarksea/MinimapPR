"""Omni-scan energy gate relative to each node's tracked noise floor (plan 2E,
default on since wave 4; the absolute ``omni_scan_min_rms`` gate stays and is OR'd).

Why: the scanner skipped any window whose full-band RMS sat under the absolute
``omni_scan_min_rms`` (0.001), roughly 30 dB over a quiet MEMS site's floor,
so a faint far call was never classified (faint-call admission review: "no
call was classified ... the binding limit is the absolute min_rms").

Why sub-bands, not full-band RMS: a call 10 dB over the floor in its own band
lifts the full-band level of broadband self-noise by under 1 dB (a
2.8 kHz-wide call in 24 kHz of white noise). The window is therefore cut into
short blocks, each block's power summed into log-spaced sub-bands of the
classifier band, and the gate passes when any sub-band's loudest block stands
``relative_db`` over that sub-band's floor.

The floor per (node, sub-band) is a low percentile of the window's block
levels, tracked across scans: it falls at once to a quieter window and rises
with ``floor_rise_seconds`` (scans arrive ~30 s apart), so a source that
stays for minutes (a hovering drone, a generator) still counts as activity
until the floor learns it, while the window's own percentile keeps a single
scan honest from the first window on (no warm-up).

Fluctuating ambience (rain clicks) passes this gate most of the time; that
costs classifier CPU only (the sidecar's omni coverage has no energy gate at
all), never a detection the absolute gate would have produced.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

DECIBELS_PER_POWER_DECADE = 10.0
# Least-recently-scanned node floors are evicted beyond this (memory bound only).
MAX_TRACKED_NODE_FLOORS = 1024


@dataclass(frozen=True, slots=True)
class OmniScanNoiseFloorGateConfig:
    """Settings projection (integrator: ``omni_scan_noise_floor_relative_enabled``,
    ``omni_scan_relative_db``); the remaining fields are analysis constants."""

    enabled: bool = False
    # Loudest block over the floor, per sub-band, that counts as activity.
    relative_db: float = 10.0
    block_seconds: float = 0.05
    band_min_hz: float = 150.0
    band_max_hz: float = 12_000.0
    sub_band_count: int = 6
    # Percentile of a window's block levels taken as that window's floor.
    floor_percentile: float = 20.0
    floor_rise_seconds: float = 300.0
    # Power floor for the dB conversion (digital silence must not give -inf).
    minimum_block_power: float = 1e-14

    def __post_init__(self) -> None:
        if not (math.isfinite(self.relative_db) and self.relative_db > 0.0):
            raise ValueError("relative_db must be > 0")
        if not self.block_seconds > 0.0:
            raise ValueError("block_seconds must be > 0")
        if not 0.0 < self.band_min_hz < self.band_max_hz:
            raise ValueError("band must satisfy 0 < band_min_hz < band_max_hz")
        if self.sub_band_count < 1:
            raise ValueError("sub_band_count must be >= 1")
        if not 0.0 <= self.floor_percentile < 100.0:
            raise ValueError("floor_percentile must be in [0, 100)")
        if not self.floor_rise_seconds > 0.0:
            raise ValueError("floor_rise_seconds must be > 0")
        if not self.minimum_block_power > 0.0:
            raise ValueError("minimum_block_power must be > 0")


@dataclass(frozen=True, slots=True)
class OmniScanGateDecision:
    passed: bool
    # Largest (loudest block - tracked floor) over sub-bands, dB; None when the
    # window was too short or the band empty at this sample rate.
    peak_excess_db: float | None


def sub_band_block_levels_db(
    audio: np.ndarray, sample_rate_hz: int, config: OmniScanNoiseFloorGateConfig
) -> np.ndarray | None:
    """Block x sub-band power levels (dB), shape (blocks, sub_bands); None
    when the window holds fewer than two blocks or no FFT bin falls in the band."""
    block_samples = int(round(config.block_seconds * sample_rate_hz))
    block_count = audio.size // block_samples if block_samples > 0 else 0
    if block_count < 2:
        return None
    blocks = np.asarray(audio[: block_count * block_samples], dtype=np.float64).reshape(block_count, block_samples)
    spectrum_power = np.square(np.abs(np.fft.rfft(blocks, axis=1))) / block_samples
    bin_frequencies_hz = np.fft.rfftfreq(block_samples, d=1.0 / sample_rate_hz)
    # The band is clipped to Nyquist: a 16 kHz stream has no energy above 8 kHz to judge.
    band_max_hz = min(config.band_max_hz, sample_rate_hz / 2.0)
    if band_max_hz <= config.band_min_hz:
        return None
    edges_hz = np.geomspace(config.band_min_hz, band_max_hz, config.sub_band_count + 1)
    columns = []
    for low_hz, high_hz in zip(edges_hz[:-1], edges_hz[1:]):
        in_sub_band = (bin_frequencies_hz >= low_hz) & (bin_frequencies_hz < high_hz)
        if np.any(in_sub_band):
            columns.append(spectrum_power[:, in_sub_band].sum(axis=1))
    if not columns:
        return None
    power = np.maximum(np.stack(columns, axis=1), config.minimum_block_power)
    return DECIBELS_PER_POWER_DECADE * np.log10(power)


class OmniScanNoiseFloorGate:
    """Per-node tracked sub-band floors; one ``evaluate`` call per scanned window."""

    def __init__(self, config: OmniScanNoiseFloorGateConfig) -> None:
        self._config = config
        # node id -> (floor dB per sub-band, scan clock seconds of the last update)
        self._floor_by_node: OrderedDict[str, tuple[np.ndarray, float]] = OrderedDict()

    @property
    def config(self) -> OmniScanNoiseFloorGateConfig:
        return self._config

    def tracked_floor_db(self, node_id: str) -> np.ndarray | None:
        entry = self._floor_by_node.get(node_id)
        return None if entry is None else entry[0].copy()

    def evaluate(
        self, node_id: str, audio: np.ndarray, sample_rate_hz: int, scan_clock_seconds: float
    ) -> OmniScanGateDecision:
        """Update the node's floor with this window and judge the window's
        loudest blocks against the floor as updated (which never exceeds the
        window's own percentile, so a window cannot hide behind a stale high floor)."""
        levels_db = sub_band_block_levels_db(audio, sample_rate_hz, self._config)
        if levels_db is None or not np.all(np.isfinite(levels_db)):
            return OmniScanGateDecision(passed=False, peak_excess_db=None)
        window_floor_db = np.percentile(levels_db, self._config.floor_percentile, axis=0)
        floor_db = self._updated_floor(node_id, window_floor_db, scan_clock_seconds)
        peak_excess_db = float(np.max(levels_db.max(axis=0) - floor_db))
        return OmniScanGateDecision(passed=peak_excess_db >= self._config.relative_db, peak_excess_db=peak_excess_db)

    def _updated_floor(self, node_id: str, window_floor_db: np.ndarray, scan_clock_seconds: float) -> np.ndarray:
        previous = self._floor_by_node.get(node_id)
        if previous is None or previous[0].shape != window_floor_db.shape:
            # First window, or the sub-band layout changed with the sample rate.
            floor_db = window_floor_db
        else:
            previous_floor_db, previous_clock_seconds = previous
            elapsed_seconds = max(scan_clock_seconds - previous_clock_seconds, 0.0)
            rise_fraction = 1.0 - math.exp(-elapsed_seconds / self._config.floor_rise_seconds)
            risen_floor_db = previous_floor_db + rise_fraction * (window_floor_db - previous_floor_db)
            # Falls at once into a quieter window, rises slowly toward a louder one.
            floor_db = np.minimum(window_floor_db, risen_floor_db)
        self._floor_by_node[node_id] = (floor_db, scan_clock_seconds)
        self._floor_by_node.move_to_end(node_id)
        if len(self._floor_by_node) > MAX_TRACKED_NODE_FLOORS:
            self._floor_by_node.popitem(last=False)
        return floor_db


__all__ = [
    "OmniScanGateDecision",
    "OmniScanNoiseFloorGate",
    "OmniScanNoiseFloorGateConfig",
    "sub_band_block_levels_db",
]
