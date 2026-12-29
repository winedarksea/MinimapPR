"""The field app's sweep, sample for sample.

Mirrors ``minimappr-core/src/sync/chirp_waveform.rs`` (f64 phase, f32 sample)
and the PCM16 conversion of ``minimappr-ffi/src/chirp_waveforms.rs``; the app
plays exactly those bytes. ``tests/fixtures/field_app_sweep_pcm16.json`` holds
the Rust output this module must equal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

APP_SAMPLE_RATE_HZ = 48_000
_TAPER_FRACTION = 0.1
_PCM16_FULL_SCALE = 32_767.0
_PCM16_MINIMUM = -32_768.0


@dataclass(frozen=True, slots=True)
class AppSweepSpec:
    """``schedule.waveform`` of a run's session.json."""

    kind: str  # updown_hfm | hfm | lfm
    band_low_hz: float
    band_high_hz: float
    duration_s: float


def _sweep_phase_radians(kind: str, start_hz: float, end_hz: float, duration_s: float, t: NDArray[np.float64]):
    if kind == "lfm":
        return 2.0 * np.pi * (start_hz * t + (end_hz - start_hz) * t * t / (2.0 * duration_s))
    curvature = (end_hz - start_hz) / (end_hz * duration_s)
    return -2.0 * np.pi * start_hz / curvature * np.log(1.0 - curvature * t)


def _tukey_gain(length: int) -> NDArray[np.float64]:
    taper_samples = int(length * _TAPER_FRACTION / 2.0)
    index = np.arange(length)
    edge_distance = np.minimum(index, length - 1 - index)
    if taper_samples == 0:
        return np.ones(length)
    ramp = 0.5 - 0.5 * np.cos(np.pi * edge_distance / taper_samples)
    return np.where(edge_distance >= taper_samples, 1.0, ramp)


def _single_sweep(kind: str, start_hz: float, end_hz: float, duration_s: float) -> NDArray[np.float32]:
    length = int(np.floor(duration_s * APP_SAMPLE_RATE_HZ + 0.5))
    t = np.arange(length) / float(APP_SAMPLE_RATE_HZ)
    return (np.sin(_sweep_phase_radians(kind, start_hz, end_hz, duration_s, t)) * _tukey_gain(length)).astype(np.float32)


def app_sweep_samples(spec: AppSweepSpec) -> NDArray[np.float32]:
    """Unit-peak mono sweep at 48 kHz."""
    if not 0.0 < spec.band_low_hz < spec.band_high_hz < APP_SAMPLE_RATE_HZ / 2 or spec.duration_s <= 0.0:
        raise ValueError(f"invalid app sweep: {spec}")
    if spec.kind == "updown_hfm":
        half_s = 0.5 * spec.duration_s
        return np.concatenate(
            [
                _single_sweep("hfm", spec.band_low_hz, spec.band_high_hz, half_s),
                _single_sweep("hfm", spec.band_high_hz, spec.band_low_hz, half_s),
            ]
        )
    if spec.kind in ("hfm", "lfm"):
        return _single_sweep(spec.kind, spec.band_low_hz, spec.band_high_hz, spec.duration_s)
    raise ValueError(f"unknown app sweep kind {spec.kind!r}")


def app_sweep_pcm16(spec: AppSweepSpec, level_dbfs: float) -> NDArray[np.int16]:
    """The int16 samples on the driven speaker channel."""
    scaled = app_sweep_samples(spec).astype(np.float64) * (10.0 ** (level_dbfs / 20.0) * _PCM16_FULL_SCALE)
    # Rust rounds halves away from zero; numpy rounds them to even.
    rounded = np.copysign(np.floor(np.abs(scaled) + 0.5), scaled)
    return np.clip(rounded, _PCM16_MINIMUM, _PCM16_FULL_SCALE).astype(np.int16)
