"""Exact capsule signals for a source around the Sirith tetra.

Plane waves are rendered as FFT-domain phase advances (no interpolation
low-pass), near-field sources as per-capsule delay + 1/r gain. Both use the
listener frame of ``ambisonic_convention`` (+X front, +Y left, +Z up) with
the array centroid at the origin, the frame the A-to-B output must report.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from minimappr.spatial_audio.ambisonic_convention import unit_direction_from_azimuth_elevation
from minimappr.spatial_audio.geometry import (
    SIRITH_MIC_POSITIONS_M,
    SPEED_OF_SOUND_MPS,
    centroid_corrected_positions,
)

DEFAULT_SOURCE_BAND_HZ = (150.0, 6000.0)
DEFAULT_SOURCE_PEAK = 0.25


def band_limited_noise_spectrum(
    sample_rate_hz: int,
    n_samples: int,
    *,
    band_hz: tuple[float, float] = DEFAULT_SOURCE_BAND_HZ,
    seed: int = 20261128,
) -> NDArray[np.complex128]:
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(n_samples))
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate_hz)
    spectrum[(freqs < band_hz[0]) | (freqs > band_hz[1])] = 0.0
    return spectrum


def render_source_on_tetra(
    azimuth_deg: float,
    elevation_deg: float,
    *,
    sample_rate_hz: int = 16_000,
    n_samples: int = 16_000,
    distance_m: float | None = None,
    band_hz: tuple[float, float] = DEFAULT_SOURCE_BAND_HZ,
) -> NDArray[np.float32]:
    """Return ``(4, n_samples)`` capsule signals; ``distance_m=None`` = plane wave."""
    spectrum = band_limited_noise_spectrum(sample_rate_hz, n_samples, band_hz=band_hz)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate_hz)
    capsules, _ = centroid_corrected_positions(SIRITH_MIC_POSITIONS_M)
    direction = unit_direction_from_azimuth_elevation(
        math.radians(azimuth_deg), math.radians(elevation_deg)
    )
    if distance_m is None:
        advances_s = capsules @ direction / SPEED_OF_SOUND_MPS
        gains = np.ones(capsules.shape[0])
    else:
        source_m = direction * float(distance_m)
        ranges_m = np.linalg.norm(source_m[np.newaxis, :] - capsules, axis=1)
        advances_s = (float(distance_m) - ranges_m) / SPEED_OF_SOUND_MPS
        gains = float(distance_m) / ranges_m
    channels = np.stack(
        [
            gain * np.fft.irfft(spectrum * np.exp(2j * np.pi * freqs * advance_s), n_samples)
            for gain, advance_s in zip(gains, advances_s)
        ]
    )
    return (channels * (DEFAULT_SOURCE_PEAK / np.max(np.abs(channels)))).astype(np.float32)


def wrap_degrees(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0
