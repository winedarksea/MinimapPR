"""Shared helpers for tests/test_nearest_node_selection*.py and tests/test_cross_node_alignment*.py.

Synthetic scenes use an analytic band-limited source ``s(t)`` (a sum of
random-phase tones), so every receiver's signal can be evaluated exactly at
its retarded time: ``x_R(t) = s(t_e)`` with ``t = t_e + |p(t_e) - R| / c``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from minimappr.object_render.listener_frame_trajectories import NodePose, TimedSitePosition
from minimappr.object_render.nearest_node_selection import NodeCoverage
from minimappr.object_render.source_propagation_timing import (
    NANOSECONDS_PER_SECOND,
    SourcePositionTrack,
    SourcePropagationConfig,
    SourcePropagationModel,
)
from minimappr.object_render.types import CovarianceTier, ExtractedStem

SAMPLE_RATE_HZ = 48_000
T0_NS = 1_763_700_000_000_000_000  # GPS-era packet time, too large for float64 ns


@dataclass(frozen=True)
class BandLimitedSource:
    frequencies_hz: np.ndarray
    phases_rad: np.ndarray
    amplitudes: np.ndarray

    @classmethod
    def random(cls, seed: int, tone_count: int = 160, low_hz: float = 150.0, high_hz: float = 8000.0) -> "BandLimitedSource":
        rng = np.random.default_rng(seed)
        return cls(
            frequencies_hz=rng.uniform(low_hz, high_hz, tone_count),
            phases_rad=rng.uniform(0.0, 2.0 * np.pi, tone_count),
            amplitudes=rng.uniform(0.5, 1.0, tone_count) / tone_count,
        )

    def evaluate(self, emission_times_seconds: np.ndarray) -> np.ndarray:
        times = np.asarray(emission_times_seconds, dtype=np.float64)
        out = np.zeros(times.shape, dtype=np.float64)
        for chunk_start in range(0, times.size, 16_384):
            chunk = times[chunk_start : chunk_start + 16_384]
            phase = 2.0 * np.pi * np.outer(chunk, self.frequencies_hz) + self.phases_rad
            out[chunk_start : chunk_start + 16_384] = np.sin(phase) @ self.amplitudes
        return out


def node_pose(node_id: str, position: Sequence[float]) -> NodePose:
    return NodePose(node_id=node_id, position_site_m=tuple(float(v) for v in position), orientation=None)


def propagation_for_waypoints(
    waypoints: Sequence[tuple[float, Sequence[float]]], *, speed_of_sound_mps: float | None = None
) -> SourcePropagationModel:
    """Waypoints are ``(seconds after T0, site position)`` at emission time."""
    positions = [
        TimedSitePosition(T0_NS + int(round(seconds * NANOSECONDS_PER_SECOND)), tuple(float(v) for v in position))
        for seconds, position in waypoints
    ]
    track = SourcePositionTrack.from_timed_site_positions(positions, reference_time_ns=T0_NS)
    config = SourcePropagationConfig() if speed_of_sound_mps is None else SourcePropagationConfig(speed_of_sound_mps)
    return SourcePropagationModel(track, config)


def receiver_signal(
    source: BandLimitedSource,
    propagation: SourcePropagationModel,
    receiver_position: Sequence[float],
    *,
    start_time_ns: int,
    sample_count: int,
) -> np.ndarray:
    """What a receiver captures on its packet timeline, sample 0 at ``start_time_ns``."""
    capture_seconds = (start_time_ns - propagation.reference_time_ns) / NANOSECONDS_PER_SECOND + (
        np.arange(sample_count) / SAMPLE_RATE_HZ
    )
    return source.evaluate(propagation.emission_times(capture_seconds, receiver_position))


def mono_stem(node_id: str, samples: np.ndarray, start_time_ns: int, source_id: str = "bird-1") -> ExtractedStem:
    return ExtractedStem(
        source_id=source_id,
        track_id=None,
        node_id=node_id,
        samples=np.asarray(samples, dtype=np.float32),
        sample_rate_hz=SAMPLE_RATE_HZ,
        start_time_ns=start_time_ns,
        covariance_tier=CovarianceTier.TARGET_SILENT_FRAMES,
        nulled_source_ids=(),
        dropped_nulls=(),
    )


def full_coverage(node_id: str, start_ns: int = T0_NS - 10 * NANOSECONDS_PER_SECOND, end_ns: int = T0_NS + 100 * NANOSECONDS_PER_SECOND) -> NodeCoverage:
    return NodeCoverage(node_id, ((start_ns, end_ns),))


def cross_correlation_lag_samples(reference: np.ndarray, test: np.ndarray, max_lag: int = 64) -> tuple[float, float]:
    """Lag (samples, parabolic sub-sample) of ``test`` relative to ``reference`` and the normalised peak."""
    reference = np.asarray(reference, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    size = 1 << int(np.ceil(np.log2(reference.size + test.size)))
    spectrum = np.fft.rfft(test, size) * np.conj(np.fft.rfft(reference, size))
    correlation = np.fft.irfft(spectrum, size)
    lags = np.concatenate((np.arange(0, max_lag + 1), np.arange(-max_lag, 0)))
    values = correlation[lags % size]
    best = int(np.argmax(values))
    lag = float(lags[best])
    left, right = values[(best - 1) % values.size], values[(best + 1) % values.size]
    denominator = left - 2.0 * values[best] + right
    if denominator != 0.0:
        lag += 0.5 * (left - right) / denominator
    peak = values[best] / (np.linalg.norm(reference) * np.linalg.norm(test) + 1e-300)
    return lag, float(peak)


def residual_snr_db(reference: np.ndarray, test: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=np.float64)
    error = np.asarray(test, dtype=np.float64) - reference
    return float(10.0 * np.log10(np.sum(reference**2) / max(np.sum(error**2), 1e-300)))
