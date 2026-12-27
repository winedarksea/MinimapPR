"""Bearing methods that learn the noise from the second before a call, as known examples for the noise tests.

They are plane-wave searches over one tetra. ``whitened_with_switch`` looked four times better
than today's correlation in simulated traffic and gained nothing on real noise
(docs/localization_research_review.md, section 2), so a trustworthy noise test must show the second result. Not for production.
"""

from __future__ import annotations

import functools
import itertools
import math

import numpy as np

from minimappr.core.localization_band_policy import tukey_taper

BAND_FLOOR_HZ = 50.0
TAPER_FRACTION = 0.05
PHAT_EXPONENT = 0.7
GRID_STEP_DEG = 7.0
AZIMUTH_POINTS = 72
REFINEMENT_STEPS_DEG = (2.0, 0.6, 0.2)
# Bins this far above the noise count as part of the call.
ACTIVE_POWER_RATIO = 4.0
MINIMUM_ACTIVE_BINS = 3
# With the median bin this many decades above the noise, the switch keeps today's method.
SWITCH_DECADES = 0.5
SWITCHED_LOADING, SWITCHED_BIN_EXPONENT = 0.01, 0.5
PLAIN_LOADING = 0.1
TINY = 1.0e-30


def _unit(azimuth: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    return np.stack((np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)), axis=-1)


@functools.lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    rows = []
    for elevation in np.radians(np.arange(-84.0, 85.0, GRID_STEP_DEG)):
        count = max(6, int(round(AZIMUTH_POINTS * math.cos(elevation))))
        rows.append(_unit(np.arange(count) * 2.0 * np.pi / count, np.full(count, elevation)))
    return np.vstack(rows)


class NoiseCovarianceBearings:
    """Spectra of one event window and of the noise before it; each method returns a unit vector."""

    def __init__(self, window: np.ndarray, history: np.ndarray, positions_m: np.ndarray, sample_rate_hz: int, sound_speed_mps: float) -> None:
        self.offsets_m = positions_m - positions_m.mean(axis=0)
        aperture_m = max(float(np.linalg.norm(a - b)) for a, b in itertools.combinations(positions_m, 2))
        length = window.shape[1]
        frequencies_hz = np.fft.rfftfreq(length, 1.0 / sample_rate_hz)
        self.band = (frequencies_hz >= BAND_FLOOR_HZ) & (frequencies_hz <= sound_speed_mps / (2.0 * aperture_m))
        self.wave_numbers = 2.0 * np.pi * frequencies_hz[self.band] / sound_speed_mps
        taper = tukey_taper(np.ones(length), TAPER_FRACTION)
        spectrum = lambda samples: np.fft.rfft(samples * taper, axis=-1).T[self.band]  # noqa: E731
        self.call = spectrum(window)
        starts = range(0, history.shape[1] - length + 1, length // 2)
        frames = np.stack([spectrum(history[:, start : start + length]) for start in starts])
        # The quieter half of the history, every bin counted against its own median.
        power = np.sum(np.abs(frames) ** 2, axis=2)
        loudness = np.mean(power / np.median(power, axis=0), axis=1)
        frames = frames[np.argsort(loudness)[: max(4, len(frames) // 2)]]
        self.noise = np.einsum("kfm,kfn->fmn", frames, frames.conj()) / len(frames)
        self.power_ratio = np.sum(np.abs(self.call) ** 2, axis=1) / np.maximum(np.einsum("fmm->f", self.noise).real, TINY)

    def _search(self, score) -> np.ndarray:
        best = _grid()[int(np.argmax(score(_grid())))]
        for step_deg in REFINEMENT_STEPS_DEG:
            azimuth, elevation = math.atan2(best[1], best[0]), math.asin(np.clip(best[2], -1.0, 1.0))
            offsets = np.radians(np.arange(-3, 4) * step_deg)
            azimuths, elevations = np.meshgrid(
                azimuth + offsets / max(math.cos(elevation), 0.1), np.clip(elevation + offsets, -np.pi / 2, np.pi / 2)
            )
            candidates = _unit(azimuths.ravel(), elevations.ravel())
            best = candidates[int(np.argmax(score(candidates)))]
        return best

    def _steering(self, directions: np.ndarray) -> np.ndarray:
        return np.exp(1j * self.wave_numbers[None, :, None] * (directions @ self.offsets_m.T)[:, None, :])

    def _pair_search(self, cross: np.ndarray, bin_weight: np.ndarray | float) -> np.ndarray:
        pairs = list(itertools.combinations(range(cross.shape[1]), 2))
        weighted = [cross[:, a, b] / np.maximum(np.abs(cross[:, a, b]), 1.0e-12) ** PHAT_EXPONENT * bin_weight for a, b in pairs]

        def score(directions: np.ndarray) -> np.ndarray:
            steering = self._steering(directions)
            return sum(((steering[:, :, a].conj() * steering[:, :, b]) @ row).real for (a, b), row in zip(pairs, weighted))

        return self._search(score)

    def _call_cross(self) -> np.ndarray:
        return np.einsum("fm,fn->fmn", self.call, self.call.conj())

    def today(self) -> np.ndarray:
        """Steered response of today's weighting, without the noise."""
        return self._pair_search(self._call_cross(), 1.0)

    def noise_subtracted(self) -> np.ndarray:
        """Noise cross-spectrum taken out, bins weighted by signal to noise."""
        excess = np.maximum(self.power_ratio - 1.0, 0.0)
        return self._pair_search(self._call_cross() - self.noise, excess / (1.0 + excess))

    def _whitened(self, loading: float, bins: np.ndarray, bin_exponent: float) -> np.ndarray:
        noise, call = self.noise[bins], self.call[bins]
        channels = noise.shape[1]
        loaded = noise + loading * np.einsum("fmm->f", noise).real[:, None, None] / channels * np.eye(channels)
        inverse = np.linalg.inv(loaded)
        whitened_call = np.einsum("fmn,fn->fm", inverse, call)
        energy = np.maximum(np.einsum("fm,fm->f", call.conj(), whitened_call).real / channels, 1.0e-9)

        def score(directions: np.ndarray) -> np.ndarray:
            steering = self._steering(directions)[:, bins]
            matched = np.abs(np.einsum("dfm,fm->df", steering.conj(), whitened_call)) ** 2
            size = np.einsum("dfm,dfm->df", steering.conj(), np.einsum("fmn,dfn->dfm", inverse, steering)).real
            return (matched / size) @ energy**-bin_exponent

        return self._search(score)

    def whitened(self) -> np.ndarray:
        return self._whitened(PLAIN_LOADING, np.ones(len(self.call), dtype=bool), 0.0)

    def whitened_with_switch(self) -> np.ndarray:
        """Known bad example: whitened only where the call is weak."""
        if np.median(np.log10(self.power_ratio)) > SWITCH_DECADES:
            return self.today()
        active = self.power_ratio > ACTIVE_POWER_RATIO
        if active.sum() < MINIMUM_ACTIVE_BINS:
            active = self.power_ratio >= np.sort(self.power_ratio)[-MINIMUM_ACTIVE_BINS]
        return self._whitened(SWITCHED_LOADING, active, SWITCHED_BIN_EXPONENT)
