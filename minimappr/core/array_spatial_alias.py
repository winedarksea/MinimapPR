"""Direction-dependent spatial-alias (grating-lobe) frequencies of a compact microphone array.

A frame's steered response at direction ``u`` is built from inter-microphone phase
differences ``2 pi f (u . b) / c`` over the baselines ``b``. A second direction ``u'``
reproduces every one of them exactly (a grating lobe, as tall as the true peak) when
``(u - u') . b`` is a whole number of wavelengths for every baseline, i.e. when
``u - u' = (c / f) g`` for a vector ``g`` of the baselines' reciprocal lattice
(``g . b`` integer for all ``b``). Both ``u`` and ``u'`` are unit vectors, so for a given
``u`` the twin exists exactly at ``f_g(u) = c |g|^2 / (2 u . g)`` (``u . g > 0``).

``spatial_alias_onset_frequency_hz(u)`` is the lowest such frequency over the lattice:
below it the direction ``u`` is unique on the sphere; a frame whose whole analysis band
lies at or above it has a grating twin somewhere in that band and its peak cannot be told
from the twin's. For the Sirith 5 cm tetra the lattice minimum is ~4.1 kHz (directions
along a reciprocal vector) rising to ~5.3 kHz between them; the single-baseline rule of
thumb ``c / (2 d_max)`` (~3.3 kHz) is the pair-wise limit and is too pessimistic for the
3D array, which would discard every real 4-6 kHz call.

Planar or linear arrays: the lattice is built in the span of the baselines, so the
out-of-span (mirror) ambiguity is not represented here; it is a geometry property handled
by the ground/height priors, not a frequency limit. Arrays with more baselines than the
span's rank keep only the reciprocal vectors that are integer against every baseline.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

# Tolerance on ``g . b`` being an integer for redundant baselines (lattice arithmetic is exact
# up to float rounding; non-lattice baselines miss integers by order-1 amounts).
_INTEGER_TOLERANCE = 1e-6
# Rank tolerance relative to the longest baseline (degenerate geometry detection).
_RANK_RELATIVE_TOLERANCE = 1e-9


class ArraySpatialAliasModel:
    """Reciprocal-lattice vectors of one array, up to ``max_frequency_hz`` worth of aliasing."""

    def __init__(self, microphone_positions_m: np.ndarray, *, sound_speed_mps: float, max_frequency_hz: float) -> None:
        positions = np.asarray(microphone_positions_m, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 2:
            raise ValueError("microphone positions must be (M >= 2, 3)")
        if not (math.isfinite(sound_speed_mps) and sound_speed_mps > 0.0 and math.isfinite(max_frequency_hz) and max_frequency_hz > 0.0):
            raise ValueError("sound_speed_mps and max_frequency_hz must be finite and > 0")
        self.sound_speed_mps = float(sound_speed_mps)
        self.max_frequency_hz = float(max_frequency_hz)
        baselines = (positions[1:] - positions[0])
        all_baselines = np.array([positions[j] - positions[i] for i, j in itertools.combinations(range(len(positions)), 2)])
        longest = float(np.max(np.linalg.norm(all_baselines, axis=1)))
        if longest <= 0.0:
            raise ValueError("microphone positions coincide")
        basis = _independent_rows(baselines, _RANK_RELATIVE_TOLERANCE * longest)
        # Reciprocal basis within span(basis): rows r_i with r_i . e_j = delta_ij.
        reciprocal = np.linalg.pinv(basis).T
        # A grating twin at f <= max_frequency needs |g| = |u - u'| f / c <= 2 f_max / c, and
        # |k_i| = |g . e_i| <= |g| |e_i| bounds the integer coordinates: the enumeration is complete.
        max_norm = 2.0 * self.max_frequency_hz / self.sound_speed_mps
        bounds = [int(math.floor(max_norm * float(np.linalg.norm(row)))) for row in basis]
        vectors = []
        for coordinates in itertools.product(*(range(-bound, bound + 1) for bound in bounds)):
            if not any(coordinates):
                continue
            vector = np.asarray(coordinates, dtype=np.float64) @ reciprocal
            if np.linalg.norm(vector) > max_norm:
                continue
            projections = all_baselines @ vector
            if np.all(np.abs(projections - np.round(projections)) <= _INTEGER_TOLERANCE * max(1.0, float(np.max(np.abs(projections))))):
                vectors.append(vector)
        self.reciprocal_vectors_per_m = np.array(vectors).reshape(-1, 3)

    @property
    def minimum_alias_frequency_hz(self) -> float:
        """Lowest grating-lobe frequency over all directions (``c |g_min| / 2``); inf if none below the cap."""
        if self.reciprocal_vectors_per_m.size == 0:
            return math.inf
        return 0.5 * self.sound_speed_mps * float(np.min(np.linalg.norm(self.reciprocal_vectors_per_m, axis=1)))

    def spatial_alias_onset_frequency_hz(self, direction: np.ndarray) -> float:
        """Lowest frequency at which ``direction`` has an exact grating twin on the sphere (inf if
        none up to ``max_frequency_hz``)."""
        unit = np.asarray(direction, dtype=np.float64)
        unit = unit / np.linalg.norm(unit)
        if self.reciprocal_vectors_per_m.size == 0:
            return math.inf
        projections = self.reciprocal_vectors_per_m @ unit
        squared_norms = np.sum(self.reciprocal_vectors_per_m ** 2, axis=1)
        positive = projections > 0.0
        if not positive.any():
            return math.inf
        frequencies = self.sound_speed_mps * squared_norms[positive] / (2.0 * projections[positive])
        lowest = float(np.min(frequencies))
        return lowest if lowest <= self.max_frequency_hz else math.inf


def _independent_rows(rows: np.ndarray, tolerance: float) -> np.ndarray:
    """A maximal linearly independent subset of ``rows`` (greedy, in order)."""
    chosen: list[np.ndarray] = []
    for row in rows:
        candidate = np.vstack(chosen + [row])
        if np.linalg.matrix_rank(candidate, tol=tolerance) == len(candidate):
            chosen.append(row)
        if len(chosen) == 3:
            break
    return np.vstack(chosen)
