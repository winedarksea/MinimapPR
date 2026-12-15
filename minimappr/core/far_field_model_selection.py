"""Compact-array near-field collapse guard for Cartesian TDOA solves.

Why this exists: with a compact array (one 5 cm tetrahedral node) the TDOA
residual surface has a spurious near-field basin within a few apertures of the
array. Four mics give only three independent TDOAs, which a 3-D point always
fits exactly, so a point a few centimetres out "explains" measurement noise as
wavefront curvature. `solve_cartesian_tdoa` reported that point as
RANGE_REFINED with range observability ~1.0: every single-node fix collapsed
onto its node, and the beamformer then steered at a point 3 cm away (Field Mode
W2 root cause, see docs/field_mode_progress/onset_srp.md). Even a 400 m source
with ideal TDOAs collapsed to 6 cm.

The guard acts on every RANGE_REFINED solve of a compact array, wherever it
landed: the near-field point is replaced by the best plane-wave projection
unless it beats that projection by more than the timing noise floor
(`CURVATURE_EVIDENCE_NOISE_MULTIPLIER` interpolated sample periods, RMS). That
test is the range-observability question itself, so no distance cutoff is
needed: a genuine near-field source (e.g. 0.27 m from a 5 cm array) leaves a
plane-wave misfit far above the noise and keeps its fix, while a point that
only beats the plane wave by noise is a collapse at any distance. Multi-node
layouts keep the legacy answer.

History: the guard used to act only within 4 apertures of the centroid (~20 cm
for a 5 cm tetra). Collapses also settle just outside that (4-6 apertures);
one landed at 0.216 m from a 0.0525 m tetra (4.1 apertures) and was published
as a RANGE_REFINED fix with a ~0.2 m covariance for a source 100 m away (E5
range matrix, `100m-single_tetra-*`, after R4's onset trigger left most of the
80 ms solve window before the burst). Without a cutoff, a lone tetra 1-3 m from
a source reports a bearing, which is what its aperture can honestly observe
(the E5 oracle's verdict for that cell too).

Noise floor: one interpolated sample period (~5 us at 48 kHz x4) is the
quantisation step, not the timing noise. Live 5 cm GCC-PHAT jitter is 10-50 us,
so near-field points with 13-21 us residuals beat the plane wave "by more than
the noise" and kept RANGE_REFINED. Callers pass the measured-jitter floor
(`localization_curvature_evidence_timing_floor_seconds`) through
`curvature_evidence_timing_noise_std_seconds`. A fix within
`minimum_near_field_range_apertures` of the centroid (capped at
COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M) is replaced regardless:
an exactly determined solve (3 mics in 2D, 4 in 3D) always has a zero-residual
point near the array, which no residual comparison can tell from curvature.
The defaults below are the live Settings defaults; the Rust port (minimappr-core
`tdoa_solver/far_field_model_selection.rs`) carries the same constants and
inputs (parity gate: `tests/test_tdoa_solver_cross_language_parity.py`).
"""

from __future__ import annotations

import math
import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

EPSILON = 1.0e-12
# A near-field point must beat the plane wave by this many timing-noise std
# (RMS) to be believed.
CURVATURE_EVIDENCE_NOISE_MULTIPLIER = 1.0
# Only arrays at most this wide are guarded. Wider (multi-node) layouts can
# observe range, and when their near and far fits tie it is because the TDOAs
# are inconsistent (e.g. cycle-skipped cross-node pairs on a pure tone); those
# keep the legacy answer and its low confidence. 0.5 m covers tetra nodes and
# stereo phones with margin.
COMPACT_ARRAY_MAX_APERTURE_M = 0.5
# Ceiling on the k-aperture minimum range, so a wide compact array (up to the
# 0.5 m above, where 3 apertures = 1.5 m) can still fix sources 0.5 m out; the
# release target is localization from 1 m. Rust mirror of the same name.
COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M = 0.5
# Settings `localization_curvature_evidence_timing_floor_seconds` default: the
# measured live GCC-PHAT jitter floor (0 = legacy one-sample floor).
DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS = 20.0e-6
# Settings `localization_compact_array_minimum_near_field_range_apertures`
# default (0 = off).
DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES = 3.0


@dataclass(frozen=True, slots=True)
class FarFieldAlternative:
    position_m: np.ndarray
    residual_rms_seconds: float


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0


def _unit(vector: np.ndarray | None) -> np.ndarray | None:
    if vector is None:
        return None
    norm = float(np.linalg.norm(vector))
    return np.asarray(vector, dtype=np.float64) / norm if norm > EPSILON else None


def sensor_array_aperture_m(sensor_positions: dict[str, np.ndarray], sensor_ids: list[str]) -> float:
    """Largest sensor-to-sensor distance: the baseline curvature is measured over."""
    return max(
        (
            float(np.linalg.norm(np.asarray(sensor_positions[a]) - np.asarray(sensor_positions[b])))
            for a, b in itertools.combinations(sensor_ids, 2)
        ),
        default=0.0,
    )


@dataclass(frozen=True, slots=True)
class CompactArrayGuardSettings:
    """The guard's two operator knobs (Settings
    ``localization_curvature_evidence_timing_floor_seconds`` and
    ``localization_compact_array_minimum_near_field_range_apertures``), bundled
    so callers thread one value from config to the solver. Rust mirror:
    ``far_field_model_selection::CompactArrayGuardSettings``."""

    curvature_evidence_timing_floor_seconds: float = DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
    minimum_near_field_range_apertures: float = DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES

    @classmethod
    def from_config(cls, config) -> CompactArrayGuardSettings:
        """From a ``Settings`` or ``LocalizationConfig`` (same key names)."""
        return cls(
            curvature_evidence_timing_floor_seconds=config.localization_curvature_evidence_timing_floor_seconds,
            minimum_near_field_range_apertures=config.localization_compact_array_minimum_near_field_range_apertures,
        )


def curvature_evidence_timing_noise_std_seconds(
    sample_time_std_seconds: float, timing_floor_seconds: float
) -> float:
    """Timing noise the curvature evidence must beat: the measured GCC jitter
    floor, never less than the interpolated sample quantisation. A NaN operand
    is ignored, matching Rust ``f64::max`` (builtin ``max`` is order-dependent
    on NaN)."""
    sample_s, floor_s = float(sample_time_std_seconds), float(timing_floor_seconds)
    if math.isnan(sample_s):
        return floor_s
    if math.isnan(floor_s):
        return sample_s
    return max(sample_s, floor_s)


def far_field_alternative_if_curvature_unsupported(
    *,
    centroid_m: np.ndarray,
    near_field_position_m: np.ndarray,
    plane_wave_direction: np.ndarray | None,
    residual_function: Callable[[np.ndarray], np.ndarray],
    near_field_residual_rms_seconds: float,
    timing_noise_std_seconds: float,
    far_field_radius_m: float,
    array_aperture_m: float,
    minimum_near_field_range_apertures: float = DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
) -> FarFieldAlternative | None:
    """Return a plane-wave projection when a compact-array solve has collapsed.

    None means keep the near-field solution: the array is not compact, or its
    curvature evidence beats the noise and it lies at least
    ``minimum_near_field_range_apertures`` apertures from the centroid.
    """
    # Negated `<=` so a NaN aperture keeps the solve, as in the Rust port.
    if not array_aperture_m <= COMPACT_ARRAY_MAX_APERTURE_M:
        return None
    near_offset = np.asarray(near_field_position_m, dtype=np.float64) - centroid_m
    minimum_near_field_range_m = minimum_near_field_range_apertures * array_aperture_m
    # Conditional, not min(): a NaN threshold stays NaN (never forces), as in Rust.
    if minimum_near_field_range_m > COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M:
        minimum_near_field_range_m = COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M
    inside_minimum_near_field_range = float(np.linalg.norm(near_offset)) < minimum_near_field_range_m
    candidate_directions = [
        direction
        for direction in (_unit(near_offset), _unit(plane_wave_direction))
        if direction is not None
    ]
    best: FarFieldAlternative | None = None
    for direction in candidate_directions:
        # A fixed far-field radius is a plane wave for a compact array; an
        # unbounded radial search can run off to 1e14 m on an asymptotic cost.
        projected_position_m = centroid_m + direction * far_field_radius_m
        residual_rms_s = _rms(residual_function(projected_position_m))
        if not math.isfinite(residual_rms_s):
            continue
        if best is None or residual_rms_s < best.residual_rms_seconds:
            best = FarFieldAlternative(
                position_m=projected_position_m,
                residual_rms_seconds=residual_rms_s,
            )
    if best is None:
        return None
    if inside_minimum_near_field_range:
        return best
    curvature_evidence_s = best.residual_rms_seconds - near_field_residual_rms_seconds
    if curvature_evidence_s > CURVATURE_EVIDENCE_NOISE_MULTIPLIER * timing_noise_std_seconds:
        return None
    return best


# Network curvature guard (plan 2.5, default off). Chi-square (1 dof, 0.999)
# the plane-wave misfit must exceed the near fix's by: one extra parameter
# (range) separates the two models.
NETWORK_CURVATURE_EVIDENCE_CHI_SQUARE = 10.83
# The plane-wave alternative is evaluated this many apertures out: a 50 m
# projection is not a plane wave for a 10 m cluster.
NETWORK_PLANE_WAVE_EVALUATION_APERTURES = 1_000.0


def network_curvature_evidence_chi_square(
    *,
    near_weighted_residual_s: np.ndarray,
    far_weighted_residual_s: np.ndarray,
    pair_weights: np.ndarray,
    pair_node_keys: list[tuple[str, str] | None],
    reference_time_std_s: float,
    timing_floor_s: float,
) -> float:
    """Chi-square by which the near fix beats the plane wave, counting shared errors once.

    Residuals are the solve's weighted ones (``sqrt(w) * r``, ``w`` the pair
    weight relative to ``reference_time_std_s``). Each
    pair's noise is its declared variance plus the GCC jitter floor (the
    weights carry only the peak quality for same-clock pairs). An intra-node
    pair (key ``None``) has independent GCC noise and counts alone; the
    cross-node pairs of one node pair share both nodes' clock and position
    errors, so they count once, as their mean. Counting each of a 4-tetra
    pair's 16 sensor pairs would read one clock offset as 16 dof of curvature.
    """
    weights = np.maximum(np.asarray(pair_weights, dtype=np.float64), 0.0)
    noise_s = np.sqrt(reference_time_std_s**2 + weights * timing_floor_s**2)
    gain = (np.square(far_weighted_residual_s) - np.square(near_weighted_residual_s)) / np.square(noise_s)
    total = 0.0
    grouped: dict[tuple[str, str], list[float]] = {}
    for key, value in zip(pair_node_keys, gain):
        if key is None:
            total += float(value)
        else:
            grouped.setdefault(key, []).append(float(value))
    total += sum(float(np.mean(values)) for values in grouped.values())
    return total


def network_far_field_alternative_if_curvature_unsupported(
    *,
    centroid_m: np.ndarray,
    near_field_position_m: np.ndarray,
    plane_wave_direction: np.ndarray | None,
    weighted_residual_function: Callable[[np.ndarray], np.ndarray],
    pair_weights: np.ndarray,
    pair_node_keys: list[tuple[str, str] | None],
    reference_time_std_s: float,
    timing_floor_s: float,
    array_aperture_m: float,
    placeholder_range_m: float,
) -> FarFieldAlternative | None:
    """Bearing placeholder for a multi-node solve whose range the arrivals do not support.

    Why: a near-field point can fit the declared clock and position errors
    instead of wavefront curvature. Linearised there, the covariance is small
    (an NTP four-tetra cluster stated 4 m std for a fix ~20 m out while the
    source was 100 m / 1 km away). The test is the compact guard's question
    with the network's noise model (``network_curvature_evidence_chi_square``).
    ``None`` keeps the solve; compact arrays are the compact guard's job.
    """
    if not array_aperture_m > COMPACT_ARRAY_MAX_APERTURE_M:
        return None
    if not any(key is not None for key in pair_node_keys):
        return None
    near_offset = np.asarray(near_field_position_m, dtype=np.float64) - centroid_m
    near_residual_s = weighted_residual_function(np.asarray(near_field_position_m, dtype=np.float64))
    evaluation_radius_m = NETWORK_PLANE_WAVE_EVALUATION_APERTURES * array_aperture_m
    best_direction: np.ndarray | None = None
    best_evidence = math.inf
    for direction in (_unit(near_offset), _unit(plane_wave_direction)):
        if direction is None:
            continue
        evidence = network_curvature_evidence_chi_square(
            near_weighted_residual_s=near_residual_s,
            far_weighted_residual_s=weighted_residual_function(centroid_m + direction * evaluation_radius_m),
            pair_weights=pair_weights,
            pair_node_keys=pair_node_keys,
            reference_time_std_s=reference_time_std_s,
            timing_floor_s=timing_floor_s,
        )
        if math.isfinite(evidence) and evidence < best_evidence:
            best_direction, best_evidence = direction, evidence
    if best_direction is None or best_evidence > NETWORK_CURVATURE_EVIDENCE_CHI_SQUARE:
        return None
    position_m = centroid_m + best_direction * max(placeholder_range_m, array_aperture_m)
    return FarFieldAlternative(position_m=position_m, residual_rms_seconds=_rms(weighted_residual_function(position_m)))
