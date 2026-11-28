"""Emission-time alignment of multi-node bearings for a moving source.

Each node's cone points to where the source was when it *emitted* the sound that
node heard: ``emission = arrival - range / c``. At km spacing the nodes hear
emissions seconds apart, and a 15 m/s drone moves tens of metres in that time, so
the raw rays do not meet at one point. Bearings are therefore aligned to one
reference emission time (the first observation's, i.e. the cone being upgraded):

1. A first intersection uses every ray widened by the motion the source could
   make over the *bound* on its emission-time offset (arrival offset plus the
   pair's ``baseline / c``), which is all that is known before any range is.
2. Its position gives each node's range, hence its emission time.
3. Cones whose emission times spread wider than the motion model is trusted to
   bridge are rejected (``stale``). A closer spread is kept: for a stationary bird
   repeat calls cross at the right point, and for a moving source step 4 accounts
   for the motion.
4. A second intersection shifts each ray by ``v · (e_ref − eᵢ)`` when the source
   velocity is known (from an existing track; exact for constant velocity) and
   widens it by ``speed_std · |e_ref − eᵢ|`` for the motion it does not model.

Only ray origins, lateral position stds and event times change, so the closed-form
intersection in ``multi_node_bearing_fusion.fuse_bearings`` (Rust-parity tested)
is reused unchanged.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from minimappr.core.bearing_fusion_timing import (
    NANOSECONDS_PER_SECOND,
    BearingFusionTimingConfig,
    effective_sound_speed_mps,
    propagation_delay_bound_seconds,
)
from minimappr.core.multi_node_bearing_fusion import (
    BearingFusionResult,
    BearingObservation,
    fuse_bearings,
)

REJECTION_EMISSION_TIMES_DISAGREE = "stale"


def _widened(observation: BearingObservation, motion_std_m: float) -> BearingObservation:
    """Add a range-independent lateral std (source motion) in quadrature."""

    combined_std_m = math.hypot(float(observation.position_std_m), max(motion_std_m, 0.0))
    return replace(observation, position_std_m=combined_std_m)


def _speed_std_for_widening_mps(
    source_velocity_m_per_s: np.ndarray | None, config: BearingFusionTimingConfig
) -> float:
    # Before ranges are known a known velocity cannot be applied as a shift, so
    # its magnitude widens the first pass like any other unmodelled motion.
    speed_std_mps = max(float(config.assumed_source_speed_std_mps), 0.0)
    if source_velocity_m_per_s is not None:
        speed_std_mps = max(speed_std_mps, float(np.linalg.norm(source_velocity_m_per_s)))
    return speed_std_mps


def emission_time_ns(observation: BearingObservation, position_m: np.ndarray, sound_speed_mps: float) -> int:
    """Back-propagated emission time of the sound this node heard from ``position_m``."""

    range_m = float(np.linalg.norm(np.asarray(position_m, dtype=np.float64) - observation.origin_m))
    return int(observation.event_time_ns - round(range_m / sound_speed_mps * NANOSECONDS_PER_SECOND))


def fuse_bearings_emission_aligned(
    observations: list[BearingObservation],
    *,
    timing_config: BearingFusionTimingConfig,
    sound_speed_mps: float | None = None,
    source_velocity_m_per_s: np.ndarray | None = None,
    window_seconds: float = 1.5,
    **fuse_gate_kwargs: float,
) -> BearingFusionResult | str:
    """Triangulate with bearings aligned to the first observation's emission time.

    ``observations[0]`` is the reference cone (the one the caller will upgrade).
    ``fuse_gate_kwargs`` are the remaining ``fuse_bearings`` gates
    (``min_separation_deg``, ``max_condition``, ``max_range_m``, ``max_miss_sigma``,
    ``min_lateral_std_m``). Returns a :class:`BearingFusionResult` carrying
    ``reference_emission_time_ns`` or a ``fuse_bearings`` rejection reason.
    """

    if not observations:
        return "insufficient_nodes"
    speed_of_sound_mps = effective_sound_speed_mps(sound_speed_mps, timing_config)
    corroboration_window_s = window_seconds + max(timing_config.propagation_margin_seconds, 0.0)
    speed_std_mps = _speed_std_for_widening_mps(source_velocity_m_per_s, timing_config)
    reference = observations[0]

    first_pass_observations = []
    for observation in observations:
        emission_offset_bound_s = abs(observation.event_time_ns - reference.event_time_ns) / NANOSECONDS_PER_SECOND
        emission_offset_bound_s += propagation_delay_bound_seconds(
            observation.origin_m, reference.origin_m, sound_speed_mps=speed_of_sound_mps, config=timing_config
        )
        first_pass_observations.append(_widened(observation, speed_std_mps * emission_offset_bound_s))
    first_pass = fuse_bearings(
        first_pass_observations,
        sound_speed_mps=speed_of_sound_mps,
        window_seconds=corroboration_window_s,
        **fuse_gate_kwargs,
    )
    if not isinstance(first_pass, BearingFusionResult):
        return first_pass

    contributors = set(first_pass.contributor_node_ids)
    contributing = [obs for obs in observations if obs.node_id in contributors]
    motion_speed_std_mps = max(float(timing_config.assumed_source_speed_std_mps), 0.0)
    fused = first_pass
    # Fixed-point refinement: emission times depend on the position, which depends on
    # the alignment. |v| << c, so it contracts fast; a few passes reach sub-metre.
    for _ in range(max(int(timing_config.emission_alignment_iterations), 1)):
        reference_emission_ns = emission_time_ns(reference, fused.position_m, speed_of_sound_mps)
        emission_times_ns = [
            _emission_time_with_motion_ns(
                observation,
                reference_position_m=fused.position_m,
                reference_emission_ns=reference_emission_ns,
                source_velocity_m_per_s=source_velocity_m_per_s,
                sound_speed_mps=speed_of_sound_mps,
                timing_config=timing_config,
            )
            for observation in contributing
        ]
        spread_s = (max(emission_times_ns) - min(emission_times_ns)) / NANOSECONDS_PER_SECOND
        if spread_s > timing_config.maximum_emission_spread_seconds:
            return REJECTION_EMISSION_TIMES_DISAGREE
        aligned_observations = []
        for observation, observation_emission_ns in zip(contributing, emission_times_ns):
            offset_s = (reference_emission_ns - observation_emission_ns) / NANOSECONDS_PER_SECOND
            shift_m = _velocity_shift_m(source_velocity_m_per_s, offset_s, timing_config)
            aligned = replace(
                observation,
                origin_m=np.asarray(observation.origin_m, dtype=np.float64) + shift_m,
                event_time_ns=observation_emission_ns,
            )
            aligned_observations.append(_widened(aligned, motion_speed_std_mps * abs(offset_s)))
        refined = fuse_bearings(
            aligned_observations,
            sound_speed_mps=speed_of_sound_mps,
            window_seconds=corroboration_window_s,
            **fuse_gate_kwargs,
        )
        if not isinstance(refined, BearingFusionResult):
            return refined
        fused = refined
    fused.reference_emission_time_ns = emission_time_ns(reference, fused.position_m, speed_of_sound_mps)
    return fused


def _velocity_shift_m(
    source_velocity_m_per_s: np.ndarray | None, offset_s: float, timing_config: BearingFusionTimingConfig
) -> np.ndarray:
    """Source displacement from an emission to the reference emission (zero if untracked)."""

    if source_velocity_m_per_s is None:
        return np.zeros(3, dtype=np.float64)
    extrapolation_s = float(
        np.clip(
            offset_s,
            -timing_config.maximum_velocity_extrapolation_seconds,
            timing_config.maximum_velocity_extrapolation_seconds,
        )
    )
    return np.asarray(source_velocity_m_per_s, dtype=np.float64) * extrapolation_s


def _emission_time_with_motion_ns(
    observation: BearingObservation,
    *,
    reference_position_m: np.ndarray,
    reference_emission_ns: int,
    source_velocity_m_per_s: np.ndarray | None,
    sound_speed_mps: float,
    timing_config: BearingFusionTimingConfig,
) -> int:
    """Emission time of the sound this node heard, the source moving at ``v`` (or still)."""

    emission_ns = emission_time_ns(observation, reference_position_m, sound_speed_mps)
    if source_velocity_m_per_s is None:
        return emission_ns
    for _ in range(max(int(timing_config.emission_alignment_iterations), 1)):
        offset_s = (emission_ns - reference_emission_ns) / NANOSECONDS_PER_SECOND
        position_at_emission_m = reference_position_m - _velocity_shift_m(source_velocity_m_per_s, -offset_s, timing_config)
        emission_ns = emission_time_ns(observation, position_at_emission_m, sound_speed_mps)
    return emission_ns
