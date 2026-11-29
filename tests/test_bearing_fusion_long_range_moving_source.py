"""Km-spaced nodes and a moving source: propagation-scaled corroboration and
emission-time alignment of multi-node bearings (plan row 2F)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minimappr.core.bearing_emission_alignment import emission_time_ns, fuse_bearings_emission_aligned
from minimappr.core.bearing_fusion_timing import (
    BearingFusionTimingConfig,
    pairwise_corroboration_window_seconds,
    site_corroboration_window_seconds,
)
from minimappr.core.multi_node_bearing_fusion import (
    BearingFusionResult,
    BearingFusionStore,
    BearingObservation,
    fuse_bearings,
)

SOUND_SPEED_MPS = 343.0
SECOND_NS = 1_000_000_000
T0_NS = 1_000 * SECOND_NS
BEARING_SIGMA_DEG = 1.0
PRODUCTION_MAX_RANGE_M = 6000.0
# Km-spaced triangle (1.5 km sides), arrays 2 m up.
NODE_ORIGINS_M = {
    "north-west": np.array([0.0, 0.0, 2.0]),
    "east": np.array([1500.0, 0.0, 2.0]),
    "south": np.array([750.0, -1300.0, 2.0]),
}
# A 25 m/s drone ~1-2 km from every node.
SOURCE_START_M = np.array([700.0, 1400.0, 60.0])
SOURCE_VELOCITY_MPS = np.array([25.0, -6.0, 0.0])


def _source_position_m(time_s: float) -> np.ndarray:
    return SOURCE_START_M + SOURCE_VELOCITY_MPS * time_s


def _emission_time_for_arrival_s(origin_m: np.ndarray, arrival_s: float) -> float:
    """Solve e + |p(e) - origin| / c = arrival by fixed-point iteration (converges: |v| << c)."""
    emission_s = arrival_s
    for _ in range(50):
        emission_s = arrival_s - float(np.linalg.norm(_source_position_m(emission_s) - origin_m)) / SOUND_SPEED_MPS
    return emission_s


def _cone(node_id: str, arrival_s: float, *, bearing_error_deg: float = 0.0) -> BearingObservation:
    origin_m = NODE_ORIGINS_M[node_id]
    emission_s = _emission_time_for_arrival_s(origin_m, arrival_s)
    offset = _source_position_m(emission_s) - origin_m
    range_m = float(np.linalg.norm(offset))
    direction = offset / range_m
    if bearing_error_deg:
        # Rotate about the vertical axis: azimuth error.
        angle = math.radians(bearing_error_deg)
        rotation = np.array(
            [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
        )
        direction = rotation @ direction
    # A single-node cone: bearing-projected to a nominal range, lateral std at that range.
    range_prior_m = 300.0
    return BearingObservation(
        node_id=node_id,
        origin_m=origin_m,
        direction=direction,
        lateral_std_m=range_prior_m * math.radians(BEARING_SIGMA_DEG),
        confidence=0.8,
        event_time_ns=T0_NS + int(round(arrival_s * SECOND_NS)),
        range_prior_m=range_prior_m,
        expiry_ns=T0_NS + int((arrival_s + 4.0) * SECOND_NS),
    )


def _impulse_cones(emission_s: float, node_ids: list[str]) -> list[BearingObservation]:
    """One impulsive call: every node hears the same emission at its own arrival time."""
    cones = []
    for node_id in node_ids:
        range_m = float(np.linalg.norm(_source_position_m(emission_s) - NODE_ORIGINS_M[node_id]))
        cones.append(_cone(node_id, emission_s + range_m / SOUND_SPEED_MPS))
    return cones


def test_pairwise_window_grows_with_baseline_and_site_window_spans_the_widest_pair() -> None:
    config = BearingFusionTimingConfig(propagation_margin_seconds=0.25)
    close = pairwise_corroboration_window_seconds(
        np.zeros(3), np.array([30.0, 0.0, 0.0]), base_window_seconds=1.5, sound_speed_mps=343.0, config=config
    )
    far = pairwise_corroboration_window_seconds(
        np.zeros(3), np.array([1500.0, 0.0, 0.0]), base_window_seconds=1.5, sound_speed_mps=343.0, config=config
    )
    assert close == pytest.approx(1.5 + 30.0 / 343.0 + 0.25)
    assert far == pytest.approx(1.5 + 1500.0 / 343.0 + 0.25)
    site = site_corroboration_window_seconds(
        NODE_ORIGINS_M.values(), base_window_seconds=1.5, sound_speed_mps=343.0, config=config
    )
    widest_baseline_m = max(
        float(np.linalg.norm(a - b)) for a in NODE_ORIGINS_M.values() for b in NODE_ORIGINS_M.values()
    )
    assert site == pytest.approx(1.5 + widest_baseline_m / 343.0 + 0.25)


def test_propagation_window_is_capped_for_a_mis_surveyed_node() -> None:
    config = BearingFusionTimingConfig(maximum_propagation_window_seconds=10.0, propagation_margin_seconds=0.0)
    window = pairwise_corroboration_window_seconds(
        np.zeros(3), np.array([1.0e6, 0.0, 0.0]), base_window_seconds=1.5, sound_speed_mps=343.0, config=config
    )
    assert window == pytest.approx(11.5)


@pytest.mark.asyncio
async def test_km_spaced_nodes_corroborate_one_call_heard_seconds_apart() -> None:
    """The same impulsive call reaches the nodes up to ~4 s apart: a fixed 1.5 s window
    would never pair them; the propagation-scaled window does, and the TTL stretches too."""
    cones = _impulse_cones(0.0, ["north-west", "east", "south"])
    arrival_spread_s = (max(c.event_time_ns for c in cones) - min(c.event_time_ns for c in cones)) / SECOND_NS
    assert arrival_spread_s > 1.5 + 0.25  # the old fixed window could not span it
    store = BearingFusionStore(ttl_seconds=4.0)
    earliest, *later = sorted(cones, key=lambda c: c.event_time_ns)
    for cone in sorted(cones, key=lambda c: c.event_time_ns):
        # Registered when processed: arrival + 0.5 s processing latency; caller TTL 4 s.
        now_ns = cone.event_time_ns + SECOND_NS // 2
        cone.expiry_ns = now_ns + 4 * SECOND_NS
        await store.register(cone, now_ns=now_ns)
    last = later[-1]
    found = await store.corroborators(last, now_ns=last.event_time_ns + SECOND_NS // 2, window_seconds=1.5)
    assert {c.node_id for c in found} == {c.node_id for c in cones} - {last.node_id}


@pytest.mark.asyncio
async def test_far_pair_still_rejects_calls_beyond_the_propagation_bound() -> None:
    store = BearingFusionStore(ttl_seconds=60.0)
    first = _cone("north-west", 0.0)
    first.expiry_ns = first.event_time_ns + 60 * SECOND_NS
    await store.register(first, now_ns=first.event_time_ns)
    baseline_s = 1500.0 / SOUND_SPEED_MPS
    inside = _cone("east", 1.5 + baseline_s + 0.2)
    outside = _cone("east", 1.5 + baseline_s + 0.4)
    assert await store.corroborators(inside, now_ns=inside.event_time_ns, window_seconds=1.5)
    assert not await store.corroborators(outside, now_ns=outside.event_time_ns, window_seconds=1.5)


def _gates() -> dict[str, float]:
    return {"max_range_m": PRODUCTION_MAX_RANGE_M, "min_lateral_std_m": 1.0}


def _position_error_m(result: BearingFusionResult | str, reference: BearingObservation) -> float:
    assert isinstance(result, BearingFusionResult), result
    reference_emission_s = _emission_time_for_arrival_s(
        reference.origin_m, (reference.event_time_ns - T0_NS) / SECOND_NS
    )
    return float(np.linalg.norm(result.position_m - _source_position_m(reference_emission_s)))


def _continuous_source_cones() -> list[BearingObservation]:
    """A drone solved by each node at about the same wall time: each heard a different emission."""
    return [_cone("east", 10.0), _cone("north-west", 10.4), _cone("south", 9.7)]


def test_known_velocity_alignment_recovers_the_reference_emission_position() -> None:
    cones = _continuous_source_cones()
    aligned = fuse_bearings_emission_aligned(
        cones,
        timing_config=BearingFusionTimingConfig(),
        sound_speed_mps=SOUND_SPEED_MPS,
        source_velocity_m_per_s=SOURCE_VELOCITY_MPS,
        window_seconds=1.5,
        **_gates(),
    )
    raw = fuse_bearings(cones, sound_speed_mps=SOUND_SPEED_MPS, window_seconds=1.5, **_gates())
    aligned_error_m = _position_error_m(aligned, cones[0])
    assert aligned_error_m < 1.0  # exact for constant velocity
    assert sorted(aligned.contributor_node_ids) == sorted(c.node_id for c in cones)
    # The unaligned intersection is either rejected or measurably biased.
    if isinstance(raw, BearingFusionResult):
        assert _position_error_m(raw, cones[0]) > 5.0 * max(aligned_error_m, 0.5)
    expected_emission_ns = emission_time_ns(cones[0], aligned.position_m, SOUND_SPEED_MPS)
    assert aligned.reference_emission_time_ns == expected_emission_ns


def test_unknown_velocity_widening_fuses_within_the_reported_covariance() -> None:
    cones = [_cone("east", 10.0, bearing_error_deg=0.6), _cone("north-west", 10.4, bearing_error_deg=-0.8),
             _cone("south", 9.7, bearing_error_deg=0.4)]
    result = fuse_bearings_emission_aligned(
        cones,
        timing_config=BearingFusionTimingConfig(assumed_source_speed_std_mps=25.0),
        sound_speed_mps=SOUND_SPEED_MPS,
        window_seconds=1.5,
        **_gates(),
    )
    assert isinstance(result, BearingFusionResult), result
    reference_emission_s = _emission_time_for_arrival_s(cones[0].origin_m, 10.0)
    error = result.position_m - _source_position_m(reference_emission_s)
    mahalanobis = float(math.sqrt(error @ np.linalg.inv(result.covariance_m2) @ error))
    assert mahalanobis < 3.5
    assert float(np.linalg.norm(error)) < 150.0


def test_impulsive_call_heard_seconds_apart_fuses_at_the_true_position() -> None:
    cones = _impulse_cones(5.0, ["south", "north-west", "east"])
    result = fuse_bearings_emission_aligned(
        cones, timing_config=BearingFusionTimingConfig(), sound_speed_mps=SOUND_SPEED_MPS, window_seconds=1.5,
        **_gates(),
    )
    assert isinstance(result, BearingFusionResult), result
    assert float(np.linalg.norm(result.position_m - _source_position_m(5.0))) < 1.0
    # One emission: the reference emission time is the call time.
    assert abs(result.reference_emission_time_ns - (T0_NS + 5 * SECOND_NS)) < SECOND_NS // 100


def test_calls_seconds_apart_fuse_with_motion_widened_covariance() -> None:
    """Calls 4 s apart: the source moved ~100 m between them. Without a velocity the
    rays are widened by that motion, so the fix is honest (truth inside its covariance)."""
    first = _impulse_cones(0.0, ["east"])[0]
    second = _impulse_cones(4.0, ["north-west"])[0]
    result = fuse_bearings_emission_aligned(
        [first, second],
        timing_config=BearingFusionTimingConfig(assumed_source_speed_std_mps=25.0),
        sound_speed_mps=SOUND_SPEED_MPS,
        window_seconds=6.0,
        **_gates(),
    )
    assert isinstance(result, BearingFusionResult), result
    error = result.position_m - _source_position_m(0.0)
    assert float(math.sqrt(error @ np.linalg.inv(result.covariance_m2) @ error)) < 3.5


def test_emission_spread_beyond_the_motion_model_is_stale() -> None:
    """Calls 12 s apart exceed the longest motion the alignment models: different calls."""
    first = _impulse_cones(0.0, ["east"])[0]
    second = _impulse_cones(12.0, ["north-west"])[0]
    result = fuse_bearings_emission_aligned(
        [first, second],
        timing_config=BearingFusionTimingConfig(assumed_source_speed_std_mps=0.0, maximum_emission_spread_seconds=10.0),
        sound_speed_mps=SOUND_SPEED_MPS,
        source_velocity_m_per_s=SOURCE_VELOCITY_MPS,
        window_seconds=20.0,
        **_gates(),
    )
    assert result == "stale"
