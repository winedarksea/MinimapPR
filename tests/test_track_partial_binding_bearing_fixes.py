"""Bearing-only and poor-range bearing fixes feed existing tracks (plan row 2F)."""

from __future__ import annotations

import math

import numpy as np

from minimappr.core.bearing_fusion_partial_constraints import (
    BearingFusionPartialConstraintConfig,
    partial_constraints_from_bearing_fusion,
)
from minimappr.core.multi_node_bearing_fusion import BearingFusionResult, BearingObservation, fuse_bearings
from minimappr.core.track_partial_binding import (
    BearingConstraint,
    PartialBindingCandidate,
    PartialBindingConfig,
    choose_track_for_partial_constraints,
    predicted_candidate_position_m,
)
from minimappr.core.track_position_fix_constraint import PositionFixConstraint

SECOND_NS = 1_000_000_000
T0_NS = 500 * SECOND_NS


def _cone(node_id: str, origin, target, *, lateral_std_m: float = 5.0, range_prior_m: float = 300.0):
    origin = np.asarray(origin, dtype=np.float64)
    offset = np.asarray(target, dtype=np.float64) - origin
    return BearingObservation(
        node_id=node_id,
        origin_m=origin,
        direction=offset / np.linalg.norm(offset),
        lateral_std_m=lateral_std_m,
        confidence=0.8,
        event_time_ns=T0_NS,
        range_prior_m=range_prior_m,
        expiry_ns=T0_NS + 10 * SECOND_NS,
    )


def test_position_fix_residual_is_mahalanobis_and_correction_favours_the_tight_axis() -> None:
    # Long along x (range axis, 200 m std), tight along y/z (5 m std).
    fix = PositionFixConstraint(position_m=np.array([1000.0, 0.0, 0.0]), covariance_m2=np.diag([200.0**2, 25.0, 25.0]))
    assert math.isclose(fix.normalized_residual(np.array([1400.0, 0.0, 0.0])), 2.0)
    assert math.isclose(fix.normalized_residual(np.array([1000.0, 10.0, 0.0])), 2.0)
    corrected = fix.corrected_position(np.array([1200.0, 10.0, 0.0]))
    # Fully pulled across the bearing, barely along the poorly known range.
    assert math.isclose(corrected[1], 0.0, abs_tol=1e-9)
    assert 1199.0 < corrected[0] < 1200.0


def test_degenerate_fix_covariance_constrains_nothing() -> None:
    fix = PositionFixConstraint(position_m=np.zeros(3), covariance_m2=np.zeros((3, 3)))
    assert fix.normalized_residual(np.ones(3)) == math.inf
    assert fix.corrected_position(np.ones(3)) is None


def test_moving_track_is_predicted_to_the_emission_time() -> None:
    origin = np.zeros(3)
    candidate = PartialBindingCandidate(
        track_id="drone",
        position_m=np.array([1000.0, 0.0, 50.0]),
        last_seen_ns=T0_NS,
        top_species_labels=["drone"],
        velocity_m_per_s=np.array([0.0, 20.0, 0.0]),
    )
    bearing = BearingConstraint(origin_m=origin, unit_direction=np.array([1.0, 0.0, 0.0]), sigma_rad=0.01)
    config = PartialBindingConfig()
    predicted = predicted_candidate_position_m(
        candidate, timestamp_ns=T0_NS + 5 * SECOND_NS, constraints=[bearing], config=config
    )
    # Tangential motion barely changes the delay: ~5 s of travel.
    assert 99.0 < predicted[1] < 100.5
    stale_velocity = predicted_candidate_position_m(
        candidate,
        timestamp_ns=T0_NS + 60 * SECOND_NS,
        constraints=[bearing],
        config=PartialBindingConfig(maximum_velocity_extrapolation_seconds=10.0, window_seconds=120.0),
    )
    assert stale_velocity[1] <= 200.0 + 1e-6


def test_bearing_only_fix_binds_a_moving_track_that_a_stationary_prediction_misses() -> None:
    """A 25 m/s drone 1 km out, last fixed 8 s ago: its stale position is 11 deg off the
    new bearing (rejected at 3 sigma of 2 deg); the velocity-predicted one matches."""
    origin = np.zeros(3)
    last_position = np.array([1000.0, -200.0, 50.0])
    velocity = np.array([0.0, 25.0, 0.0])
    now_ns = T0_NS + 8 * SECOND_NS
    true_now = last_position + velocity * 8.0
    bearing = BearingConstraint(
        origin_m=origin, unit_direction=true_now / np.linalg.norm(true_now), sigma_rad=math.radians(2.0)
    )
    stationary = PartialBindingCandidate("drone", last_position, T0_NS, ["drone"])
    moving = PartialBindingCandidate("drone", last_position, T0_NS, ["drone"], velocity_m_per_s=velocity)
    config = PartialBindingConfig()
    assert choose_track_for_partial_constraints(
        timestamp_ns=now_ns, detection_top_species_labels=["drone"], constraints=[bearing],
        candidates=[stationary], config=config,
    ) is None
    decision = choose_track_for_partial_constraints(
        timestamp_ns=now_ns, detection_top_species_labels=["drone"], constraints=[bearing],
        candidates=[moving], config=config,
    )
    assert decision is not None and decision.track_id == "drone"
    assert decision.corrected_position_m is not None
    assert bearing.normalized_residual(decision.corrected_position_m) < 1.0


def test_near_parallel_km_pair_becomes_a_bearing_constraint_with_the_cone_sigma() -> None:
    source = np.array([0.0, 3000.0, 30.0])
    reference = _cone("a", [0.0, 0.0, 2.0], source, lateral_std_m=20.0, range_prior_m=300.0)
    other = _cone("b", [40.0, 0.0, 2.0], source, lateral_std_m=20.0, range_prior_m=300.0)
    outcome = fuse_bearings([reference, other], max_range_m=6000.0)
    assert outcome == "near_parallel"
    constraints = partial_constraints_from_bearing_fusion(
        reference_observation=reference,
        contributing_observations=[reference, other],
        fusion_outcome=outcome,
        config=BearingFusionPartialConstraintConfig(),
    )
    assert len(constraints) == 1 and isinstance(constraints[0], BearingConstraint)
    assert math.isclose(math.degrees(constraints[0].sigma_rad), math.degrees(math.atan2(20.0, 300.0)))
    # The constraint binds the existing track on the source and keeps it alive.
    decision = choose_track_for_partial_constraints(
        timestamp_ns=T0_NS,
        detection_top_species_labels=["coyote"],
        constraints=constraints,
        candidates=[PartialBindingCandidate("coyote-1", source + np.array([30.0, 0.0, 0.0]), T0_NS - SECOND_NS, ["coyote"])],
        config=PartialBindingConfig(),
    )
    assert decision is not None and decision.track_id == "coyote-1"


def test_fused_fix_with_poor_range_becomes_a_position_fix_and_a_good_one_stays_a_full_fix() -> None:
    reference = _cone("a", [0.0, 0.0, 2.0], [0.0, 0.0, 0.0] + np.array([0.0, 1.0, 0.0]))
    poor = BearingFusionResult(
        position_m=np.array([0.0, 2000.0, 30.0]),
        covariance_m2=np.diag([20.0**2, 600.0**2, 20.0**2]),
        contributor_node_ids=["a", "b"],
        range_m=2000.0,
        confidence=0.6,
    )
    good = BearingFusionResult(
        position_m=np.array([0.0, 200.0, 30.0]),
        covariance_m2=np.diag([5.0**2, 8.0**2, 5.0**2]),
        contributor_node_ids=["a", "b"],
        range_m=200.0,
        confidence=0.8,
    )
    config = BearingFusionPartialConstraintConfig()
    poor_constraints = partial_constraints_from_bearing_fusion(
        reference_observation=reference, contributing_observations=[reference], fusion_outcome=poor, config=config
    )
    assert len(poor_constraints) == 1 and isinstance(poor_constraints[0], PositionFixConstraint)
    assert partial_constraints_from_bearing_fusion(
        reference_observation=reference, contributing_observations=[reference], fusion_outcome=good, config=config
    ) == []


def test_moving_track_prediction_follows_the_bearing_fusion_flag(monkeypatch) -> None:
    """With multi-node bearing fusion off, partial binding keeps comparing
    against last positions (pre-2F behaviour of tracking_partial_constraint_binding_enabled)."""
    from types import SimpleNamespace

    import minimappr.core.track_field_mode_extensions as extensions_module
    from minimappr.config import Settings

    seen_candidates = []
    monkeypatch.setattr(
        extensions_module,
        "choose_track_for_partial_constraints",
        lambda **kwargs: seen_candidates.extend(kwargs["candidates"]),
    )
    track = SimpleNamespace(
        id="drone", position_m=[1000.0, 0.0, 0.0], last_seen_ns=T0_NS, velocity_mps=[0.0, 25.0, 0.0], status="confirmed"
    )
    for bearing_fusion_enabled in (False, True):
        extensions = extensions_module.FieldModeTrackExtensions(
            Settings(
                tracking_partial_constraint_binding_enabled=True,
                multi_node_bearing_fusion_enabled=bearing_fusion_enabled,
            )
        )
        extensions.track_top_species = lambda track, top_k: ["drone"]
        extensions.choose_partial_binding(timestamp_ns=T0_NS, evidence={"drone": 0.9}, constraints=[], tracks=[track])
    assert seen_candidates[0].velocity_m_per_s is None
    assert np.allclose(seen_candidates[1].velocity_m_per_s, [0.0, 25.0, 0.0])
