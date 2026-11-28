"""Unit tests for use-case plan 3D: two-point velocity initialisation, the
fast-target association-gate widening and the ``aerial`` label category."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.aerial_track_category import (
    AERIAL_LABEL_CATEGORY,
    process_noise_for_category,
    stale_seconds_for_category,
)
from minimappr.core.taxonomy import RuntimeTaxonomyProvider, label_category_for_name
from minimappr.core.track_associators import NearestNeighborAssociator
from minimappr.core.track_filters import KalmanTrackFilter
from minimappr.core.track_speed_aware_gate import FastTargetAssociationGatePolicy
from minimappr.core.track_velocity_initialisation import (
    TwoPointVelocityInitialisationConfig,
    two_point_kalman_state,
    two_point_state_is_more_informative,
)
from minimappr.core.tracking import TrackManager
from minimappr.interfaces import AssociationContext
from minimappr.models import TrackState

T0 = 1_700_000_000_000_000_000
SECOND = 1_000_000_000
FAST_SPEED_MPS = 25.0
CADENCE_SECONDS = 0.8
FIX_VARIANCE_M2 = 1.0


def _isotropic(variance: float) -> list[list[float]]:
    return [[variance if row == column else 0.0 for column in range(3)] for row in range(3)]


def _track(track_id: str, position, *, last_seen_ns: int, update_count: int, velocity=(0.0, 0.0, 0.0), **extra):
    return TrackState(
        id=track_id,
        first_seen_ns=last_seen_ns,
        last_seen_ns=last_seen_ns,
        position_m=tuple(float(value) for value in position),
        velocity_mps=tuple(float(value) for value in velocity),
        label="unknown",
        label_category=extra.get("label_category", "unknown"),
        confidence=0.5,
        update_count=update_count,
        status="tentative",
        tqi=0.5,
    )


# --- two-point state ---------------------------------------------------------


def test_two_point_state_differences_the_fixes_with_textbook_covariance() -> None:
    first_covariance, second_covariance = np.eye(3) * 2.0, np.eye(3) * 3.0
    dt_seconds, process_noise = 0.5, 1.2
    state = two_point_kalman_state(
        first_position_m=np.array([0.0, 0.0, 10.0]),
        first_covariance_m2=first_covariance,
        second_position_m=np.array([10.0, -5.0, 10.0]),
        second_covariance_m2=second_covariance,
        dt_seconds=dt_seconds,
        process_noise=process_noise,
    )
    assert state is not None
    np.testing.assert_allclose(state.mean, [10.0, -5.0, 10.0, 20.0, -10.0, 0.0])
    np.testing.assert_allclose(state.covariance[:3, :3], second_covariance)
    np.testing.assert_allclose(state.covariance[:3, 3:], second_covariance / dt_seconds)
    expected_velocity_variance = (2.0 + 3.0) / dt_seconds**2 + process_noise * dt_seconds / 3.0
    np.testing.assert_allclose(state.covariance[3:, 3:], np.eye(3) * expected_velocity_variance)
    assert np.all(np.linalg.eigvalsh(state.covariance) > 0.0)


@pytest.mark.parametrize("dt_seconds", [0.0, -0.1, float("nan")])
def test_two_point_state_rejects_a_non_positive_interval(dt_seconds: float) -> None:
    assert (
        two_point_kalman_state(
            first_position_m=np.zeros(3),
            first_covariance_m2=np.eye(3),
            second_position_m=np.ones(3),
            second_covariance_m2=np.eye(3),
            dt_seconds=dt_seconds,
            process_noise=1.0,
        )
        is None
    )


def test_close_fixes_are_less_informative_than_the_zero_velocity_prior() -> None:
    def state_for(dt_seconds: float):
        return two_point_kalman_state(
            first_position_m=np.zeros(3),
            first_covariance_m2=np.eye(3) * 1.5,
            second_position_m=np.ones(3),
            second_covariance_m2=np.eye(3) * 1.5,
            dt_seconds=dt_seconds,
            process_noise=2.0,
        )

    initial_velocity_variance = Settings().kalman_initial_velocity_variance
    assert two_point_state_is_more_informative(state_for(CADENCE_SECONDS), initial_velocity_variance)
    assert not two_point_state_is_more_informative(state_for(0.1), initial_velocity_variance)


# --- Kalman filter -----------------------------------------------------------


def _kalman(*, two_point: bool) -> KalmanTrackFilter:
    settings = Settings()
    return KalmanTrackFilter(
        process_noise=settings.kalman_process_noise,
        measurement_noise=settings.kalman_measurement_noise,
        initial_position_variance=settings.kalman_initial_position_variance,
        initial_velocity_variance=settings.kalman_initial_velocity_variance,
        two_point_velocity_initialization_enabled=two_point,
    )


def _second_fix_velocity(track_filter: KalmanTrackFilter, dt_seconds: float = CADENCE_SECONDS) -> np.ndarray:
    first = _track("trk-1", (0.0, 0.0, 30.0), last_seen_ns=T0, update_count=1)
    first = first.model_copy(update={"position_covariance_m2": _isotropic(2.0)})
    track_filter.initialize_track(first.id, first.position_m)
    updated = track_filter.update(first, (FAST_SPEED_MPS * dt_seconds, 0.0, 30.0), dt_seconds, _isotropic(2.0))
    return np.asarray(updated.velocity_mps)


def test_kalman_second_fix_seeds_the_differenced_velocity_when_enabled() -> None:
    np.testing.assert_allclose(_second_fix_velocity(_kalman(two_point=True)), [FAST_SPEED_MPS, 0.0, 0.0], atol=1e-9)


def test_kalman_second_fix_keeps_the_zero_velocity_update_when_disabled() -> None:
    velocity = _second_fix_velocity(_kalman(two_point=False))
    assert velocity[0] < 0.9 * FAST_SPEED_MPS


def test_kalman_two_point_falls_back_to_the_update_for_near_simultaneous_fixes() -> None:
    enabled = _second_fix_velocity(_kalman(two_point=True), dt_seconds=0.05)
    disabled = _second_fix_velocity(_kalman(two_point=False), dt_seconds=0.05)
    np.testing.assert_allclose(enabled, disabled)


def test_kalman_two_point_applies_only_to_the_second_fix() -> None:
    track_filter = _kalman(two_point=True)
    track = _track("trk-1", (0.0, 0.0, 30.0), last_seen_ns=T0, update_count=1)
    track_filter.initialize_track(track.id, track.position_m)
    track = track_filter.update(track, (20.0, 0.0, 30.0), CADENCE_SECONDS)
    assert not track_filter._states[track.id].awaiting_second_fix
    # A third fix on the line is an ordinary update: velocity stays near 25 m/s.
    track = track_filter.update(track, (40.0, 0.0, 30.0), CADENCE_SECONDS)
    assert track.velocity_mps[0] == pytest.approx(FAST_SPEED_MPS, rel=0.05)


# --- gate widening -----------------------------------------------------------


def test_associator_admits_a_fix_inside_the_widened_radius_only() -> None:
    associator = NearestNeighborAssociator(Settings().association_distance_m)
    tracks = [_track("trk-1", (0.0, 0.0, 30.0), last_seen_ns=T0, update_count=1)]
    fix = (20.0, 0.0, 30.0)
    timestamp_ns = T0 + int(CADENCE_SECONDS * SECOND)
    assert associator.associate(timestamp_ns, fix, tracks, None, AssociationContext()) is None
    widened = AssociationContext(gate_widening_m_by_track_id={"trk-1": 24.0})
    assert associator.associate(timestamp_ns, fix, tracks, None, widened) == "trk-1"
    too_narrow = AssociationContext(gate_widening_m_by_track_id={"trk-1": 10.0})
    assert associator.associate(timestamp_ns, fix, tracks, None, too_narrow) is None


def test_associator_prefers_the_closer_track_on_one_chi2_scale() -> None:
    associator = NearestNeighborAssociator(Settings().association_distance_m)
    near = _track("near", (3.0, 0.0, 0.0), last_seen_ns=T0, update_count=5)
    widened_far = _track("far", (20.0, 0.0, 0.0), last_seen_ns=T0, update_count=1)
    context = AssociationContext(gate_widening_m_by_track_id={"far": 30.0})
    assert associator.associate(T0 + SECOND, (0.0, 0.0, 0.0), [widened_far, near], None, context) == "near"


def _policy(**overrides) -> FastTargetAssociationGatePolicy:
    return FastTargetAssociationGatePolicy.from_tracking_config(Settings(**overrides).tracking_config())


def test_gate_policy_is_inert_with_default_flags() -> None:
    policy = _policy()
    assert not policy.active
    tracks = [_track("trk-1", (0, 0, 0), last_seen_ns=T0, update_count=1)]
    assert policy.widening_by_track_id(tracks, T0 + SECOND, holds_station=lambda track: False) == {}


def test_gate_policy_birth_widening_uses_the_speed_bound_inside_the_pairing_window() -> None:
    policy = _policy(tracking_two_point_velocity_initialization_enabled=True)
    two_point = TwoPointVelocityInitialisationConfig()
    single_fix = _track("trk-1", (0, 0, 0), last_seen_ns=T0, update_count=1)
    widening = policy.widening_m(single_fix, T0 + int(CADENCE_SECONDS * SECOND), holds_station=False)
    assert widening == pytest.approx(two_point.max_birth_speed_mps * CADENCE_SECONDS)
    late_ns = T0 + int((two_point.max_pairing_seconds + 0.5) * SECOND)
    assert policy.widening_m(single_fix, late_ns, holds_station=False) == 0.0
    assert policy.widening_m(single_fix, T0 + SECOND, holds_station=True) == 0.0
    # An established track is widened only by the speed-aware flag.
    established = _track("trk-2", (0, 0, 0), last_seen_ns=T0, update_count=3, velocity=(FAST_SPEED_MPS, 0, 0))
    assert policy.widening_m(established, T0 + SECOND, holds_station=False) == 0.0


def test_gate_policy_speed_aware_widening_scales_with_speed_and_caps_dt() -> None:
    scale = 1.5
    policy = _policy(
        tracking_speed_aware_association_gate_enabled=True, tracking_speed_aware_association_gate_scale=scale
    )
    track = _track("trk-1", (0, 0, 0), last_seen_ns=T0, update_count=3, velocity=(3.0, 4.0, 0.0))
    assert policy.widening_m(track, T0 + 2 * SECOND, holds_station=False) == pytest.approx(scale * 5.0 * 2.0)
    cap_seconds = Settings().kalman_max_coast_process_seconds
    far_future_ns = T0 + int(10 * cap_seconds * SECOND)
    assert policy.widening_m(track, far_future_ns, holds_station=False) == pytest.approx(scale * 5.0 * cap_seconds)


# --- TrackManager ------------------------------------------------------------


async def _fly_line(manager: TrackManager, *, label: str = "unknown", label_category: str = "unknown") -> set[str]:
    track_ids = set()
    for index in range(4):
        timestamp_ns = T0 + int(index * CADENCE_SECONDS * SECOND)
        track = await manager.update(
            timestamp_ns,
            (FAST_SPEED_MPS * CADENCE_SECONDS * index, 0.0, 30.0),
            label,
            0.8,
            label_category=label_category,
            measurement_covariance_m2=_isotropic(FIX_VARIANCE_M2),
        )
        track_ids.add(track.id)
    return track_ids


FLAGS_ON = {
    "tracking_two_point_velocity_initialization_enabled": True,
    "tracking_speed_aware_association_gate_enabled": True,
}


async def test_track_manager_keeps_one_track_for_a_fast_target_with_flags_on() -> None:
    assert len(await _fly_line(TrackManager(Settings(**FLAGS_ON)))) == 1


async def test_track_manager_births_a_track_per_fix_for_a_fast_target_with_flags_off() -> None:
    assert len(await _fly_line(TrackManager(Settings()))) == 4


async def test_perched_tracks_get_no_birth_widening() -> None:
    manager = TrackManager(Settings(**FLAGS_ON))
    assert len(await _fly_line(manager, label="american robin", label_category="wildlife")) == 4


# --- aerial category ---------------------------------------------------------


@pytest.mark.parametrize("label", ["drone", "Drone", "Aircraft engine", "Fixed-wing aircraft, airplane"])
def test_taxonomy_files_drone_and_aircraft_labels_under_aerial_when_enabled(label: str) -> None:
    assert RuntimeTaxonomyProvider(aerial_category_enabled=True).category_for_label(label) == AERIAL_LABEL_CATEGORY
    assert RuntimeTaxonomyProvider().category_for_label(label) == "vehicle"


def test_taxonomy_aerial_flag_leaves_other_labels_and_the_module_default_alone() -> None:
    provider = RuntimeTaxonomyProvider(aerial_category_enabled=True)
    assert provider.category_for_label("truck") == "vehicle"
    assert provider.category_for_label("american robin bird") == "wildlife"
    assert provider.iff_for_category(AERIAL_LABEL_CATEGORY) == "unknown"
    assert label_category_for_name("drone") == "vehicle"


def test_taxonomy_aerial_beats_learned_rows_but_not_operator_configuration() -> None:
    provider = RuntimeTaxonomyProvider(aerial_category_enabled=True)
    provider.merge_labels([{"name": "drone", "category": "vehicle"}])
    assert provider.category_for_label("drone") == AERIAL_LABEL_CATEGORY
    configured = RuntimeTaxonomyProvider(label_to_category={"drone": "security"}, aerial_category_enabled=True)
    assert configured.category_for_label("drone") == "security"


def test_taxonomy_ignores_a_learned_aerial_row_once_the_flag_is_off(tmp_path) -> None:
    provider = RuntimeTaxonomyProvider.from_config_file(tmp_path / "absent.json")
    provider.merge_labels([{"name": "drone", "category": AERIAL_LABEL_CATEGORY}])
    assert provider.category_for_label("drone") == "vehicle"
    enabled = RuntimeTaxonomyProvider.from_config_file(tmp_path / "absent.json", aerial_category_enabled=True)
    assert enabled.category_for_label("drone") == AERIAL_LABEL_CATEGORY


def test_aerial_lifecycle_and_process_noise_follow_the_aerial_keys_only_when_enabled() -> None:
    aerial_values = {"track_stale_seconds_aerial": 12.0, "kalman_process_noise_aerial": 9.0}
    enabled = Settings(tracking_aerial_category_enabled=True, **aerial_values).tracking_config()
    disabled = Settings(**aerial_values).tracking_config()
    assert stale_seconds_for_category(enabled, AERIAL_LABEL_CATEGORY) == 12.0
    assert process_noise_for_category(enabled, AERIAL_LABEL_CATEGORY) == 9.0
    assert stale_seconds_for_category(disabled, AERIAL_LABEL_CATEGORY) == disabled.track_stale_seconds
    assert process_noise_for_category(disabled, AERIAL_LABEL_CATEGORY) == disabled.kalman_process_noise
    assert stale_seconds_for_category(enabled, "vehicle") == enabled.track_stale_seconds_vehicle
    zero_override = Settings(tracking_aerial_category_enabled=True, track_stale_seconds_aerial=0.0).tracking_config()
    assert stale_seconds_for_category(zero_override, AERIAL_LABEL_CATEGORY) == zero_override.track_stale_seconds


async def test_track_manager_applies_aerial_stale_window_and_process_noise() -> None:
    manager = TrackManager(
        Settings(tracking_aerial_category_enabled=True, track_stale_seconds_aerial=12.0, kalman_process_noise_aerial=9.0)
    )
    track = await manager.update(T0, (0.0, 0.0, 30.0), "drone", 0.9, label_category=AERIAL_LABEL_CATEGORY)
    assert manager._lifecycle_ns(AERIAL_LABEL_CATEGORY)[0] == 12 * SECOND
    constant_velocity_filter = getattr(manager._filter, "_constant_velocity_filter", manager._filter)
    assert constant_velocity_filter._states[track.id].process_noise == pytest.approx(9.0)
