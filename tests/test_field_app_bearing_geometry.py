"""Couple-bearing truth geometry and error scoring (scripts/field_app)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "field_app"))

from couple_bearing_geometry import (  # noqa: E402
    SIDE_LEFT, SIDE_ON_AXIS, SIDE_RIGHT, score_couple_bearing, speed_of_sound_m_per_s, true_couple_geometry,
)

SPEED_OF_SOUND = speed_of_sound_m_per_s(20.0)
PHONE_A = (0.0, 0.0)
PHONE_B = (1.5, 0.0)
MIDPOINT = (0.75, 0.0)


def speaker_at(cone_angle_deg: float, distance_m: float, side: int = 1) -> tuple[float, float]:
    angle = math.radians(cone_angle_deg) * side
    return MIDPOINT[0] + distance_m * math.cos(angle), MIDPOINT[1] + distance_m * math.sin(angle)


def test_broadside_is_half_pi_with_zero_tdoa():
    truth = true_couple_geometry(PHONE_A, PHONE_B, speaker_at(90.0, 2.5), SPEED_OF_SOUND)
    assert truth.cone_angle_rad == pytest.approx(math.pi / 2)
    assert truth.range_difference_cone_angle_rad == pytest.approx(math.pi / 2)
    assert truth.tdoa_s == pytest.approx(0.0, abs=1e-12)
    assert truth.side == SIDE_LEFT


def test_end_fire_toward_b_is_zero_with_positive_tdoa_and_b_nearer():
    truth = true_couple_geometry(PHONE_A, PHONE_B, speaker_at(0.0, 3.0), SPEED_OF_SOUND)
    assert truth.cone_angle_rad == pytest.approx(0.0)
    assert truth.tdoa_s == pytest.approx(1.5 / SPEED_OF_SOUND)  # arrival A − arrival B = +d/c
    assert truth.nearer == "b"
    assert truth.side == SIDE_ON_AXIS


def test_end_fire_toward_a_is_pi():
    truth = true_couple_geometry(PHONE_A, PHONE_B, speaker_at(180.0, 3.0), SPEED_OF_SOUND)
    assert truth.cone_angle_rad == pytest.approx(math.pi)
    assert truth.nearer == "a"


def test_45_degrees_far_field_matches_range_difference_angle():
    truth = true_couple_geometry(PHONE_A, PHONE_B, speaker_at(45.0, 500.0, side=-1), SPEED_OF_SOUND)
    assert truth.cone_angle_rad == pytest.approx(math.pi / 4)
    assert truth.range_difference_cone_angle_rad == pytest.approx(math.pi / 4, abs=1e-5)
    assert truth.side == SIDE_RIGHT
    assert math.acos(SPEED_OF_SOUND * truth.tdoa_s / truth.baseline_m) == pytest.approx(math.pi / 4, abs=1e-5)


def test_45_degrees_near_field_differs_from_hyperbola_angle():
    # At 1 m from a 1.5 m baseline the hyperbola is far from its asymptote.
    truth = true_couple_geometry(PHONE_A, PHONE_B, speaker_at(45.0, 1.0), SPEED_OF_SOUND)
    assert truth.cone_angle_rad == pytest.approx(math.pi / 4)
    assert abs(truth.range_difference_cone_angle_rad - math.pi / 4) > math.radians(5.0)


def test_mirror_rays_identify_true_side():
    truth = true_couple_geometry(PHONE_A, PHONE_B, speaker_at(45.0, 3.0, side=-1), SPEED_OF_SOUND)
    error = score_couple_bearing(math.radians(47.0), math.radians(3.0), truth, SPEED_OF_SOUND)
    assert error.cone_angle_error_rad == pytest.approx(math.radians(2.0))
    assert error.within_sigma is True
    assert error.right_ray_error_rad == pytest.approx(math.radians(2.0))
    assert error.left_ray_error_rad == pytest.approx(math.radians(92.0))
    assert error.matched_ray == SIDE_RIGHT == error.true_side


def test_tdoa_nearer_node_and_implied_angle_checks():
    truth = true_couple_geometry(PHONE_A, PHONE_B, speaker_at(0.0, 3.0), SPEED_OF_SOUND)
    reported_tdoa = truth.tdoa_s + 50e-6
    error = score_couple_bearing(
        math.radians(5.0), math.radians(2.0), truth, SPEED_OF_SOUND,
        reported_tdoa_s=reported_tdoa, reported_tdoa_sigma_s=20e-6, reported_baseline_m=1.49, reported_nearer_is_b=False,
    )
    assert error.within_sigma is False  # 5° > 2·2°
    assert error.tdoa_error_s == pytest.approx(50e-6)
    assert error.tdoa_within_sigma is False
    assert error.nearer_node_correct is False
    assert error.baseline_error_m == pytest.approx(-0.01)
    assert error.implied_far_field_angle_rad == pytest.approx(0.0, abs=1e-9)  # c·τ > d clamps to end-fire


def test_degenerate_geometry_raises():
    with pytest.raises(ValueError):
        true_couple_geometry(PHONE_A, PHONE_A, (1.0, 1.0), SPEED_OF_SOUND)
    with pytest.raises(ValueError):
        true_couple_geometry(PHONE_A, PHONE_B, MIDPOINT, SPEED_OF_SOUND)
