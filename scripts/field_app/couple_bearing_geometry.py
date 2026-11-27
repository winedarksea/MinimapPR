"""True couple-bearing geometry from taped positions, and the reported bearing's error.

Conventions (local 2D frame, metres; x = east, y = north, any fixed origin):

- ``tdoa_s`` = arrival time at node A minus arrival time at node B. A source
  toward B's end reaches B first, so τ > 0.
- ``cone_angle_rad`` θ ∈ [0, π] is measured from the A→B axis: θ = 0 is
  end-fire beyond B, π/2 is broadside, π is end-fire beyond A. The phone
  reports θ = acos(c·τ / d), the asymptote of the hyperbola branch the
  source lies on, so the headline truth is the same quantity from taped
  positions: acos((|S−A| − |S−B|) / d). Scoring against anything else would
  charge the phone for a near-field bias it never claimed to remove.
- The midpoint→source direction differs from that by 1–5° at bench range
  (1.5 m baseline, speaker 1.5–2.5 m). It is what a user reading the ray on
  the plot experiences, so it is kept as a secondary truth/error.
- Mirror ambiguity: two mono phones cannot tell which side of the A–B line
  the source is on, so θ draws two rays from the midpoint: the *left* ray
  (axis rotated +θ, counter-clockwise, i.e. left of an observer at A facing
  B) and the *right* ray (axis rotated −θ). Each is scored, and the true
  side says which one was right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SPEED_OF_SOUND_AT_ZERO_C_M_PER_S = 331.3
SPEED_OF_SOUND_SLOPE_M_PER_S_PER_C = 0.606
DEFAULT_TEMPERATURE_C = 20.0
# Speakers within this angle of the axis have no meaningful side.
ON_AXIS_TOLERANCE_RAD = math.radians(0.5)
DEFAULT_SIGMA_MULTIPLE = 2.0
SIDE_LEFT = "left"
SIDE_RIGHT = "right"
SIDE_ON_AXIS = "on_axis"
# Coarse speaker placement relative to the phone line (bench side check).
PLACEMENT_END_FIRE_BEYOND_A = "end_fire_beyond_a"
PLACEMENT_END_FIRE_BEYOND_B = "end_fire_beyond_b"
PLACEMENT_BROADSIDE = "broadside"
PLACEMENT_OBLIQUE = "oblique"
END_FIRE_PLACEMENTS = (PLACEMENT_END_FIRE_BEYOND_A, PLACEMENT_END_FIRE_BEYOND_B)
DEFAULT_PLACEMENT_TOLERANCE_DEG = 15.0

Point = tuple[float, float]


def speed_of_sound_m_per_s(temperature_c: float = DEFAULT_TEMPERATURE_C) -> float:
    return SPEED_OF_SOUND_AT_ZERO_C_M_PER_S + SPEED_OF_SOUND_SLOPE_M_PER_S_PER_C * temperature_c


def wrap_angle_rad(angle_rad: float) -> float:
    """Into (−π, π]."""
    wrapped = math.atan2(math.sin(angle_rad), math.cos(angle_rad))
    return math.pi if wrapped == -math.pi else wrapped


def _clamp_unit(value: float) -> float:
    return max(-1.0, min(1.0, value))


@dataclass(frozen=True)
class TrueCoupleGeometry:
    baseline_m: float
    distance_to_a_m: float
    distance_to_b_m: float
    tdoa_s: float
    cone_angle_rad: float  # acos(Δr / d): what the phone's acos(c·τ / d) estimates
    midpoint_cone_angle_rad: float  # |midpoint→source angle from the axis|
    signed_bearing_from_axis_rad: float
    side: str
    nearer: str  # "a" or "b"


def true_couple_geometry(phone_a: Point, phone_b: Point, speaker: Point, speed_of_sound: float) -> TrueCoupleGeometry:
    axis_x, axis_y = phone_b[0] - phone_a[0], phone_b[1] - phone_a[1]
    baseline_m = math.hypot(axis_x, axis_y)
    if baseline_m == 0.0:
        raise ValueError("phone A and phone B are at the same position")
    midpoint = ((phone_a[0] + phone_b[0]) / 2.0, (phone_a[1] + phone_b[1]) / 2.0)
    to_speaker_x, to_speaker_y = speaker[0] - midpoint[0], speaker[1] - midpoint[1]
    if math.hypot(to_speaker_x, to_speaker_y) == 0.0:
        raise ValueError("speaker is at the baseline midpoint; the bearing is undefined")
    signed_bearing = wrap_angle_rad(math.atan2(to_speaker_y, to_speaker_x) - math.atan2(axis_y, axis_x))
    distance_to_a = math.dist(phone_a, speaker)
    distance_to_b = math.dist(phone_b, speaker)
    range_difference = distance_to_a - distance_to_b
    if abs(signed_bearing) < ON_AXIS_TOLERANCE_RAD or abs(signed_bearing) > math.pi - ON_AXIS_TOLERANCE_RAD:
        side = SIDE_ON_AXIS
    else:
        side = SIDE_LEFT if signed_bearing > 0 else SIDE_RIGHT
    return TrueCoupleGeometry(
        baseline_m=baseline_m,
        distance_to_a_m=distance_to_a,
        distance_to_b_m=distance_to_b,
        tdoa_s=range_difference / speed_of_sound,
        cone_angle_rad=math.acos(_clamp_unit(range_difference / baseline_m)),
        midpoint_cone_angle_rad=abs(signed_bearing),
        signed_bearing_from_axis_rad=signed_bearing,
        side=side,
        nearer="b" if distance_to_b < distance_to_a else "a",
    )


@dataclass(frozen=True)
class CoupleBearingError:
    cone_angle_error_rad: float  # reported − true range-difference cone angle
    midpoint_cone_angle_error_rad: float  # reported − true midpoint direction angle
    within_sigma: bool | None  # of cone_angle_error_rad
    # Mirror rays are drawn from the midpoint, so they are scored against the
    # midpoint direction; the side test only needs the sign of the bearing.
    left_ray_error_rad: float
    right_ray_error_rad: float
    matched_ray: str  # the ray nearer the true direction
    true_side: str
    tdoa_error_s: float | None
    tdoa_within_sigma: bool | None
    implied_far_field_angle_rad: float | None  # acos(c·τ/d) of the reported τ, d
    baseline_error_m: float | None
    nearer_node_correct: bool | None


def score_couple_bearing(
    reported_cone_angle_rad: float,
    reported_cone_sigma_rad: float | None,
    truth: TrueCoupleGeometry,
    speed_of_sound: float,
    reported_tdoa_s: float | None = None,
    reported_tdoa_sigma_s: float | None = None,
    reported_baseline_m: float | None = None,
    reported_nearer_is_b: bool | None = None,
    sigma_multiple: float = DEFAULT_SIGMA_MULTIPLE,
) -> CoupleBearingError:
    cone_error = reported_cone_angle_rad - truth.cone_angle_rad
    left_error = abs(wrap_angle_rad(truth.signed_bearing_from_axis_rad - reported_cone_angle_rad))
    right_error = abs(wrap_angle_rad(truth.signed_bearing_from_axis_rad + reported_cone_angle_rad))
    within_sigma = None if reported_cone_sigma_rad is None else abs(cone_error) <= sigma_multiple * reported_cone_sigma_rad
    tdoa_error = None if reported_tdoa_s is None else reported_tdoa_s - truth.tdoa_s
    tdoa_within_sigma = (
        None if tdoa_error is None or reported_tdoa_sigma_s is None else abs(tdoa_error) <= sigma_multiple * reported_tdoa_sigma_s
    )
    implied_angle = None
    baseline_for_implied = reported_baseline_m if reported_baseline_m else None
    if reported_tdoa_s is not None and baseline_for_implied:
        implied_angle = math.acos(_clamp_unit(speed_of_sound * reported_tdoa_s / baseline_for_implied))
    nearer_correct = None
    if reported_nearer_is_b is not None:
        nearer_correct = reported_nearer_is_b == (truth.nearer == "b")
    return CoupleBearingError(
        cone_angle_error_rad=cone_error,
        midpoint_cone_angle_error_rad=reported_cone_angle_rad - truth.midpoint_cone_angle_rad,
        within_sigma=within_sigma,
        left_ray_error_rad=left_error,
        right_ray_error_rad=right_error,
        matched_ray=SIDE_LEFT if left_error <= right_error else SIDE_RIGHT,
        true_side=truth.side,
        tdoa_error_s=tdoa_error,
        tdoa_within_sigma=tdoa_within_sigma,
        implied_far_field_angle_rad=implied_angle,
        baseline_error_m=None if reported_baseline_m is None else reported_baseline_m - truth.baseline_m,
        nearer_node_correct=nearer_correct,
    )


def classify_speaker_placement(phone_a: Point, phone_b: Point, speaker: Point, tolerance_rad: float) -> str:
    """End-fire when the speaker is within ``tolerance_rad`` of the A–B line
    (seen from the midpoint) and beyond that phone's end; broadside within
    ``tolerance_rad`` of the perpendicular; otherwise oblique."""
    axis_x, axis_y = phone_b[0] - phone_a[0], phone_b[1] - phone_a[1]
    baseline_squared = axis_x * axis_x + axis_y * axis_y
    if baseline_squared == 0.0:
        raise ValueError("phone A and phone B are at the same position")
    midpoint = ((phone_a[0] + phone_b[0]) / 2.0, (phone_a[1] + phone_b[1]) / 2.0)
    to_speaker_x, to_speaker_y = speaker[0] - midpoint[0], speaker[1] - midpoint[1]
    angle_from_axis = abs(wrap_angle_rad(math.atan2(to_speaker_y, to_speaker_x) - math.atan2(axis_y, axis_x)))
    # Position along the line: 0 at A, 1 at B.
    along = ((speaker[0] - phone_a[0]) * axis_x + (speaker[1] - phone_a[1]) * axis_y) / baseline_squared
    if angle_from_axis <= tolerance_rad and along > 1.0:
        return PLACEMENT_END_FIRE_BEYOND_B
    if angle_from_axis >= math.pi - tolerance_rad and along < 0.0:
        return PLACEMENT_END_FIRE_BEYOND_A
    if abs(angle_from_axis - math.pi / 2.0) <= tolerance_rad:
        return PLACEMENT_BROADSIDE
    return PLACEMENT_OBLIQUE
