"""How much of a scored error the ground truth's own accuracy can explain.

A truth position measured to ``position_std_m`` cannot fail a detection for an
error of that size. Every replay scorer widens its distance limits by the same
allowance and its bearing limits by the angle that allowance subtends. An event
without a stated accuracy gets none.
"""

from __future__ import annotations

import math

from minimappr.calibration.ground_truth_events import GroundTruthEvent

DEFAULT_TRUTH_POSITION_STD_MULTIPLIER = 1.0


def validated_truth_std_multiplier(multiplier: float) -> float:
    if not (math.isfinite(multiplier) and multiplier >= 0.0):
        # NaN or infinity would pass every error, stated accuracy or not.
        raise ValueError(f"truth_position_std_multiplier must be finite and >= 0, not {multiplier}")
    return float(multiplier)


def truth_position_allowance_m(event: GroundTruthEvent, multiplier: float) -> float:
    return multiplier * (event.position_std_m or 0.0)


def truth_bearing_allowance_deg(position_allowance_m: float, truth_range_m: float) -> float:
    """Half-angle the truth's position allowance subtends as seen from the observer."""
    if position_allowance_m <= 0.0:
        return 0.0
    if position_allowance_m >= truth_range_m:
        return 180.0
    return math.degrees(math.asin(position_allowance_m / truth_range_m))
