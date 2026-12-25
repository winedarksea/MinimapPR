"""How far off a solve's speed of sound may be, for the outlier limit (``tdoa_outlier_refit.py``).

A recent node reading leaves a few degrees and the wind. Without one the solve runs on
``default_temperature_c``, which a season or a night puts tens of degrees off, and a node's
fixed override is a statement too, not a reading. Every long pair then misses by more than
the small error allows, and honest pairs would be left out as wrong.
"""

from __future__ import annotations

from typing import Protocol

from minimappr.core.node_temperature_override import TEMPERATURE_SOURCE_METADATA_KEY, TEMPERATURE_SOURCE_NODE_OVERRIDE
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.interfaces import EnvironmentReading

LIVE_ENVIRONMENT_SOURCE = "live"


class SoundSpeedUncertaintySettings(Protocol):
    localization_sound_speed_uncertainty_fraction: float
    localization_assumed_sound_speed_uncertainty_fraction: float


def solve_sound_speed_uncertainty_fraction(
    conditions: EnvironmentReading,
    settings: SoundSpeedUncertaintySettings,
    *,
    used_sound_speed_mps: float | None = None,
) -> float:
    """``used_sound_speed_mps`` is the sidecar's speed, which arrives without its source:
    it counts as measured when it is the speed of the live reading."""
    measured_fraction = settings.localization_sound_speed_uncertainty_fraction
    assumed_fraction = settings.localization_assumed_sound_speed_uncertainty_fraction
    metadata = conditions.metadata or {}
    if (
        metadata.get("source") != LIVE_ENVIRONMENT_SOURCE
        or metadata.get(TEMPERATURE_SOURCE_METADATA_KEY) == TEMPERATURE_SOURCE_NODE_OVERRIDE
    ):
        return assumed_fraction
    if used_sound_speed_mps is not None:
        measured_mps = speed_of_sound_mps(conditions.temperature_c, conditions.humidity_fraction)
        if abs(used_sound_speed_mps / measured_mps - 1.0) > measured_fraction:
            return assumed_fraction
    return measured_fraction
