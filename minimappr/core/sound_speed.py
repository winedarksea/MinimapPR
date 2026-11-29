"""The one sound-speed model localization uses: ``c = 331.3 + 0.606·T + 0.0124·RH``.

T in °C, RH in percent (callers pass a 0..1 fraction, clamped). Rust mirror:
``minimappr-core/src/sound_speed.rs``; both are tested against
``tests/fixtures/sound_speed_cases.json``.
"""

from __future__ import annotations

SOUND_SPEED_AT_ZERO_CELSIUS_DRY_AIR_MPS = 331.3
SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS = 0.606
SOUND_SPEED_HUMIDITY_SLOPE_MPS_PER_PERCENT = 0.0124
_PERCENT_PER_FRACTION = 100.0

# Same defaults as Settings.default_temperature_c / default_humidity, which the
# sidecar receives as MINIMAPPR_DEFAULT_TEMPERATURE_C / MINIMAPPR_DEFAULT_HUMIDITY.
DEFAULT_AIR_TEMPERATURE_C = 20.0
DEFAULT_HUMIDITY_FRACTION = 0.5

# The sidecar's pre-shared-model no-environment constant and the beamforming /
# render geometry default. Kept as the shared_sound_speed_enabled=False value.
LEGACY_FIXED_SOUND_SPEED_MPS = 343.2

# Struct default of the bearing-fusion / joint-solver configs (both languages).
# Callers always pass a live speed; unchanged so fixtures built on it hold.
LEGACY_ROUND_SOUND_SPEED_MPS = 343.0


def speed_of_sound_mps(temperature_c: float, humidity_fraction: float) -> float:
    """Speed of sound (m/s); humidity clamped because sensors overshoot 100 %."""
    humidity_percent = max(0.0, min(1.0, float(humidity_fraction))) * _PERCENT_PER_FRACTION
    return (
        SOUND_SPEED_AT_ZERO_CELSIUS_DRY_AIR_MPS
        + SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS * float(temperature_c)
        + SOUND_SPEED_HUMIDITY_SLOPE_MPS_PER_PERCENT * humidity_percent
    )


def default_environment_sound_speed_mps() -> float:
    """Model at the shipped default environment (20 °C, 50 % RH = 344.04 m/s)."""
    return speed_of_sound_mps(DEFAULT_AIR_TEMPERATURE_C, DEFAULT_HUMIDITY_FRACTION)


def no_environment_sound_speed_mps(
    *,
    shared_sound_speed_enabled: bool,
    default_temperature_c: float,
    default_humidity_fraction: float,
) -> float:
    """Speed to assume when no environment reading exists (mirrors the Rust helper).

    Python direct ingest already evaluates the model at Settings defaults
    (``LiveEnvironmentProvider`` fallback); this exists so the sidecar launch
    config and its tests can name the same rule.
    """
    if shared_sound_speed_enabled:
        return speed_of_sound_mps(default_temperature_c, default_humidity_fraction)
    return LEGACY_FIXED_SOUND_SPEED_MPS
