"""Settings keys of the per-channel solve participation gate
(``core/localization_sensor_participation.py``): defaults, env loading,
validation, flat-config entries, PATCH allowlist and the config projection.

``Settings`` (config.py) declares the fields; this module owns their defaults
(``SettingSpec`` pattern, core/setting_spec.py) so config.py carries no new
operational constants. Python ingest only: the sidecar has no per-sensor
selection. All are read when ``FusionNode`` is built (restart required).
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

from minimappr.core.localization_sensor_participation import SensorParticipationConfig
from minimappr.core.setting_spec import SettingSpec, settings_values_from_environment

# On: the gate only adds channels the legacy array-wide bar dropped, so it
# cannot newly block an event (live tetra 2026-12-07: weak apex mic).
DEFAULT_LOCALIZATION_SENSOR_OWN_FLOOR_GATE_ENABLED = True
# A noise-only channel's loudest 20 ms block over its lower-envelope floor sits
# ~1-2 dB (steady self-noise); 6 dB clears that with margin and stays under the
# relative trigger's 8 dB, so a channel of an event that triggered on its floor
# is not dropped by a stricter bar here.
DEFAULT_LOCALIZATION_SENSOR_EVENT_SNR_DB = 6.0
# Block the event level is read on: the typical ingest frame, so the block and
# the frame RMS the floor follows share one noise variance.
DEFAULT_LOCALIZATION_SENSOR_EVENT_BLOCK_SECONDS = 0.02
# Slower than the relative trigger's 20 s rise: a sustained source takes longer
# to lift a channel's floor into itself (the legacy bar still keeps it after).
DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_RISE_SECONDS = 30.0
DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_FALL_SECONDS = 0.5
DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_WARMUP_SECONDS = 2.0
# Digital-silence level (-100 dBFS), as trigger_noise_floor_minimum_rms.
DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_MINIMUM_RMS = 1e-5
# Raw decoded |sample| at or above this fraction of full scale counts as clipped
# (PCM16 positive full scale is 32767/32768).
DEFAULT_LOCALIZATION_SENSOR_CLIPPING_FULL_SCALE_FRACTION = 0.999
# A frame with at least this fraction of clipped samples marks the channel clipped.
DEFAULT_LOCALIZATION_SENSOR_CLIPPING_SAMPLE_FRACTION = 0.01

_RESTART_NOTE = " Read when the fusion node is built (restart required)."
SENSOR_PARTICIPATION_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "localization_sensor_own_floor_gate_enabled", bool, DEFAULT_LOCALIZATION_SENSOR_OWN_FLOOR_GATE_ENABLED, True,
        "Also keep a solve channel that stands over its own noise floor (a consistently quiet but live mic);"
        " off = the array-wide trigger_rms x multiplier bar only." + _RESTART_NOTE,
    ),
    SettingSpec(
        "localization_sensor_event_snr_db", float, DEFAULT_LOCALIZATION_SENSOR_EVENT_SNR_DB, True,
        "Loudest short block over the channel's own floor (dB) that keeps it in the solve." + _RESTART_NOTE,
    ),
    SettingSpec(
        "localization_sensor_event_block_seconds", float, DEFAULT_LOCALIZATION_SENSOR_EVENT_BLOCK_SECONDS, True,
        "Block length the channel's event level is read on." + _RESTART_NOTE,
    ),
    SettingSpec(
        "localization_sensor_noise_floor_rise_seconds", float, DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_RISE_SECONDS,
        True, "Per-channel floor rise time constant." + _RESTART_NOTE,
    ),
    SettingSpec(
        "localization_sensor_noise_floor_fall_seconds", float, DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_FALL_SECONDS,
        True, "Per-channel floor fall time constant." + _RESTART_NOTE,
    ),
    SettingSpec(
        "localization_sensor_noise_floor_warmup_seconds", float,
        DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_WARMUP_SECONDS, True,
        "Audio a channel's floor needs before it may admit the channel." + _RESTART_NOTE,
    ),
    SettingSpec(
        "localization_sensor_noise_floor_minimum_rms", float,
        DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_MINIMUM_RMS, True,
        "Digital-silence level: quieter frames never move the floor." + _RESTART_NOTE,
    ),
    SettingSpec(
        "localization_sensor_clipping_full_scale_fraction", float,
        DEFAULT_LOCALIZATION_SENSOR_CLIPPING_FULL_SCALE_FRACTION, True,
        "Raw |sample| fraction of full scale counted as clipped." + _RESTART_NOTE,
    ),
    SettingSpec(
        "localization_sensor_clipping_sample_fraction", float,
        DEFAULT_LOCALIZATION_SENSOR_CLIPPING_SAMPLE_FRACTION, True,
        "Clipped-sample fraction that marks a frame clipped; a channel clipping while a node sibling is not"
        " leaves the solve." + _RESTART_NOTE,
    ),
)
SENSOR_PARTICIPATION_SETTING_KEYS: tuple[str, ...] = tuple(spec.key for spec in SENSOR_PARTICIPATION_SETTING_SPECS)
SENSOR_PARTICIPATION_PATCH_ALLOWLIST: dict[str, type] = {
    spec.key: spec.patch_coercion_type for spec in SENSOR_PARTICIPATION_SETTING_SPECS if spec.patchable
}


def sensor_participation_settings_from_env() -> dict[str, Any]:
    return settings_values_from_environment(SENSOR_PARTICIPATION_SETTING_SPECS)


def sensor_participation_config_from_settings(settings) -> SensorParticipationConfig:
    return SensorParticipationConfig(
        own_floor_gate_enabled=bool(settings.localization_sensor_own_floor_gate_enabled),
        event_snr_db=float(settings.localization_sensor_event_snr_db),
        event_block_seconds=float(settings.localization_sensor_event_block_seconds),
        noise_floor_rise_seconds=float(settings.localization_sensor_noise_floor_rise_seconds),
        noise_floor_fall_seconds=float(settings.localization_sensor_noise_floor_fall_seconds),
        noise_floor_warmup_seconds=float(settings.localization_sensor_noise_floor_warmup_seconds),
        noise_floor_minimum_rms=float(settings.localization_sensor_noise_floor_minimum_rms),
        clipping_full_scale_fraction=float(settings.localization_sensor_clipping_full_scale_fraction),
        clipping_sample_fraction=float(settings.localization_sensor_clipping_sample_fraction),
    )


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def sensor_participation_setting_errors(values) -> list[str]:
    """Errors on *values* (Settings or a merged PATCH view)."""
    errors: list[str] = []
    for key in (
        "localization_sensor_event_block_seconds",
        "localization_sensor_noise_floor_rise_seconds",
        "localization_sensor_noise_floor_fall_seconds",
        "localization_sensor_noise_floor_minimum_rms",
    ):
        value = getattr(values, key)
        if not (_is_finite_number(value) and value > 0.0):
            errors.append(f"{key} must be a finite value > 0")
    for key in ("localization_sensor_event_snr_db", "localization_sensor_noise_floor_warmup_seconds"):
        value = getattr(values, key)
        if not (_is_finite_number(value) and value >= 0.0):
            errors.append(f"{key} must be a finite value >= 0")
    for key in ("localization_sensor_clipping_full_scale_fraction", "localization_sensor_clipping_sample_fraction"):
        value = getattr(values, key)
        if not (_is_finite_number(value) and 0.0 < value <= 1.0):
            errors.append(f"{key} must be in (0, 1]")
    return errors


def sensor_participation_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface."""
    return {key: getattr(settings, key) for key in SENSOR_PARTICIPATION_SETTING_KEYS}


def sensor_participation_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Validate the PATCH-merged view so a persisted override cannot fail the next startup."""
    if not any(key in coerced for key in SENSOR_PARTICIPATION_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in SENSOR_PARTICIPATION_SETTING_KEYS}
    )
    return sensor_participation_setting_errors(merged_view)


__all__ = [
    "DEFAULT_LOCALIZATION_SENSOR_CLIPPING_FULL_SCALE_FRACTION",
    "DEFAULT_LOCALIZATION_SENSOR_CLIPPING_SAMPLE_FRACTION",
    "DEFAULT_LOCALIZATION_SENSOR_EVENT_BLOCK_SECONDS",
    "DEFAULT_LOCALIZATION_SENSOR_EVENT_SNR_DB",
    "DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_FALL_SECONDS",
    "DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_MINIMUM_RMS",
    "DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_RISE_SECONDS",
    "DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_WARMUP_SECONDS",
    "DEFAULT_LOCALIZATION_SENSOR_OWN_FLOOR_GATE_ENABLED",
    "SENSOR_PARTICIPATION_PATCH_ALLOWLIST",
    "SENSOR_PARTICIPATION_SETTING_KEYS",
    "SENSOR_PARTICIPATION_SETTING_SPECS",
    "sensor_participation_config_from_settings",
    "sensor_participation_flat_config_entries",
    "sensor_participation_patch_errors",
    "sensor_participation_setting_errors",
    "sensor_participation_settings_from_env",
]
