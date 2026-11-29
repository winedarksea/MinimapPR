"""Settings keys of use-case plan Wave 4 (front-end fidelity): defaults,
validation, the flat-config entries and the sidecar env handoff.

``Settings`` (config.py) declares the fields; this module owns their defaults
and validation (the 0A / 3E pattern). Every key defaults off until its gate
passes. ``localization_timeline_rate_fit_enabled`` (4F) is a localization
overhaul key and lives in ``localization_overhaul_config.py`` instead.

- ``classifier_render_f32le_enabled`` / ``raw_audio_frame_pcm24le_enabled`` (4E):
  sidecar render / raw-frame encodings (``server_sample_encoding_sidecar_environment.py``).
- ``localization_clock_measured_residual_uncertainty_enabled`` (4G): Python only;
  adds the measured timeline residual to ``pair_timing_uncertainty.py``.
- ``shared_sound_speed_enabled`` (4J): one sound-speed model in both languages.
- ``reported_position_fix_enabled`` / ``position_fix_gps_uere_m`` (4I): use the
  MMB3 0x0080 section as the reported node position, sigma =
  max(h_acc, HDOP x UERE). Forwarded so the sidecar's geometry config can read them.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from minimappr.core.localization_overhaul_config import (
    sidecar_environment_value,
    sidecar_environment_variable_name,
)
from minimappr.core.server_sample_encoding_sidecar_environment import (
    server_sample_encoding_sidecar_environment,
)

DEFAULT_CLASSIFIER_RENDER_F32LE_ENABLED = False
DEFAULT_RAW_AUDIO_FRAME_PCM24LE_ENABLED = False
DEFAULT_LOCALIZATION_CLOCK_MEASURED_RESIDUAL_UNCERTAINTY_ENABLED = False
DEFAULT_SHARED_SOUND_SPEED_ENABLED = False
DEFAULT_REPORTED_POSITION_FIX_ENABLED = False
# User-equivalent range error of a consumer GPS (m, 1 sigma); HDOP x UERE is
# the horizontal sigma when the receiver states no accuracy of its own.
DEFAULT_POSITION_FIX_GPS_UERE_M = 5.0

# Forwarded by server_sample_encoding_sidecar_environment (4E's own module).
_SAMPLE_ENCODING_SIDECAR_SETTING_DEFAULTS: dict[str, object] = {
    "classifier_render_f32le_enabled": DEFAULT_CLASSIFIER_RENDER_F32LE_ENABLED,
    "raw_audio_frame_pcm24le_enabled": DEFAULT_RAW_AUDIO_FRAME_PCM24LE_ENABLED,
}
# Forwarded here as MINIMAPPR_<KEY_UPPER>.
_GENERIC_SIDECAR_SETTING_DEFAULTS: dict[str, object] = {
    "shared_sound_speed_enabled": DEFAULT_SHARED_SOUND_SPEED_ENABLED,
    "reported_position_fix_enabled": DEFAULT_REPORTED_POSITION_FIX_ENABLED,
    "position_fix_gps_uere_m": DEFAULT_POSITION_FIX_GPS_UERE_M,
}
_PYTHON_ONLY_SETTING_DEFAULTS: dict[str, object] = {
    "localization_clock_measured_residual_uncertainty_enabled": (
        DEFAULT_LOCALIZATION_CLOCK_MEASURED_RESIDUAL_UNCERTAINTY_ENABLED
    ),
}

FRONT_END_FIDELITY_SETTING_DEFAULTS: dict[str, object] = {
    **_SAMPLE_ENCODING_SIDECAR_SETTING_DEFAULTS,
    **_GENERIC_SIDECAR_SETTING_DEFAULTS,
    **_PYTHON_ONLY_SETTING_DEFAULTS,
}
FRONT_END_FIDELITY_SETTING_KEYS: tuple[str, ...] = tuple(FRONT_END_FIDELITY_SETTING_DEFAULTS)
# Read by the sidecar at spawn: a PATCH reports restart_required.
FRONT_END_FIDELITY_SIDECAR_SETTING_KEYS: tuple[str, ...] = (
    *_SAMPLE_ENCODING_SIDECAR_SETTING_DEFAULTS,
    *_GENERIC_SIDECAR_SETTING_DEFAULTS,
)
FRONT_END_FIDELITY_SETTING_TYPES: dict[str, type] = {
    key: type(default) for key, default in FRONT_END_FIDELITY_SETTING_DEFAULTS.items()
}


def sidecar_front_end_fidelity_environment(settings) -> dict[str, str]:
    """Env handoff; a partial settings object (test double) takes the defaults."""
    environment = server_sample_encoding_sidecar_environment(settings)
    for setting_key, default in _GENERIC_SIDECAR_SETTING_DEFAULTS.items():
        value = getattr(settings, setting_key, None)
        environment[sidecar_environment_variable_name(setting_key)] = sidecar_environment_value(
            default if value is None else value
        )
    return environment


def front_end_fidelity_setting_errors(settings) -> list[str]:
    errors: list[str] = []
    uere_m = settings.position_fix_gps_uere_m
    if isinstance(uere_m, bool) or not isinstance(uere_m, (int, float)) or not math.isfinite(uere_m) or uere_m <= 0:
        errors.append("position_fix_gps_uere_m must be a finite value > 0")
    return errors


def front_end_fidelity_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface."""
    return {key: getattr(settings, key) for key in FRONT_END_FIDELITY_SETTING_KEYS}


def front_end_fidelity_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Validate the PATCH-merged view so a persisted override cannot fail the next startup."""
    if not any(key in coerced for key in FRONT_END_FIDELITY_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in FRONT_END_FIDELITY_SETTING_KEYS}
    )
    return front_end_fidelity_setting_errors(merged_view)


__all__ = [
    "DEFAULT_CLASSIFIER_RENDER_F32LE_ENABLED",
    "DEFAULT_LOCALIZATION_CLOCK_MEASURED_RESIDUAL_UNCERTAINTY_ENABLED",
    "DEFAULT_POSITION_FIX_GPS_UERE_M",
    "DEFAULT_RAW_AUDIO_FRAME_PCM24LE_ENABLED",
    "DEFAULT_REPORTED_POSITION_FIX_ENABLED",
    "DEFAULT_SHARED_SOUND_SPEED_ENABLED",
    "FRONT_END_FIDELITY_SETTING_DEFAULTS",
    "FRONT_END_FIDELITY_SETTING_KEYS",
    "FRONT_END_FIDELITY_SETTING_TYPES",
    "FRONT_END_FIDELITY_SIDECAR_SETTING_KEYS",
    "front_end_fidelity_flat_config_entries",
    "front_end_fidelity_patch_errors",
    "front_end_fidelity_setting_errors",
    "sidecar_front_end_fidelity_environment",
]
