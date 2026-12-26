"""Coercion and validation for ``PATCH /api/v1/config``.

The handler applies a patch only when this returns no errors, and the patch is
persisted to the overrides file that the next startup loads. So every check
here runs on the *merged* view (patch over live Settings): a value that would
fail ``Settings`` validation at startup must be rejected now, not at reboot.

Non-finite numbers are rejected for every numeric key. ``json.loads`` accepts
``NaN``/``Infinity`` literals, and one-sided range checks (``value <= 0``) let
NaN and +Infinity straight through into the pipeline.
"""

from __future__ import annotations

import functools
import math
import typing
from types import SimpleNamespace
from typing import Any

from minimappr.api.config_patch_field_rules import config_patch_field_error
from minimappr.api.entity_routes import entity_reporting_patch_errors
from minimappr.classifiers.birdnet_threshold_set import birdnet_cutover_setting_errors
from minimappr.classifiers.birdnet_v3_patch_validation import birdnet_v3_patch_errors
from minimappr.config import Settings, field_mode_tracker_setting_errors
from minimappr.core.continuous_classifier_clip_settings import continuous_classifier_clip_patch_errors
from minimappr.core.detector_family_settings import detector_family_patch_errors
from minimappr.core.faint_continuous_detection_settings import faint_continuous_detection_patch_errors
from minimappr.core.fast_target_tracking_settings import fast_target_tracking_patch_errors
from minimappr.core.front_end_fidelity_settings import front_end_fidelity_patch_errors
from minimappr.core.localization_overhaul_config import (
    LOCALIZATION_OVERHAUL_SETTING_KEYS,
    localization_overhaul_setting_errors,
)
from minimappr.core.recording_objects_settings_registry import recording_objects_patch_errors
from minimappr.core.detection_progress_settings import detection_progress_patch_errors
from minimappr.core.sensor_participation_settings import sensor_participation_patch_errors
from minimappr.core.height_constrained_localization_settings import height_constrained_patch_errors
from minimappr.settings_store import CONFIG_PATCH_ALLOWLIST

# Secrets are redacted to this placeholder in GET /api/v1/config. A PATCH
# carrying it back means "unchanged", never "set the secret to '***'".
REDACTED_SECRET_PLACEHOLDER = "***"
SECRET_CONFIG_KEYS = {"hass_token", "hass_mqtt_password"}

# --- Field Mode W2-tracker ---
FIELD_MODE_TRACKER_KEY_PREFIXES = (
    "tracking_mode_",
    "tracking_perched_",
    "tracking_species_",
    "tracking_partial_",
    "birdnet_two_threshold_",
    "birdnet_localize_to_track_",
)


def is_field_mode_tracker_key(key: str) -> bool:
    return key.startswith(FIELD_MODE_TRACKER_KEY_PREFIXES)


# --- end Field Mode W2-tracker ---

# --- Field Mode W3-birdnet-cutover ---
BIRDNET_CUTOVER_KEYS = frozenset(
    {
        "birdnet_v3_trigger_min_confidence",
        "birdnet_v3_localize_to_track_min_confidence",
        "birdnet_v3_species_display_min_belief",
        "birdnet_v3_label_migration_enabled",
        "birdnet_two_threshold_require_tracker_companions",
        "birdnet_two_threshold_enabled",
        "tracking_mode_by_category",
        "tracking_species_log_odds_enabled",
    }
)
# --- end Field Mode W3-birdnet-cutover ---


class _MergedSettingsView:
    """Patched values over live Settings, for validators that read attributes."""

    def __init__(self, coerced: dict[str, object], settings: Settings) -> None:
        self._coerced = coerced
        self._settings = settings

    def __getattr__(self, key: str) -> Any:
        return self._coerced.get(key, getattr(self._settings, key))


def field_mode_tracker_patch_errors(coerced: dict[str, object], settings: Settings) -> list[str]:
    if not any(is_field_mode_tracker_key(key) for key in coerced):
        return []
    try:
        return field_mode_tracker_setting_errors(_MergedSettingsView(coerced, settings))
    except (TypeError, ValueError) as exc:
        return [f"field mode tracker settings: {exc}"]


def birdnet_cutover_patch_errors(coerced: dict[str, object], settings: Settings) -> list[str]:
    """Per-version thresholds + the two-threshold companion constraint."""
    if not BIRDNET_CUTOVER_KEYS.intersection(coerced):
        return []
    try:
        return birdnet_cutover_setting_errors(_MergedSettingsView(coerced, settings))
    except (TypeError, ValueError) as exc:
        return [f"birdnet cutover settings: {exc}"]


def localization_overhaul_patch_errors(coerced: dict[str, object], settings: Settings) -> list[str]:
    """Same validation Settings applies at startup, on the merged view."""
    if not any(key in coerced for key in LOCALIZATION_OVERHAUL_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in LOCALIZATION_OVERHAUL_SETTING_KEYS}
    )
    return localization_overhaul_setting_errors(merged_view)


def _non_finite_number_path(value: object, path: str) -> str | None:
    """Return the path of the first NaN/Infinity inside ``value``, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        return None if math.isfinite(value) else path
    if isinstance(value, dict):
        for child_key, child in value.items():
            found = _non_finite_number_path(child, f"{path}.{child_key}")
            if found is not None:
                return found
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            found = _non_finite_number_path(child, f"{path}[{index}]")
            if found is not None:
                return found
    return None


@functools.cache
def nullable_config_patch_keys() -> frozenset[str]:
    """Allowlisted keys whose Settings annotation admits ``None``."""
    settings_type_hints = typing.get_type_hints(Settings)
    return frozenset(
        key
        for key in CONFIG_PATCH_ALLOWLIST
        if key in settings_type_hints and type(None) in typing.get_args(settings_type_hints[key])
    )


def _require_json_number(raw: object) -> int | float:
    # bool is an int subclass; ``true`` for a numeric key is a client bug, not 1.
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("must be a number")
    return raw


def _coerce_config_patch_value(key: str, target_type: type, raw: object) -> object:
    if raw is None:
        if key in nullable_config_patch_keys():
            return None
        # str(None) used to store the literal string "None".
        raise ValueError("must not be null")
    if target_type is bool:
        if not isinstance(raw, bool):
            raise ValueError("must be a boolean")
        return raw
    if target_type is float:
        return float(_require_json_number(raw))
    if target_type is int:
        number = _require_json_number(raw)
        if isinstance(number, float):
            # int() truncated 2.7 to 2; an integral float (3.0) is unambiguous.
            if not math.isfinite(number) or not number.is_integer():
                raise ValueError("must be an integer")
            return int(number)
        return number
    if target_type is dict:
        # Mapping-valued keys are validated whole by their own module.
        if not isinstance(raw, dict):
            raise ValueError("must be an object")
        return dict(raw)
    return str(raw)


def _cross_field_errors(coerced: dict[str, object], settings: Settings) -> list[str]:
    errors: list[str] = []
    band_min = float(coerced.get("localization_band_min_hz", settings.localization_band_min_hz))  # type: ignore[arg-type]
    band_max = float(coerced.get("localization_band_max_hz", settings.localization_band_max_hz))  # type: ignore[arg-type]
    if 0.0 < band_max <= band_min:
        errors.append("localization_band_max_hz: must be > localization_band_min_hz when enabled")
    cross_node_band_max = float(
        coerced.get("localization_cross_node_band_max_hz", settings.localization_cross_node_band_max_hz)  # type: ignore[arg-type]
    )
    if 0.0 < cross_node_band_max <= band_min:
        errors.append("localization_cross_node_band_max_hz: must be > localization_band_min_hz when set")

    backoff_initial = float(
        coerced.get(  # type: ignore[arg-type]
            "hass_reconnect_backoff_initial_seconds", settings.hass_reconnect_backoff_initial_seconds
        )
    )
    backoff_max = float(
        coerced.get("hass_reconnect_backoff_max_seconds", settings.hass_reconnect_backoff_max_seconds)  # type: ignore[arg-type]
    )
    if backoff_max < backoff_initial:
        errors.append("hass_reconnect_backoff_max_seconds: must be >= hass_reconnect_backoff_initial_seconds")

    errors.extend(birdnet_v3_patch_errors(coerced, settings))  # Field Mode W1-birdnet-v3
    errors.extend(field_mode_tracker_patch_errors(coerced, settings))  # Field Mode W2-tracker
    errors.extend(birdnet_cutover_patch_errors(coerced, settings))  # Field Mode W3-birdnet-cutover
    errors.extend(entity_reporting_patch_errors(coerced, settings))  # Field Mode W3-entity
    errors.extend(localization_overhaul_patch_errors(coerced, settings))
    errors.extend(recording_objects_patch_errors(coerced, settings))
    errors.extend(detector_family_patch_errors(coerced, settings))
    errors.extend(faint_continuous_detection_patch_errors(coerced, settings))
    errors.extend(fast_target_tracking_patch_errors(coerced, settings))
    errors.extend(continuous_classifier_clip_patch_errors(coerced, settings))
    errors.extend(front_end_fidelity_patch_errors(coerced, settings))
    errors.extend(sensor_participation_patch_errors(coerced, settings))
    errors.extend(detection_progress_patch_errors(coerced, settings))
    errors.extend(height_constrained_patch_errors(coerced, settings))
    hass_enabled = bool(coerced.get("hass_enabled", settings.hass_enabled))
    hass_host = str(coerced.get("hass_mqtt_host", settings.hass_mqtt_host)).strip()
    if hass_enabled and not hass_host:
        errors.append("hass_enabled: requires a non-empty hass_mqtt_host")
    return errors


# Persisted through the overrides file but owned by a dedicated endpoint that
# validates their contents; a raw dict through PATCH /config would skip that.
DEDICATED_ENDPOINT_PERSISTED_KEYS = frozenset({"node_audio_overrides"})


def unknown_config_patch_keys(body: dict[str, object]) -> list[str]:
    return sorted(set(body) - (set(CONFIG_PATCH_ALLOWLIST) - DEDICATED_ENDPOINT_PERSISTED_KEYS))


def validate_config_patch(body: dict[str, object], settings: Settings) -> tuple[dict[str, object], list[str]]:
    """Coerce and validate a PATCH body against the live ``settings``.

    Returns ``(coerced, errors)``. The caller must apply nothing when ``errors``
    is non-empty. Keys must already be allowlisted (``unknown_config_patch_keys``).
    """
    errors: list[str] = []
    coerced: dict[str, object] = {}
    for key, raw in body.items():
        if key in SECRET_CONFIG_KEYS and str(raw) == REDACTED_SECRET_PLACEHOLDER:
            # A UI round-tripping the whole GET block must not overwrite the
            # real secret with its redaction.
            continue
        try:
            value = _coerce_config_patch_value(key, CONFIG_PATCH_ALLOWLIST[key], raw)
        # OverflowError: JSON ``Infinity`` for an int key (int(inf)).
        except (TypeError, ValueError, OverflowError) as exc:
            errors.append(f"{key}: {exc}")
            continue
        if value is None:
            # A nullable key cleared to its "unset" value; range rules do not apply.
            coerced[key] = None
            continue
        non_finite_path = _non_finite_number_path(value, key)
        if non_finite_path is not None:
            errors.append(f"{non_finite_path}: must be a finite number")
            continue
        error, value = config_patch_field_error(key, value)
        if error is not None:
            errors.append(error)
            continue
        coerced[key] = value
    errors.extend(_cross_field_errors(coerced, settings))
    return coerced, errors
