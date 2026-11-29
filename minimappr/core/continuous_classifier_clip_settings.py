"""Settings keys of plan 3E (continuous-source classifier clips, drone-head
short-clip rule): defaults, validation and the sidecar env handoff.

``Settings`` (config.py) declares the fields; this module owns their defaults
and validation (the 0A pattern, ``detector_family_settings.py``). The two
``classifier_continuous_clip_*`` keys are forwarded to the ingest sidecar as
``MINIMAPPR_<KEY_UPPER>`` and parsed in
``minimappr-ingest-sidecar/src/detector_family_config.rs``;
``drone_head_min_winning_frame_count`` overrides the routing member spec in
``routing.apply_settings`` (the classifier helper reads it from its own env).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from minimappr.classifiers.routing_continuous_clip_context import DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT
from minimappr.core.localization_overhaul_config import (
    sidecar_environment_value,
    sidecar_environment_variable_name,
)

# Off until the drone flyby gate passes; needs localization_continuous_source_cadence_enabled.
DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_ENABLED = False
# One 2 s clip per 2 s of cadence per gate: back-to-back clips, a quarter of
# the 0.5 s cadence's solves, so the helper sees one short clip per interval.
DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS = 2.0

CONTINUOUS_CLASSIFIER_CLIP_SIDECAR_SETTING_DEFAULTS: dict[str, object] = {
    "classifier_continuous_clip_enabled": DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_ENABLED,
    "classifier_continuous_clip_min_interval_seconds": DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS,
}
CONTINUOUS_CLASSIFIER_CLIP_SETTING_DEFAULTS: dict[str, object] = {
    **CONTINUOUS_CLASSIFIER_CLIP_SIDECAR_SETTING_DEFAULTS,
    "drone_head_min_winning_frame_count": DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT,
}
CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS: tuple[str, ...] = tuple(CONTINUOUS_CLASSIFIER_CLIP_SETTING_DEFAULTS)
CONTINUOUS_CLASSIFIER_CLIP_SIDECAR_SETTING_KEYS: tuple[str, ...] = tuple(
    CONTINUOUS_CLASSIFIER_CLIP_SIDECAR_SETTING_DEFAULTS
)
# Settings value type per key, for the PATCH allowlist / overrides file.
CONTINUOUS_CLASSIFIER_CLIP_SETTING_TYPES: dict[str, type] = {
    key: type(default) for key, default in CONTINUOUS_CLASSIFIER_CLIP_SETTING_DEFAULTS.items()
}


def sidecar_continuous_classifier_clip_environment(settings) -> dict[str, str]:
    """Env handoff; a partial settings object (test double) takes the defaults."""
    environment: dict[str, str] = {}
    for setting_key, default in CONTINUOUS_CLASSIFIER_CLIP_SIDECAR_SETTING_DEFAULTS.items():
        value = getattr(settings, setting_key, None)
        environment[sidecar_environment_variable_name(setting_key)] = sidecar_environment_value(
            default if value is None else value
        )
    return environment


def continuous_classifier_clip_setting_errors(settings) -> list[str]:
    errors: list[str] = []
    interval = settings.classifier_continuous_clip_min_interval_seconds
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval < 0:
        errors.append("classifier_continuous_clip_min_interval_seconds must be a finite value >= 0")
    count = settings.drone_head_min_winning_frame_count
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        errors.append("drone_head_min_winning_frame_count must be an integer >= 1")
    return errors


def continuous_classifier_clip_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface."""
    return {key: getattr(settings, key) for key in CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS}


def continuous_classifier_clip_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Validate the PATCH-merged view so a persisted override cannot fail the next startup."""
    if not any(key in coerced for key in CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS}
    )
    return continuous_classifier_clip_setting_errors(merged_view)


__all__ = [
    "CONTINUOUS_CLASSIFIER_CLIP_SETTING_DEFAULTS",
    "CONTINUOUS_CLASSIFIER_CLIP_SETTING_KEYS",
    "CONTINUOUS_CLASSIFIER_CLIP_SETTING_TYPES",
    "CONTINUOUS_CLASSIFIER_CLIP_SIDECAR_SETTING_DEFAULTS",
    "CONTINUOUS_CLASSIFIER_CLIP_SIDECAR_SETTING_KEYS",
    "DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_ENABLED",
    "DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS",
    "continuous_classifier_clip_flat_config_entries",
    "continuous_classifier_clip_patch_errors",
    "continuous_classifier_clip_setting_errors",
    "sidecar_continuous_classifier_clip_environment",
]
