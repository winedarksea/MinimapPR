"""Settings keys of the detection health in the fusion status
(``core/detection_progress.py``): defaults, env loading, validation, flat-config
entries, PATCH allowlist and the config projection.

They decide only what the status says, never what is detected. ``Settings``
(config.py) declares the fields; this module owns their defaults (``SettingSpec``
pattern, core/setting_spec.py). Read when ``FusionNode`` is built.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

from minimappr.core.detection_progress import DetectionProgressLimits
from minimappr.core.setting_spec import SettingSpec, settings_values_from_environment

DEFAULT_DETECTION_HEALTH_QUIET_SECONDS = 60.0
# Twice the classifier_stage_timeout_seconds default: work that only runs into that
# timeout is a failure, not a stuck worker.
DEFAULT_DETECTION_HEALTH_STALL_SECONDS = 60.0
# A quiet site with a broken classifier may have one trigger in a few minutes.
DEFAULT_DETECTION_HEALTH_FAILURE_WINDOW_SECONDS = 600.0
# Few enough that a repaired pipeline is soon called healthy.
DEFAULT_DETECTION_HEALTH_FAILURE_WINDOW_MAX_ITEMS = 20
DEFAULT_DETECTION_HEALTH_FAILURE_MIN_ITEMS = 4
DEFAULT_DETECTION_HEALTH_FAILURE_SHARE = 0.6

_NOTE = " Changes only what the status says, not what is detected. Read when the fusion node is built (restart required)."
DETECTION_PROGRESS_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "detection_health_quiet_seconds", float, DEFAULT_DETECTION_HEALTH_QUIET_SECONDS, True,
        "Triggers this long after the last detection, all examined and rejected, read"
        " 'Sounds heard, none recognised'." + _NOTE,
    ),
    SettingSpec(
        "detection_health_stall_seconds", float, DEFAULT_DETECTION_HEALTH_STALL_SECONDS, True,
        "Detection is reported as stopped when every worker of one stage has been on the same item for this long,"
        " or when most items have failed for this long, counted from the start of the first failed one."
        " Keep it longer than classifier_stage_timeout_seconds (30 s): localization and classification that hang"
        " end as failures after that timeout, and detection_health_failure_min_items of them are needed."
        " Expect the report after about this time; with one worker (fusion_worker_count) after"
        " detection_health_failure_min_items x the timeout, 2 min by default; on a quiet site only when"
        " that many sounds have come." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_window_seconds", float, DEFAULT_DETECTION_HEALTH_FAILURE_WINDOW_SECONDS, True,
        "Only items finished within this time count as recent work." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_window_max_items", int, DEFAULT_DETECTION_HEALTH_FAILURE_WINDOW_MAX_ITEMS, True,
        "At most this many of the newest items of a stage count as recent work." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_min_items", int, DEFAULT_DETECTION_HEALTH_FAILURE_MIN_ITEMS, True,
        "With fewer recent items no share of failures is judged." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_share", float, DEFAULT_DETECTION_HEALTH_FAILURE_SHARE, True,
        "Share of a stage's recent items that must have failed (0-1)." + _NOTE,
    ),
)
DETECTION_PROGRESS_SETTING_KEYS: tuple[str, ...] = tuple(spec.key for spec in DETECTION_PROGRESS_SETTING_SPECS)
DETECTION_PROGRESS_PATCH_ALLOWLIST: dict[str, type] = {
    spec.key: spec.patch_coercion_type for spec in DETECTION_PROGRESS_SETTING_SPECS if spec.patchable
}


def detection_progress_settings_from_env() -> dict[str, Any]:
    return settings_values_from_environment(DETECTION_PROGRESS_SETTING_SPECS)


def detection_progress_limits_from_settings(settings) -> DetectionProgressLimits:
    return DetectionProgressLimits(
        quiet_seconds=float(settings.detection_health_quiet_seconds),
        stall_seconds=float(settings.detection_health_stall_seconds),
        failure_window_seconds=float(settings.detection_health_failure_window_seconds),
        failure_window_max_items=int(settings.detection_health_failure_window_max_items),
        failure_min_items=int(settings.detection_health_failure_min_items),
        failure_share=float(settings.detection_health_failure_share),
    )


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def detection_progress_setting_errors(values) -> list[str]:
    """Errors on *values* (Settings or a merged PATCH view)."""
    errors: list[str] = []
    for key in (
        "detection_health_quiet_seconds",
        "detection_health_stall_seconds",
        "detection_health_failure_window_seconds",
    ):
        value = getattr(values, key)
        if not (_is_finite_number(value) and value > 0.0):
            errors.append(f"{key} must be a finite value > 0")
    min_items, max_items = values.detection_health_failure_min_items, values.detection_health_failure_window_max_items
    if not all(isinstance(count, int) and not isinstance(count, bool) for count in (min_items, max_items)):
        errors.append("detection_health_failure_min_items and _window_max_items must be integers")
    elif not 1 <= min_items <= max_items:
        errors.append(
            "detection_health_failure_min_items must be >= 1 and <= detection_health_failure_window_max_items"
        )
    share = values.detection_health_failure_share
    if not (_is_finite_number(share) and 0.0 < share <= 1.0):
        errors.append("detection_health_failure_share must be in (0, 1]")
    return errors


def detection_progress_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface."""
    return {key: getattr(settings, key) for key in DETECTION_PROGRESS_SETTING_KEYS}


def detection_progress_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Validate the PATCH-merged view so a persisted override cannot fail the next startup."""
    if not any(key in coerced for key in DETECTION_PROGRESS_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in DETECTION_PROGRESS_SETTING_KEYS}
    )
    return detection_progress_setting_errors(merged_view)
