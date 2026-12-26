"""Settings keys of the detection health in the fusion status
(``core/detection_progress.py``): defaults, env loading, validation, flat-config
entries, PATCH allowlist and the config projection.

They decide only what the status says, never what is detected. ``Settings``
(config.py) declares the fields; this module owns their defaults (``SettingSpec``
pattern, core/setting_spec.py). Read when ``FusionNode`` is built.
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Any

from minimappr.core.detection_progress import DetectionProgressLimits
from minimappr.core.setting_spec import SettingSpec, settings_values_from_environment

DEFAULT_DETECTION_HEALTH_QUIET_SECONDS = 60.0
# 0: follow classifier_stage_timeout_seconds, so that no value of that one is a contradiction.
DEFAULT_DETECTION_HEALTH_STALL_SECONDS = 0.0
# Work that only runs into the stage timeout is a failure, not a stuck worker.
AUTOMATIC_STALL_STAGE_TIMEOUTS = 2.0
MIN_AUTOMATIC_STALL_SECONDS = 60.0
# At 150 results a stage that fails at 40 % is 5 standard errors below the 60 % at which
# a fault begins, and one that fails at 70 % is 6 above the 45 % at which it ends.
DEFAULT_DETECTION_HEALTH_FAILURE_WINDOW_MAX_ITEMS = 150
# Bounds the memory, and how long an old fault is remembered.
MAX_DETECTION_HEALTH_FAILURE_WINDOW_ITEMS = 2_000
DEFAULT_DETECTION_HEALTH_FAILURE_SHARE = 0.6
DEFAULT_DETECTION_HEALTH_FAILURE_END_SHARE = 0.45
# A stage that fails at 40 % has 15 failures in a row once in 1.5 million sounds.
DEFAULT_DETECTION_HEALTH_FAILURE_RUN_ITEMS = 15
DEFAULT_DETECTION_HEALTH_FAILURE_MIN_ITEMS = 4
DEFAULT_DETECTION_HEALTH_FAILURE_SPARSE_SECONDS = 900.0

logger = logging.getLogger(__name__)

_NOTE = " Changes only what the status says, not what is detected. Read when the fusion node is built (restart required)."
DETECTION_PROGRESS_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "detection_health_quiet_seconds", float, DEFAULT_DETECTION_HEALTH_QUIET_SECONDS, True,
        "Sounds that are examined and rejected this long after the last detection read"
        " 'Sounds heard, none recognised'." + _NOTE,
    ),
    SettingSpec(
        "detection_health_stall_seconds", float, DEFAULT_DETECTION_HEALTH_STALL_SECONDS, True,
        "Detection is reported as stopped when every worker of one stage has been on the same item for this long,"
        " and at the earliest when failures have lasted this long."
        " 0 (default): twice classifier_stage_timeout_seconds, at least 60 s."
        " A value below that timeout is refused, because work that hangs ends as a failure after it;"
        " at start-up the timeout is used instead, with a warning in the log."
        " Expect the report of a pipeline that always fails after about 1 min with a sound every 5 s or less,"
        " 5 to 8 min with one every 30 s (or when each sound runs into a 30 s timeout), and"
        " detection_health_failure_sparse_seconds or a little more on a quiet site." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_window_max_items", int, DEFAULT_DETECTION_HEALTH_FAILURE_WINDOW_MAX_ITEMS, True,
        "The share of failures is taken over at most this many of the last results of a stage, however old they are."
        " At most 2000." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_share", float, DEFAULT_DETECTION_HEALTH_FAILURE_SHARE, True,
        "A stage is reported as mostly failing from this share of failures (0-1); with few results a larger share"
        " is needed. At 70 % expect it after about 40 sounds, or about 130 after a long time without a fault." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_end_share", float, DEFAULT_DETECTION_HEALTH_FAILURE_END_SHARE, True,
        "The report ends below this share of failures. Lower than detection_health_failure_share, so that it does"
        " not come and go." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_run_items", int, DEFAULT_DETECTION_HEALTH_FAILURE_RUN_ITEMS, True,
        "This many failures in a row are a fault whatever came before, and this many successes in a row end it."
        " A fault without any success ends with the first one." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_min_items", int, DEFAULT_DETECTION_HEALTH_FAILURE_MIN_ITEMS, True,
        "This many failures in a row are a fault when they lasted detection_health_failure_sparse_seconds."
        + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_sparse_seconds", float, DEFAULT_DETECTION_HEALTH_FAILURE_SPARSE_SECONDS, True,
        "See detection_health_failure_min_items: for sites with a sound every few minutes." + _NOTE,
    ),
)
DETECTION_PROGRESS_SETTING_KEYS: tuple[str, ...] = tuple(spec.key for spec in DETECTION_PROGRESS_SETTING_SPECS)
DETECTION_PROGRESS_PATCH_ALLOWLIST: dict[str, type] = {
    spec.key: spec.patch_coercion_type for spec in DETECTION_PROGRESS_SETTING_SPECS if spec.patchable
}


def detection_progress_settings_from_env() -> dict[str, Any]:
    return settings_values_from_environment(DETECTION_PROGRESS_SETTING_SPECS)


def _is_stall_below_stage_timeout(values) -> bool:
    return 0.0 < values.detection_health_stall_seconds < values.classifier_stage_timeout_seconds


def _effective_stall_seconds(settings) -> float:
    stage_timeout_seconds = float(settings.classifier_stage_timeout_seconds)
    if settings.detection_health_stall_seconds == 0.0:
        return max(MIN_AUTOMATIC_STALL_SECONDS, AUTOMATIC_STALL_STAGE_TIMEOUTS * stage_timeout_seconds)
    if _is_stall_below_stage_timeout(settings):
        # Not an error: settings that were saved earlier must not keep the server from starting.
        logger.warning(
            "detection_health_stall_seconds (%.1f) is below classifier_stage_timeout_seconds; using that, %.1f",
            settings.detection_health_stall_seconds, stage_timeout_seconds,
        )
        return stage_timeout_seconds
    return float(settings.detection_health_stall_seconds)


def detection_progress_limits_from_settings(settings) -> DetectionProgressLimits:
    return DetectionProgressLimits(
        quiet_seconds=float(settings.detection_health_quiet_seconds),
        stall_seconds=_effective_stall_seconds(settings),
        failure_window_max_items=int(settings.detection_health_failure_window_max_items),
        failure_share=float(settings.detection_health_failure_share),
        failure_end_share=float(settings.detection_health_failure_end_share),
        failure_run_items=int(settings.detection_health_failure_run_items),
        failure_min_items=int(settings.detection_health_failure_min_items),
        failure_sparse_seconds=float(settings.detection_health_failure_sparse_seconds),
    )


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def detection_progress_setting_errors(values) -> list[str]:
    """Errors on *values* (Settings or a merged PATCH view)."""
    errors: list[str] = []
    for key in (
        "detection_health_quiet_seconds",
        "detection_health_failure_sparse_seconds",
    ):
        value = getattr(values, key)
        if not (_is_finite_number(value) and value > 0.0):
            errors.append(f"{key} must be a finite value > 0")
    stall_seconds = values.detection_health_stall_seconds
    if not (_is_finite_number(stall_seconds) and stall_seconds >= 0.0):
        errors.append("detection_health_stall_seconds must be a finite value >= 0")
    item_counts = (
        values.detection_health_failure_min_items,
        values.detection_health_failure_run_items,
        values.detection_health_failure_window_max_items,
    )
    if not all(isinstance(count, int) and not isinstance(count, bool) for count in item_counts):
        errors.append("detection_health_failure_{min,run,window_max}_items must be integers")
    elif not 1 <= item_counts[0] <= item_counts[1] <= item_counts[2] <= MAX_DETECTION_HEALTH_FAILURE_WINDOW_ITEMS:
        errors.append(
            "1 <= detection_health_failure_min_items <= detection_health_failure_run_items <="
            f" detection_health_failure_window_max_items <= {MAX_DETECTION_HEALTH_FAILURE_WINDOW_ITEMS} is required"
        )
    share, end_share = values.detection_health_failure_share, values.detection_health_failure_end_share
    if not (_is_finite_number(share) and _is_finite_number(end_share) and 0.0 < end_share < share <= 1.0):
        errors.append("0 < detection_health_failure_end_share < detection_health_failure_share <= 1 is required")
    return errors


def detection_progress_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface."""
    return {key: getattr(settings, key) for key in DETECTION_PROGRESS_SETTING_KEYS}


def detection_progress_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Validate the PATCH-merged view so a persisted override cannot fail the next startup."""
    stall_keys = ("detection_health_stall_seconds", "classifier_stage_timeout_seconds")
    if not any(key in coerced for key in (*DETECTION_PROGRESS_SETTING_KEYS, *stall_keys)):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in (*DETECTION_PROGRESS_SETTING_KEYS, *stall_keys)}
    )
    errors = detection_progress_setting_errors(merged_view)
    # Only when this change makes it: an old contradiction must not block other settings.
    if not errors and any(key in coerced for key in stall_keys) and _is_stall_below_stage_timeout(merged_view):
        errors.append("detection_health_stall_seconds must be 0 (automatic) or >= classifier_stage_timeout_seconds")
    return errors
