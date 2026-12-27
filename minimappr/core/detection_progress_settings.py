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
DEFAULT_DETECTION_HEALTH_FAILURE_RUN_ITEMS = 17
# With fewer a stage that mostly works is reported by chance; with more one that fails at
# 70 % needs more results than are remembered (MAX_REMEMBERED_RESULTS).
MIN_DETECTION_HEALTH_FAILURE_RUN_ITEMS = 5
MAX_DETECTION_HEALTH_FAILURE_RUN_ITEMS = 30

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
        " at start-up the timeout is used instead, with a warning in the log." + _NOTE,
    ),
    SettingSpec(
        "detection_health_failure_run_items", int, DEFAULT_DETECTION_HEALTH_FAILURE_RUN_ITEMS, True,
        "A stage is reported as failing after this many failures in a row, or after a mix of failures and successes"
        " that is as clear. With the default 17: never up to 40 % failures; after about 75 sounds at 70 % and 26 at"
        " 90 %; the report ends after at most 13 successes in a row. This holds however far apart the sounds are, but"
        " never sooner than detection_health_stall_seconds. 5 to 30; below 17 a stage that mostly works may be"
        " reported by chance." + _NOTE,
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
        failures_in_a_row=int(settings.detection_health_failure_run_items),
    )


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def detection_progress_setting_errors(values) -> list[str]:
    """Errors on *values* (Settings or a merged PATCH view)."""
    errors: list[str] = []
    quiet_seconds = values.detection_health_quiet_seconds
    if not (_is_finite_number(quiet_seconds) and quiet_seconds > 0.0):
        errors.append("detection_health_quiet_seconds must be a finite value > 0")
    stall_seconds = values.detection_health_stall_seconds
    if not (_is_finite_number(stall_seconds) and stall_seconds >= 0.0):
        errors.append("detection_health_stall_seconds must be a finite value >= 0")
    run_items = values.detection_health_failure_run_items
    lowest, highest = MIN_DETECTION_HEALTH_FAILURE_RUN_ITEMS, MAX_DETECTION_HEALTH_FAILURE_RUN_ITEMS
    if not (isinstance(run_items, int) and not isinstance(run_items, bool) and lowest <= run_items <= highest):
        errors.append(f"detection_health_failure_run_items must be an integer from {lowest} to {highest}")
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
