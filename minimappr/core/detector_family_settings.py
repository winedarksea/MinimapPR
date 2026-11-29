"""Settings keys added by the use-case plan contracts (0A): defaults,
validation, the flat-config entries and the sidecar env handoff.

``Settings`` (config.py) declares the fields; this module owns their default
values and validation so config.py carries no new operational constants.
Every key is forwarded to the ingest sidecar as ``MINIMAPPR_<KEY_UPPER>``
(dicts as JSON); the Rust side parses the same names in
``minimappr-ingest-sidecar/src/detector_family_config.rs``. Every default
leaves today's behaviour unchanged.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from minimappr.classifiers.score_pooling_mode import DEFAULT_CLASSIFIER_SCORE_POOLING, ClassifierScorePooling
from minimappr.core.detector_family_config import (
    DetectorFamilyEnables,
    DetectorFamilyPolicyError,
    DetectorFamilyPolicySet,
    resolve_detector_family_policies,
)
from minimappr.core.localization_overhaul_config import (
    sidecar_environment_value,
    sidecar_environment_variable_name,
)

DEFAULT_LOCALIZATION_IMPULSE_FAMILY_ENABLED = False
DEFAULT_LOCALIZATION_SUSTAINED_NARROWBAND_FAMILY_ENABLED = False
DEFAULT_LOCALIZATION_CONTINUOUS_SOURCE_CADENCE_ENABLED = False
# Per-event short classifier clips (plan 1E); off = the survey render only.
DEFAULT_CLASSIFIER_EVENT_CLIP_ENABLED = False
# One BirdNET segment; a family policy's classifier_clip_seconds wins.
DEFAULT_CLASSIFIER_EVENT_CLIP_SECONDS = 3.0
# Onsets lead the trigger frame; keep the attack in the clip.
DEFAULT_CLASSIFIER_EVENT_CLIP_PRE_ONSET_SECONDS = 0.5
# Bounds helper load in a dense chorus (one clip per gate per half second).
DEFAULT_CLASSIFIER_EVENT_CLIP_MIN_INTERVAL_SECONDS = 0.5
# Event solves a buffer remembers for covering renders (plan 1E ledger); a
# 30 s render in a chorus covers many events.
DEFAULT_LOCALIZATION_RECENT_EVENT_SOLVE_LEDGER_MAX_ENTRIES = 16


def default_localization_detector_family_policies() -> dict:
    """No overrides: every family runs its built-in policy."""
    return {}


DETECTOR_FAMILY_SETTING_DEFAULTS: dict[str, object] = {
    "localization_detector_family_policies": default_localization_detector_family_policies(),
    "localization_impulse_family_enabled": DEFAULT_LOCALIZATION_IMPULSE_FAMILY_ENABLED,
    "localization_sustained_narrowband_family_enabled": DEFAULT_LOCALIZATION_SUSTAINED_NARROWBAND_FAMILY_ENABLED,
    "localization_continuous_source_cadence_enabled": DEFAULT_LOCALIZATION_CONTINUOUS_SOURCE_CADENCE_ENABLED,
    "classifier_event_clip_enabled": DEFAULT_CLASSIFIER_EVENT_CLIP_ENABLED,
    "classifier_event_clip_seconds": DEFAULT_CLASSIFIER_EVENT_CLIP_SECONDS,
    "classifier_event_clip_pre_onset_seconds": DEFAULT_CLASSIFIER_EVENT_CLIP_PRE_ONSET_SECONDS,
    "classifier_event_clip_min_interval_seconds": DEFAULT_CLASSIFIER_EVENT_CLIP_MIN_INTERVAL_SECONDS,
    "classifier_score_pooling": DEFAULT_CLASSIFIER_SCORE_POOLING.value,
    "localization_recent_event_solve_ledger_max_entries": DEFAULT_LOCALIZATION_RECENT_EVENT_SOLVE_LEDGER_MAX_ENTRIES,
}
# All forwarded to the sidecar; Python ingest reads them too.
DETECTOR_FAMILY_SETTING_KEYS: tuple[str, ...] = tuple(DETECTOR_FAMILY_SETTING_DEFAULTS)


def detector_family_enables_from_settings(settings) -> DetectorFamilyEnables:
    return DetectorFamilyEnables(
        impulse=settings.localization_impulse_family_enabled,
        sustained_narrowband=settings.localization_sustained_narrowband_family_enabled,
        continuous_source=settings.localization_continuous_source_cadence_enabled,
    )


def detector_family_policy_set_from_settings(settings) -> DetectorFamilyPolicySet:
    return resolve_detector_family_policies(
        settings.localization_detector_family_policies, detector_family_enables_from_settings(settings)
    )


def detector_family_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface (dicts copied)."""
    entries: dict[str, object] = {}
    for setting_key in DETECTOR_FAMILY_SETTING_KEYS:
        value = getattr(settings, setting_key)
        entries[setting_key] = dict(value) if isinstance(value, dict) else value
    return entries


def sidecar_detector_family_environment(settings) -> dict[str, str]:
    """Env handoff; a partial settings object (test double) falls back to the defaults."""
    environment: dict[str, str] = {}
    for setting_key, default in DETECTOR_FAMILY_SETTING_DEFAULTS.items():
        value = getattr(settings, setting_key, None)
        if value is None:
            value = default
        environment[sidecar_environment_variable_name(setting_key)] = sidecar_environment_value(value)
    return environment


def _is_finite_at_least(value: object, lower_bound: float, *, inclusive: bool) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    return value >= lower_bound if inclusive else value > lower_bound


def detector_family_patch_errors(coerced: dict[str, object], settings) -> list[str]:
    """Startup validation on the PATCH-merged view, so a persisted override
    can never fail the next startup."""
    if not any(key in coerced for key in DETECTOR_FAMILY_SETTING_KEYS):
        return []
    merged_view = SimpleNamespace(
        **{key: coerced.get(key, getattr(settings, key)) for key in DETECTOR_FAMILY_SETTING_KEYS}
    )
    return detector_family_setting_errors(merged_view)


def detector_family_setting_errors(settings) -> list[str]:
    errors: list[str] = []
    try:
        detector_family_policy_set_from_settings(settings)
    except DetectorFamilyPolicyError as exc:
        errors.append(f"localization_detector_family_policies: {exc}")
    if not _is_finite_at_least(settings.classifier_event_clip_seconds, 0.0, inclusive=False):
        errors.append("classifier_event_clip_seconds must be a finite value > 0")
    pre_onset_seconds = settings.classifier_event_clip_pre_onset_seconds
    if not _is_finite_at_least(pre_onset_seconds, 0.0, inclusive=True):
        errors.append("classifier_event_clip_pre_onset_seconds must be a finite value >= 0")
    elif _is_finite_at_least(settings.classifier_event_clip_seconds, 0.0, inclusive=False) and (
        pre_onset_seconds >= settings.classifier_event_clip_seconds
    ):
        errors.append("classifier_event_clip_pre_onset_seconds must be < classifier_event_clip_seconds")
    if not _is_finite_at_least(settings.classifier_event_clip_min_interval_seconds, 0.0, inclusive=True):
        errors.append("classifier_event_clip_min_interval_seconds must be a finite value >= 0")
    allowed_pooling = sorted(pooling.value for pooling in ClassifierScorePooling)
    if settings.classifier_score_pooling not in allowed_pooling:
        errors.append(f"classifier_score_pooling must be one of {allowed_pooling}")
    if settings.localization_recent_event_solve_ledger_max_entries < 1:
        errors.append("localization_recent_event_solve_ledger_max_entries must be >= 1")
    return errors


def python_direct_score_pooling_request(settings):
    """The pooling scope Python direct ingest classifies under (plan 1D), or
    ``None`` (today's default request) unless event clips or onset attribution
    are on. Python-direct classification products are broadband solves; rows
    are always requested so attribution can bind labels by time (plan 1F)."""
    from minimappr.classifiers.score_pooling import ClassifierScorePoolingRequest
    from minimappr.core.detector_family_config import DetectorFamily

    if not (settings.classifier_event_clip_enabled or settings.onset_attribution_enabled):
        return None
    pooling = (
        detector_family_policy_set_from_settings(settings)
        .policy(DetectorFamily.BROADBAND)
        .effective_classifier_score_pooling(ClassifierScorePooling(settings.classifier_score_pooling))
    )
    return ClassifierScorePoolingRequest(pooling=pooling, include_segment_rows=True)
