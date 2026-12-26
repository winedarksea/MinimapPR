"""Evidence clips: settings, and the limits each category of clip lives under.

A category is one reason to keep a call's audio (an alert, a coyote candidate). Each has its own
quota per period and its own age limit, so one busy category cannot push out another.
To add one, add an ``EvidenceCategoryPolicy`` to ``evidence_clip_config_from_settings``;
storage, replacement of weaker clips and cleanup need nothing else.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from minimappr.core.coyote_candidate_config import COYOTE_CANDIDATE_CATEGORY, COYOTE_RANDOM_SAMPLE_CATEGORY
from minimappr.core.setting_spec import SettingSpec

ALERT_EVIDENCE_CATEGORY = "alert"

NANOSECONDS_PER_SECOND = 1_000_000_000
BYTES_PER_MEGABYTE = 1_000_000

DEFAULT_ALERT_EVIDENCE_CLIPS_PER_DAY = 500
DEFAULT_ALERT_EVIDENCE_RETENTION_SECONDS = 2_592_000
DEFAULT_EVIDENCE_CLIP_MAX_PENDING = 32
DEFAULT_EVIDENCE_CLIP_MAX_HELD_MEGABYTES = 128.0
# Roomy, because the database usually lives on the same disk and must never run out.
DEFAULT_EVIDENCE_CLIP_MIN_FREE_MEGABYTES = 2_000.0

EVIDENCE_CLIP_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "alert_evidence_clips_per_day", int, DEFAULT_ALERT_EVIDENCE_CLIPS_PER_DAY, True,
        "Alert calls whose audio is kept per day; past it a higher score replaces the lowest. 0 = keep no audio.",
    ),
    SettingSpec(
        "alert_evidence_retention_seconds", int, DEFAULT_ALERT_EVIDENCE_RETENTION_SECONDS, True,
        "Alert audio older than this is deleted (earlier if the alert itself is).",
    ),
    SettingSpec(
        "evidence_clip_max_pending", int, DEFAULT_EVIDENCE_CLIP_MAX_PENDING, True,
        "Clips waiting to be written; further ones are not saved.",
    ),
    SettingSpec(
        "evidence_clip_max_held_megabytes", float, DEFAULT_EVIDENCE_CLIP_MAX_HELD_MEGABYTES, True,
        "Memory for audio of calls the alert rules have not judged, or whose clip is not written yet.",
    ),
    SettingSpec(
        "evidence_clip_min_free_megabytes", float, DEFAULT_EVIDENCE_CLIP_MIN_FREE_MEGABYTES, True,
        "No clip is written when that would leave less free disk space than this. 0 = no limit.",
    ),
)
EVIDENCE_CLIP_SETTING_KEYS: tuple[str, ...] = tuple(spec.key for spec in EVIDENCE_CLIP_SETTING_SPECS)


@dataclass(frozen=True, slots=True)
class EvidenceCategoryPolicy:
    """``max_clips_per_period`` 0 keeps nothing. ``period_start_hour``: local hour the quota day starts."""

    category: str
    max_clips_per_period: int
    max_age_seconds: float
    period_start_hour: int = 0
    # Clips of this category go when no alert links to them any more.
    owned_by_alerts: bool = False
    # Clips closer together in time than this show the same sound: only the best stays.
    min_spacing_seconds: float = 0.0
    # Also takes audio under labels that otherwise save none (``non_event_audio.py``).
    keeps_non_events: bool = False

    def quota_period(self, event_time_ns: int) -> str:
        """The day (its starting date) whose quota an event counts against."""
        local = datetime.fromtimestamp(event_time_ns / NANOSECONDS_PER_SECOND)
        return (local - timedelta(hours=self.period_start_hour)).date().isoformat()


@dataclass(frozen=True, slots=True)
class EvidenceClipConfig:
    clip_dir: Path
    max_pending_clips: int
    max_held_bytes: int
    min_free_disk_bytes: int
    categories: dict[str, EvidenceCategoryPolicy]

    def policy_for(self, category: str) -> EvidenceCategoryPolicy:
        return self.categories[category]


def evidence_clip_config_from_settings(settings) -> EvidenceClipConfig:
    policies = (
        EvidenceCategoryPolicy(
            category=ALERT_EVIDENCE_CATEGORY,
            max_clips_per_period=int(settings.alert_evidence_clips_per_day),
            max_age_seconds=float(settings.alert_evidence_retention_seconds),
            owned_by_alerts=True,
        ),
        *(
            EvidenceCategoryPolicy(
                category=category,
                max_clips_per_period=int(clips_per_night),
                max_age_seconds=float(settings.coyote_candidate_retention_seconds),
                period_start_hour=int(settings.coyote_candidate_day_start_hour),
                **particulars,
            )
            for category, clips_per_night, particulars in (
                (
                    COYOTE_CANDIDATE_CATEGORY,
                    settings.coyote_candidate_clips_per_night,
                    {"min_spacing_seconds": float(settings.coyote_candidate_spacing_seconds)},
                ),
                # It is there to find what the score misses, such as a faint call under wind.
                (COYOTE_RANDOM_SAMPLE_CATEGORY, settings.coyote_random_clips_per_night, {"keeps_non_events": True}),
            )
        ),
    )
    return EvidenceClipConfig(
        clip_dir=Path(settings.evidence_clip_dir),
        max_pending_clips=int(settings.evidence_clip_max_pending),
        max_held_bytes=int(settings.evidence_clip_max_held_megabytes * BYTES_PER_MEGABYTE),
        min_free_disk_bytes=int(settings.evidence_clip_min_free_megabytes * BYTES_PER_MEGABYTE),
        categories={policy.category: policy for policy in policies},
    )


def evidence_clip_setting_errors(values) -> list[str]:
    errors: list[str] = []
    if values.alert_evidence_clips_per_day < 0:
        errors.append("alert_evidence_clips_per_day: must be >= 0")
    if values.alert_evidence_retention_seconds < 0:
        errors.append("alert_evidence_retention_seconds: must be >= 0")
    if values.evidence_clip_max_pending < 1:
        errors.append("evidence_clip_max_pending: must be >= 1")
    for key in ("evidence_clip_max_held_megabytes", "evidence_clip_min_free_megabytes"):
        megabytes = getattr(values, key)
        if not (math.isfinite(megabytes) and megabytes >= 0.0):
            errors.append(f"{key}: must be finite and >= 0")
    return errors
