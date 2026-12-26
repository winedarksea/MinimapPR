"""Coyote candidates: which clips are kept for review and training, and when a coyote label stands.

Two bars on the same score (``classifiers/coyote_score.py``), because the costs differ. A
stored clip that is no coyote costs disk, and the nightly limit caps that. A false label or
alert costs trust.

The defaults come from 70 clips the owner labelled on 2026-12-25 (BirdNET v2.4 on the
rendered 30 s clip): coyotes 0.65, 0.87 and 1.00; highest of 66 others 0.13; one unsure 0.10.
Three coyote bouts say little about where faint calls fall, so the label bar sits near
the false ones, not in the middle: 1.6 times the highest of them.
"""

from __future__ import annotations

from minimappr.core.setting_spec import SettingSpec

COYOTE_CANDIDATE_CATEGORY = "coyote_candidate"
COYOTE_RANDOM_SAMPLE_CATEGORY = "coyote_random_sample"

DEFAULT_COYOTE_CANDIDATE_MIN_SCORE = 0.05
DEFAULT_COYOTE_LABEL_MIN_SCORE = 0.2
DEFAULT_COYOTE_CANDIDATE_CLIPS_PER_NIGHT = 40
DEFAULT_COYOTE_RANDOM_CLIPS_PER_NIGHT = 5
DEFAULT_COYOTE_CANDIDATE_RETENTION_SECONDS = 15_552_000
# Noon to noon: from midnight, daytime noise would fill the limit before the night.
DEFAULT_COYOTE_CANDIDATE_DAY_START_HOUR = 12
# Longer than a render (20-30 s), so the omni and the localized clip of a call, and overlapping
# renders, are one. 40 places then last for 40 minutes of calling without a pause.
DEFAULT_COYOTE_CANDIDATE_SPACING_SECONDS = 60.0
HOURS_PER_DAY = 24

COYOTE_CANDIDATE_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "coyote_candidate_min_score", float, DEFAULT_COYOTE_CANDIDATE_MIN_SCORE, True,
        "Clips with at least this coyote score are kept for review, whatever their label.",
    ),
    SettingSpec(
        "coyote_label_min_score", float, DEFAULT_COYOTE_LABEL_MIN_SCORE, True,
        "The drone head's coyote label stands only with at least this coyote score.",
    ),
    SettingSpec(
        "coyote_candidate_clips_per_night", int, DEFAULT_COYOTE_CANDIDATE_CLIPS_PER_NIGHT, True,
        "Best candidates kept per night; a higher score replaces the lowest. 0 = keep none.",
    ),
    SettingSpec(
        "coyote_random_clips_per_night", int, DEFAULT_COYOTE_RANDOM_CLIPS_PER_NIGHT, True,
        "Random other clips kept per night, to find out what the score misses. 0 = keep none.",
    ),
    SettingSpec(
        "coyote_candidate_retention_seconds", int, DEFAULT_COYOTE_CANDIDATE_RETENTION_SECONDS, True,
        "Candidates and random clips older than this are deleted.",
    ),
    SettingSpec(
        "coyote_candidate_day_start_hour", int, DEFAULT_COYOTE_CANDIDATE_DAY_START_HOUR, True,
        "Local hour at which the nightly limits start over.",
    ),
    SettingSpec(
        "coyote_candidate_spacing_seconds", float, DEFAULT_COYOTE_CANDIDATE_SPACING_SECONDS, True,
        "Of candidates closer together than this only the best is kept, so one bout cannot fill the night. "
        "0 = keep all.",
    ),
)


def coyote_candidate_setting_errors(values) -> list[str]:
    errors: list[str] = []
    for key in ("coyote_candidate_min_score", "coyote_label_min_score"):
        if not 0.0 <= getattr(values, key) <= 1.0:
            errors.append(f"{key}: must be in [0, 1]")
    if values.coyote_candidate_min_score > values.coyote_label_min_score:
        errors.append("coyote_candidate_min_score: must not be above coyote_label_min_score")
    for key in (
        "coyote_candidate_clips_per_night",
        "coyote_random_clips_per_night",
        "coyote_candidate_retention_seconds",
        "coyote_candidate_spacing_seconds",
    ):
        if getattr(values, key) < 0:
            errors.append(f"{key}: must be >= 0")
    if not 0 <= values.coyote_candidate_day_start_hour < HOURS_PER_DAY:
        errors.append(f"coyote_candidate_day_start_hour: must be in [0, {HOURS_PER_DAY - 1}]")
    return errors
