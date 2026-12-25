"""What an alert rule can ask about where a sound came from.

A rule stores its choice in ``reporting_modalities``; an empty list accepts anything.
``localized`` has always matched a bearing without a range as well as a position, so
it is the "direction or position" choice and keeps its stored name: saved rules need
no change, and still alert if the server is rolled back.
"""

from __future__ import annotations

from collections.abc import Collection

from minimappr.models import DetectionEvent

POSITION_ONLY = "position_only"

LOCALIZATION_CHOICE_NAMES = {
    "localized": "direction or position",
    POSITION_ONLY: "position only",
    "omni": "not localized",
}


def localization_choices_met_by(detection: DetectionEvent) -> set[str]:
    met = {detection.reporting_modality.strip().lower()}
    # The stored result of ``spatial_display_mode_for_detection``, not a new call to it:
    # an absorbed call carries its report's feature_summary, which would lend it the
    # report's range.
    if detection.spatial_display_mode == "localized":
        met.add(POSITION_ONLY)
    return met


def localization_choice_summary(choices: Collection[str]) -> str:
    return " / ".join(LOCALIZATION_CHOICE_NAMES.get(choice, choice) for choice in sorted(choices))
