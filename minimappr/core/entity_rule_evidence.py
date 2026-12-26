"""What the alert rules see of a call from an animal whose position is already reported.

A rule judges the call's own label and confidence, but its "localized" / "not
localized" choice is about the animal: a call that failed to localize must not
alert as "not localized" while the same animal has a known position.
"""

from __future__ import annotations

from minimappr.models import DetectionEvent

# What a call contributes to the report it is placed at. Everything else (row id,
# position, zones, modality) stays the report's, so an alert links to that row.
_CALL_FIELDS = (
    "timestamp_ns",
    "source_type",
    "label",
    "label_id",
    "label_category",
    "iff_category",
    "label_confidence",
    "candidate_score",
)


def call_located_by_report(*, call: DetectionEvent, report: DetectionEvent) -> DetectionEvent:
    return report.model_copy(update={name: getattr(call, name) for name in _CALL_FIELDS})
