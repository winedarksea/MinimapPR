"""Which stored detections an analytics query counts.

The only place that turns the Analysis filters into SQL: queries that share a
filter count the same calls. Times are when the sound was heard, never when it
was reported.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

# The label a call counts under. The column is NOT NULL.
COUNTED_LABEL_SQL = "label"

# Older rows hold bare `Infinity`, which `json_valid` refuses but `json_extract`
# reads since SQLite 3.42; those rows must keep their classifier.
_SUMMARY_IS_READABLE_SQL = (
    "json_error_position(feature_summary_json) = 0"
    if sqlite3.sqlite_version_info >= (3, 42)
    else "json_valid(feature_summary_json)"
)
# "yamnet" for older rows without a winner mirrors `core/assembly.py`. The CASE
# keeps one unreadable row from failing the whole query.
CLASSIFIER_SQL = (
    f"COALESCE(CASE WHEN {_SUMMARY_IS_READABLE_SQL}"
    " THEN CAST(json_extract(feature_summary_json, '$.winner_member') AS TEXT) END, 'yamnet')"
)


@dataclass(frozen=True, slots=True)
class AnalyticsDetectionFilter:
    """Heard in `[start_ns, end_ns)`; `None` leaves the other filters out."""

    start_ns: int
    end_ns: int
    min_label_confidence: float | None = None
    classifier: str | None = None
    label: str | None = None

    def where(self) -> tuple[str, tuple[object, ...]]:
        """SQL condition on `detections` and its parameters."""
        clauses = ["timestamp_ns >= ?", "timestamp_ns < ?"]
        parameters: list[object] = [int(self.start_ns), int(self.end_ns)]
        if self.label is not None:
            clauses.append(f"{COUNTED_LABEL_SQL} = ?")
            parameters.append(self.label)
        if self.min_label_confidence is not None:
            clauses.append("label_confidence >= ?")
            parameters.append(float(self.min_label_confidence))
        if self.classifier:
            clauses.append(f"{CLASSIFIER_SQL} = ?")
            parameters.append(self.classifier)
        return " AND ".join(clauses), tuple(parameters)
