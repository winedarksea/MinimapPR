"""Which stored detections an analytics query counts, and under which label.

The only place that turns the Analysis filters into SQL: queries that share a
filter count the same calls. Times are when the sound was heard, never when it
was reported. No ID score is left out unless asked: an uncertain call is a call.

A review is stored beside the model's result, which it never changes:
``review_state`` is ``unreviewed``, ``confirmed`` or ``rejected``. A correction is
``confirmed`` with a ``review_label``. A ``review_label`` in any other state is an
unconfirmed proposal and counts for nothing. The bases (``CountBasis``):

=========  =====================================  ===============================
basis      calls counted                          label a call counts under
=========  =====================================  ===============================
corrected  all but the rejected ones              the correction, else the model's
model      all, whatever a person decided         the model's
confirmed  those a person confirmed or corrected  the correction, else the model's
=========  =====================================  ===============================

Every call counts once. Counts are calls, not individual birds.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from enum import Enum

from minimappr.models import DetectionReviewState


class CountBasis(str, Enum):
    CORRECTED = "corrected"
    MODEL = "model"
    CONFIRMED = "confirmed"


_IS_CONFIRMED_SQL = f"review_state = '{DetectionReviewState.CONFIRMED.value}'"
_IS_NOT_REJECTED_SQL = f"review_state <> '{DetectionReviewState.REJECTED.value}'"

MODEL_LABEL_SQL = "label"
# This and the classifier are indexed as written here (``analytics_detection_indexes``):
# SQLite uses an index on an expression only for the same expression.
CORRECTED_LABEL_SQL = f"CASE WHEN {_IS_CONFIRMED_SQL} THEN IFNULL(review_label, label) ELSE label END"
_CORRECTED_CATEGORY_SQL = (
    f"CASE WHEN {_IS_CONFIRMED_SQL} AND review_label IS NOT NULL"
    " THEN IFNULL(review_label_category, label_category) ELSE label_category END"
)

# Older rows hold bare `Infinity`, which `json_valid` refuses but `json_extract`
# reads since SQLite 3.42; those rows must keep their classifier.
FEATURE_SUMMARY_IS_READABLE_SQL = (
    "json_error_position(feature_summary_json) = 0"
    if sqlite3.sqlite_version_info >= (3, 42)
    else "json_valid(feature_summary_json)"
)
# "yamnet" for older rows without a winner, or with an empty one, mirrors `core/assembly.py`. The CASE
# keeps one unreadable row from failing the whole query.
CLASSIFIER_SQL = (
    f"COALESCE(CASE WHEN {FEATURE_SUMMARY_IS_READABLE_SQL}"
    " THEN NULLIF(TRIM(json_extract(feature_summary_json, '$.winner_member')), '') END, 'yamnet')"
)


@dataclass(frozen=True, slots=True)
class AnalyticsDetectionFilter:
    """Heard in `[start_ns, end_ns)`; `None` leaves the other filters out."""

    start_ns: int
    end_ns: int
    basis: CountBasis = CountBasis.CORRECTED
    min_label_confidence: float | None = None
    classifier: str | None = None
    label: str | None = None

    @property
    def counted_label_sql(self) -> str:
        """The label a call counts under."""
        return MODEL_LABEL_SQL if self.basis is CountBasis.MODEL else CORRECTED_LABEL_SQL

    @property
    def counted_category_sql(self) -> str:
        """The category that belongs to that label."""
        return "label_category" if self.basis is CountBasis.MODEL else _CORRECTED_CATEGORY_SQL

    def where(self) -> tuple[str, tuple[object, ...]]:
        """SQL condition on `detections` and its parameters."""
        clauses = ["timestamp_ns >= ?", "timestamp_ns < ?"]
        parameters: list[object] = [int(self.start_ns), int(self.end_ns)]
        if self.basis is CountBasis.CORRECTED:
            clauses.append(_IS_NOT_REJECTED_SQL)
        elif self.basis is CountBasis.CONFIRMED:
            # The unary plus keeps SQLite off the index on `review_state` alone.
            clauses.append(f"+{_IS_CONFIRMED_SQL}")
        if self.label is not None:
            clauses.append(f"{self.counted_label_sql} = ?")
            parameters.append(self.label)
        if self.min_label_confidence is not None:
            clauses.append("label_confidence >= ?")
            parameters.append(float(self.min_label_confidence))
        if self.classifier:
            # A label leaves fewer calls to read than a classifier: the plus keeps SQLite on its index.
            clauses.append(f"{'' if self.label is None else '+'}{CLASSIFIER_SQL} = ?")
            parameters.append(self.classifier)
        return " AND ".join(clauses), tuple(parameters)
