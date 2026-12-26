"""Which calls wait for a review: the only definition, for the list, its total and single calls.

=================  ===============================================================
default            birds and other wildlife, and calls behind an alert, heard in the
                   last ``RECENT_DAYS`` with at least the normal ID score
include_uncertain  also those with a lower ID score, however loud they were
all_sounds         also every other sound
=================  ===============================================================

Never listed: calls with a decision, and people's voices (``core/voice_label_names``),
which are offered nowhere but on the transcript page. An unconfirmed label a person
noted counts there as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from minimappr.core.voice_label_names import (
    HUMAN_CATEGORY_LABELS_WITHOUT_VOICE,
    VOICE_LABEL_CATEGORIES,
    VOICE_LABELS,
)
from minimappr.models import DetectionReviewState
from minimappr.storage.review_queue_limits import RECENT_DAYS

NANOSECONDS_PER_SECOND = 1_000_000_000
RECENT_PERIOD_NS = RECENT_DAYS * 24 * 60 * 60 * NANOSECONDS_PER_SECOND
# The classifiers file every animal species under "wildlife"; "bird" comes from site
# configuration and older reviews.
BIRD_LABEL_CATEGORIES = ("bird", "wildlife")

IS_ALERT_LINKED_SQL = "EXISTS (SELECT 1 FROM alerts WHERE alerts.detection_id = detections.id)"

_VOICE_LABELS = tuple(sorted(VOICE_LABELS))
_VOICE_CATEGORIES = tuple(sorted(VOICE_LABEL_CATEGORIES))
_NOT_VOICE_LABELS = tuple(sorted(HUMAN_CATEGORY_LABELS_WITHOUT_VOICE))

SqlCondition = tuple[str, tuple[object, ...]]


def _marks(values: tuple[str, ...]) -> str:
    return ", ".join("?" * len(values))


def _is_voice(label_column: str, category_column: str) -> SqlCondition:
    return (
        f"(lower(trim({label_column})) IN ({_marks(_VOICE_LABELS)}) OR {label_column} LIKE '%speech%'"
        f" OR (lower(trim(IFNULL({category_column}, ''))) IN ({_marks(_VOICE_CATEGORIES)})"
        f" AND lower(trim({label_column})) NOT IN ({_marks(_NOT_VOICE_LABELS)})))",
        (*_VOICE_LABELS, *_VOICE_CATEGORIES, *_NOT_VOICE_LABELS),
    )


@dataclass(frozen=True, slots=True)
class ReviewQueueScope:
    start_ns: int
    end_ns: int
    normal_confidence: float
    include_uncertain: bool = False
    all_sounds: bool = False

    @classmethod
    def ending_at(cls, now_ns: int, clock_tolerance_seconds: float, **limits: Any) -> ReviewQueueScope:
        """The recent calls, with those a node stamped up to the tolerance ahead of ``now_ns``."""
        end_ns = now_ns + round(clock_tolerance_seconds * NANOSECONDS_PER_SECOND)
        return cls(start_ns=now_ns - RECENT_PERIOD_NS, end_ns=end_ns, **limits)

    def conditions(self) -> dict[str, SqlCondition]:
        """What a listed call must meet, by the name of what is wrong with one that does not."""
        model_voice, model_parameters = _is_voice("label", "label_category")
        noted_voice, noted_parameters = _is_voice("review_label", "review_label_category")
        # The cheap ones first; SQLite stops at the first that is not met.
        conditions: dict[str, SqlCondition] = {
            "decided": (f"review_state = '{DetectionReviewState.UNREVIEWED.value}'", ()),
            "not_recent": ("timestamp_ns >= ?", (int(self.start_ns),)),
            "ahead_of_clock": ("timestamp_ns < ?", (int(self.end_ns),)),
        }
        if not self.include_uncertain:
            conditions["uncertain"] = ("label_confidence >= ?", (float(self.normal_confidence),))
        if not self.all_sounds:
            conditions["not_a_bird"] = (
                f"lower(trim(label_category)) IN ({_marks(BIRD_LABEL_CATEGORIES)}) OR {IS_ALERT_LINKED_SQL}",
                BIRD_LABEL_CATEGORIES,
            )
        conditions["voice"] = (
            f"NOT {model_voice} AND (review_label IS NULL OR NOT {noted_voice})",
            (*model_parameters, *noted_parameters),
        )
        return conditions

    def where(self) -> SqlCondition:
        """SQL condition on ``detections`` and its parameters."""
        conditions = self.conditions().values()
        return (
            " AND ".join(f"({sql})" for sql, _ in conditions),
            tuple(parameter for _, parameters in conditions for parameter in parameters),
        )
