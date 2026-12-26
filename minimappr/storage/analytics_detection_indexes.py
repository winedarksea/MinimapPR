"""Indexes for counting and listing the calls of one label over a period.

One per way a call can be labelled (``analytics_detection_filter``). They hold
what the counts need besides, because a detection row is several kilobytes and
reading it for a count is what makes a long period slow.

Plain additive indexes: a revision that does not know them ignores them.
``CREATE INDEX IF NOT EXISTS`` is also the migration for existing databases.
"""

from __future__ import annotations

from typing import Any

from minimappr.storage.analytics_detection_filter import CORRECTED_LABEL_SQL, MODEL_LABEL_SQL

# (index name, indexed terms)
ANALYTICS_DETECTION_INDEXES: tuple[tuple[str, str], ...] = (
    ("idx_detections_model_label_heard", f"{MODEL_LABEL_SQL}, timestamp_ns"),
    ("idx_detections_corrected_label_heard", f"{CORRECTED_LABEL_SQL}, timestamp_ns, review_state"),
)


async def ensure_analytics_detection_indexes(db: Any) -> None:
    for index_name, terms in ANALYTICS_DETECTION_INDEXES:
        await db.execute(f"CREATE INDEX IF NOT EXISTS {index_name} ON detections({terms})")
