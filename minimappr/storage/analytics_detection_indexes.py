"""Indexes for counting and listing the calls of one label or classifier over a period.

One per way a call can be labelled (``analytics_detection_filter``), and one for
the classifier, which is otherwise read out of every call's JSON. They hold what
the counts of a label need besides, because a detection row is several kilobytes and
reading it for a count is what makes a long period slow.

Plain additive indexes: a revision that does not know them ignores them.
Creating them at every start is also the migration for existing databases.
"""

from __future__ import annotations

from typing import Any

from minimappr.storage.analytics_detection_filter import CLASSIFIER_SQL, CORRECTED_LABEL_SQL, MODEL_LABEL_SQL

# (index name, indexed terms)
ANALYTICS_DETECTION_INDEXES: tuple[tuple[str, str], ...] = (
    ("idx_detections_model_label_heard", f"{MODEL_LABEL_SQL}, timestamp_ns"),
    ("idx_detections_corrected_label_heard", f"{CORRECTED_LABEL_SQL}, timestamp_ns, review_state"),
    ("idx_detections_classifier_heard", f"{CLASSIFIER_SQL}, timestamp_ns"),
)


async def ensure_analytics_detection_indexes(db: Any) -> None:
    stored = dict(await db.execute_fetchall("SELECT name, sql FROM sqlite_master WHERE type = 'index'"))
    for index_name, terms in ANALYTICS_DETECTION_INDEXES:
        wanted = f"CREATE INDEX {index_name} ON detections({terms})"
        if stored.get(index_name) == wanted:
            continue
        # The expressions depend on the SQLite version: an index made by another one
        # is not used, and an older SQLite could store no call beside it.
        await db.execute(f"DROP INDEX IF EXISTS {index_name}")
        await db.execute(wanted)
