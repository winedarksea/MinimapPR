"""Multi-label, time-bound output of a CompositeClassifier.

The composite's top-1 fields (label/confidence/scores) collapse a chorus to
its loudest bird. When a pooling scope asks for segment rows, members emit
timed rows; this module merges them into
- ``segment_rows``: every member row, time-ordered, tagged with ``member_id``
  and with scores namespaced the way the composite namespaces its scores
  (primary member unprefixed, others ``{member_id}:``), and
- ``timed_labels``: one entry per contiguous run of the same member label,
  so several birds in one render each keep their own time span.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from minimappr.classifiers.score_pooling import SEGMENT_ROWS_FEATURE_KEY

TIMED_LABELS_FEATURE_KEY = "timed_labels"
_ABSTENTION_LABELS = frozenset({"", "unknown"})


def member_segment_rows(
    member_id: str, score_key_prefix: str, member_features: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """A member's wire rows tagged with its id and namespaced scores."""
    tagged_rows: list[dict[str, Any]] = []
    for row in member_features.get(SEGMENT_ROWS_FEATURE_KEY) or ():
        tagged_rows.append(
            {
                "member_id": member_id,
                "start_seconds": float(row["start_seconds"]),
                "end_seconds": float(row["end_seconds"]),
                "label": row.get("label"),
                "confidence": row.get("confidence"),
                "scores": {
                    f"{score_key_prefix}{key}": float(value) for key, value in dict(row.get("scores") or {}).items()
                },
            }
        )
    return tagged_rows


def time_ordered_segment_rows(
    rows_per_member: Iterable[Sequence[dict[str, Any]]], member_order: Sequence[str]
) -> list[dict[str, Any]]:
    member_rank = {member_id: rank for rank, member_id in enumerate(member_order)}
    merged = [row for member_rows in rows_per_member for row in member_rows]
    return sorted(
        merged,
        key=lambda row: (row["start_seconds"], member_rank.get(row["member_id"], len(member_rank)), row["end_seconds"]),
    )


def timed_labels_from_segment_rows(segment_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge touching/overlapping rows carrying the same member label.

    Output entries: ``{member_id, label, confidence (max over the run),
    start_seconds, end_seconds, segment_count}``, ordered by start then
    descending confidence.
    """
    open_runs: dict[tuple[str, str], dict[str, Any]] = {}
    finished_runs: list[dict[str, Any]] = []
    for row in sorted(segment_rows, key=lambda candidate: (candidate["start_seconds"], candidate["end_seconds"])):
        label = row.get("label")
        if label is None or str(label).strip().lower() in _ABSTENTION_LABELS:
            continue
        run_key = (str(row["member_id"]), str(label))
        confidence = float(row.get("confidence") or 0.0)
        run = open_runs.get(run_key)
        if run is not None and row["start_seconds"] <= run["end_seconds"]:
            run["end_seconds"] = max(run["end_seconds"], row["end_seconds"])
            run["confidence"] = max(run["confidence"], confidence)
            run["segment_count"] += 1
            continue
        if run is not None:
            finished_runs.append(run)
        open_runs[run_key] = {
            "member_id": run_key[0],
            "label": run_key[1],
            "confidence": confidence,
            "start_seconds": float(row["start_seconds"]),
            "end_seconds": float(row["end_seconds"]),
            "segment_count": 1,
        }
    finished_runs.extend(open_runs.values())
    return sorted(finished_runs, key=lambda run: (run["start_seconds"], -run["confidence"], run["member_id"]))


__all__ = [
    "TIMED_LABELS_FEATURE_KEY",
    "member_segment_rows",
    "time_ordered_segment_rows",
    "timed_labels_from_segment_rows",
]
