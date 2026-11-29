"""One detection funnel view for both ingest paths (plan 5B).

Python direct ingest counts its trigger stage in
``IngestProcessor.trigger_funnel_snapshot()`` and its later stages in
``FusionMetrics.*_drops_by_reason``. The Rust sidecar counts trigger, solve
and classifier hand-off in ``/api/v1/dsp/status`` ``detection_funnel``, while
Python still runs the downstream stages (render localization gates,
classification outcome, rules) on its results. Reason strings are shared
(``tests/fixtures/detection_funnel_reason_vocabulary.json``), so a stage's
reasons from both counters are summed by key into one map.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

ACTIVE_PIPELINE_RUST = "rust"
ACTIVE_PIPELINE_PYTHON = "python"
SIDECAR_DETECTION_FUNNEL_FIELD = "detection_funnel"


def _counts(raw: object) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    return {str(reason): int(count) for reason, count in raw.items() if isinstance(count, (int, float))}


def merge_reason_counts(*reason_maps: object) -> dict[str, int]:
    """Sum per-reason counts by key, ignoring missing/malformed maps."""
    merged: dict[str, int] = {}
    for reason_map in reason_maps:
        for reason, count in _counts(reason_map).items():
            merged[reason] = merged.get(reason, 0) + count
    return dict(sorted(merged.items()))


def _optional_count(raw: object) -> int | None:
    return int(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None


def build_detection_funnel_view(
    *,
    active_pipeline: str,
    fusion_metrics: Mapping[str, Any] | None,
    python_trigger_funnel: Mapping[str, Any] | None,
    sidecar_dsp_status: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The funnel by stage. ``trigger`` comes from whichever path ingests;
    ``localization``/``classification`` sum the sidecar's and Python's reasons;
    ``rules`` is always Python's. ``solves_attempted``/``solves_usable`` are
    sidecar counts (None on the Python path, which counts drops only)."""
    metrics = fusion_metrics or {}
    rust_active = active_pipeline == ACTIVE_PIPELINE_RUST
    sidecar_funnel: Mapping[str, Any] = (
        (sidecar_dsp_status or {}).get(SIDECAR_DETECTION_FUNNEL_FIELD) or {} if rust_active else {}
    )
    trigger_source: Mapping[str, Any] = sidecar_funnel if rust_active else (python_trigger_funnel or {})
    return {
        "active_pipeline": active_pipeline,
        "trigger": {
            "counted_by": "rust_sidecar" if rust_active else "python_ingest",
            "triggers_opened_by_kind": merge_reason_counts(trigger_source.get("triggers_opened_by_kind")),
            "trigger_rejections_by_reason": merge_reason_counts(trigger_source.get("trigger_rejections_by_reason")),
            "triggers_dropped_queue_full": int(metrics.get("triggers_dropped_queue_full", 0) or 0),
        },
        "localization": {
            "solves_attempted": _optional_count(sidecar_funnel.get("localization_solves_attempted")),
            "solves_usable": _optional_count(sidecar_funnel.get("localization_solves_usable")),
            "drops_by_reason": merge_reason_counts(
                sidecar_funnel.get("localization_drops_by_reason"),
                metrics.get("localization_drops_by_reason"),
            ),
            # Rust coverage waits report under the Python field name.
            "coverage_wait_stop_reasons": merge_reason_counts(
                (sidecar_dsp_status or {}).get("localization_coverage_wait_stop_reasons") if rust_active else None,
                metrics.get("localization_coverage_wait_stop_reasons"),
            ),
        },
        "classification": {
            "drops_by_reason": merge_reason_counts(
                sidecar_funnel.get("classification_drops_by_reason"),
                metrics.get("classification_drops_by_reason"),
            ),
        },
        "rules": {"drops_by_reason": merge_reason_counts(metrics.get("rules_drops_by_reason"))},
    }
