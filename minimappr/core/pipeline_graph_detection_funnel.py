"""Detection funnel totals as status metrics on the /settings/pipeline solve card.

The funnel (``core/detection_funnel_view.py``) is the same view
``/api/v1/system/diagnostics`` serves; the DAG shows its per-stage totals so a
"no detections" site reads where events stop (trigger, solve, classify, rules)
without opening diagnostics. Per-reason maps stay in diagnostics.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from minimappr.core.detection_funnel_view import build_detection_funnel_view
from minimappr.models import PipelineParam


def _total(reason_counts: object) -> int:
    return sum(reason_counts.values()) if isinstance(reason_counts, Mapping) else 0


def detection_funnel_for_graph(
    *,
    active_pipeline: str,
    fusion_status: Mapping[str, Any] | None,
    sidecar_dsp_status: Mapping[str, Any] | None,
) -> dict[str, Any]:
    fusion_status = fusion_status or {}
    return build_detection_funnel_view(
        active_pipeline=active_pipeline,
        fusion_metrics=fusion_status.get("metrics"),
        python_trigger_funnel=fusion_status.get("trigger_funnel"),
        sidecar_dsp_status=sidecar_dsp_status if isinstance(sidecar_dsp_status, Mapping) else None,
    )


def detection_funnel_status_metrics(funnel_view: Mapping[str, Any]) -> list[PipelineParam]:
    trigger = funnel_view.get("trigger") or {}
    localization = funnel_view.get("localization") or {}
    metrics = [
        PipelineParam(
            label=f"Funnel: triggers opened ({trigger.get('counted_by', '?')})",
            value=str(_total(trigger.get("triggers_opened_by_kind"))),
        ),
        PipelineParam(
            label="Funnel: trigger rejections",
            value=str(_total(trigger.get("trigger_rejections_by_reason"))),
        ),
        PipelineParam(
            label="Funnel: triggers dropped (queue full)",
            value=str(int(trigger.get("triggers_dropped_queue_full") or 0)),
        ),
    ]
    # Solve attempt/usable counts exist only on the sidecar path.
    if localization.get("solves_attempted") is not None:
        metrics.append(PipelineParam(label="Funnel: solves attempted", value=str(localization["solves_attempted"])))
        metrics.append(PipelineParam(label="Funnel: solves usable", value=str(localization.get("solves_usable"))))
    metrics.extend(
        [
            PipelineParam(
                label="Funnel: localization drops",
                value=str(_total(localization.get("drops_by_reason"))),
            ),
            PipelineParam(
                label="Funnel: classification drops",
                value=str(_total((funnel_view.get("classification") or {}).get("drops_by_reason"))),
            ),
            PipelineParam(
                label="Funnel: rules drops",
                value=str(_total((funnel_view.get("rules") or {}).get("drops_by_reason"))),
            ),
        ]
    )
    return metrics
