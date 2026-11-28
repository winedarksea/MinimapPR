"""Aggregates of the long-range ladder scores (per cell, per kind) and the
Wave 2 flip criteria as ``GateCriterion``s over them."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from minimappr.sim.long_range_ladder_config import (
    SOURCE_KIND_HOWL,
    SOURCE_KIND_IMPULSE,
    LadderScoringConfig,
    LongRangeLadderCriteriaConfig,
)
from minimappr.sim.long_range_ladder_scoring import SECONDS_PER_HOUR, EmissionScore, NoiseTailScore
from minimappr.sim.use_case_gate_results import GateCriterion
from minimappr.sim.use_case_replay_bridge import IngestBackend

METRIC_PYTHON_QUIET_ADMISSION = "admission_quiet_admitted_fraction"
METRIC_CHIP_ADMISSION = "admission_quiet_chip_admitted_fraction"
METRIC_OFFLINE_RAIN_STEADY_FALSE_TRIGGERS = "offline_rain_steady_false_triggers_per_hour"
# The relative-trigger bar judges the broadband trigger's own rate: the plan's
# 77/h is that trigger's number, and impulse openings (a separate family with
# its own startup bar) would otherwise count against it once both are on.
METRIC_OFFLINE_RAIN_STEADY_BROADBAND_FALSE_TRIGGERS = "offline_rain_steady_broadband_false_triggers_per_hour"
METRIC_OFFLINE_RAIN_STARTUP_FALSE_TRIGGERS = "offline_rain_startup_false_triggers"
METRIC_IMPULSE_LOCALIZED_AND_CLIPPED = "ladder_impulse_localized_and_clipped_count"
METRIC_HOWL_LOW_SNR_CROSS_NODE = "ladder_howl_low_snr_cross_node_solve_fraction"
METRIC_RAIN_SCENE_FALSE_TRIGGERS = "rain_scene_false_triggers_per_hour"
EMISSION_RATE_FIELDS = ("detected", "localized", "bearing_correct", "cross_node_solve", "clipped", "labelled")


def _rate(scores: Sequence[EmissionScore], field_name: str) -> float | None:
    return None if not scores else sum(bool(getattr(score, field_name)) for score in scores) / len(scores)


def _median(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.median(present) if present else None


def _group_summary(scores: Sequence[EmissionScore]) -> dict[str, Any]:
    summary: dict[str, Any] = {"emissions": len(scores)}
    for field_name in EMISSION_RATE_FIELDS:
        summary[f"{field_name}_rate"] = _rate(scores, field_name)
    summary["median_bearing_error_deg"] = _median([score.best_bearing_error_deg for score in scores])
    summary["median_position_error_m"] = _median([score.position_error_m for score in scores])
    return summary


def cell_table(scores: Sequence[EmissionScore]) -> list[dict[str, Any]]:
    """One row per (kind, distance, target SNR)."""
    groups: dict[tuple[str, float, float], list[EmissionScore]] = defaultdict(list)
    for score in scores:
        groups[(score.kind_name, score.distance_m, score.target_snr_db)].append(score)
    return [
        {
            "kind": kind,
            "distance_m": distance_m,
            "target_snr_db": snr_db,
            "measured_snr_db": _median([score.measured_snr_db for score in rows]),
            **_group_summary(rows),
        }
        for (kind, distance_m, snr_db), rows in sorted(groups.items())
    ]


def _filtered_fraction(
    scores: Sequence[EmissionScore], selector: Callable[[EmissionScore], bool], field_name: str
) -> float | None:
    return _rate([score for score in scores if selector(score)], field_name)


def ladder_summary_metrics(
    scores: Sequence[EmissionScore],
    ladder_noise_tails: Sequence[NoiseTailScore],
    rain_noise: NoiseTailScore | None,
    scoring: LadderScoringConfig,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for kind in sorted({score.kind_name for score in scores}):
        kind_summary = _group_summary([score for score in scores if score.kind_name == kind])
        metrics.update({f"ladder_{kind}_{name}": value for name, value in kind_summary.items()})
    metrics[METRIC_IMPULSE_LOCALIZED_AND_CLIPPED] = sum(
        1 for score in scores if score.kind_name == SOURCE_KIND_IMPULSE and score.bearing_correct and score.clipped
    )
    metrics[METRIC_HOWL_LOW_SNR_CROSS_NODE] = _filtered_fraction(
        scores,
        lambda score: score.kind_name == SOURCE_KIND_HOWL and score.target_snr_db <= scoring.low_snr_max_db,
        "cross_node_solve",
    )
    tail_exposure = sum(tail.exposure_seconds for tail in ladder_noise_tails)
    tail_triggers = sum(tail.false_trigger_events for tail in ladder_noise_tails)
    metrics["ladder_noise_tail_exposure_seconds"] = tail_exposure
    metrics["ladder_noise_tail_false_triggers_per_hour"] = (
        None if tail_exposure <= 0.0 else tail_triggers * SECONDS_PER_HOUR / tail_exposure
    )
    metrics["ladder_noise_tail_false_target_label_detections"] = sum(
        tail.false_target_label_detections for tail in ladder_noise_tails
    )
    if rain_noise is not None:
        metrics["rain_scene_exposure_seconds"] = rain_noise.exposure_seconds
        metrics[METRIC_RAIN_SCENE_FALSE_TRIGGERS] = rain_noise.false_triggers_per_hour
        metrics["rain_scene_false_target_label_detections"] = rain_noise.false_target_label_detections
    return metrics


def gate_criteria(backend: IngestBackend, criteria: LongRangeLadderCriteriaConfig) -> list[GateCriterion]:
    """The Wave 2 flip bars. The Python relative-trigger pair applies to direct
    ingest only (the sidecar's relative trigger is already on by default)."""
    selected: list[GateCriterion] = []
    if backend is IngestBackend.PYTHON_DIRECT:
        selected += [
            GateCriterion(
                "relative_trigger_quiet_admission", METRIC_PYTHON_QUIET_ADMISSION, ">=",
                criteria.python_relative_trigger_quiet_admission_min_fraction,
            ),
            GateCriterion(
                "relative_trigger_rain_false_triggers_per_hour", METRIC_OFFLINE_RAIN_STEADY_BROADBAND_FALSE_TRIGGERS, "<=",
                criteria.relative_trigger_rain_steady_false_triggers_per_hour_max,
            ),
        ]
    selected += [
        GateCriterion("impulse_chips_admitted", METRIC_CHIP_ADMISSION, ">=", criteria.impulse_chip_admitted_min_fraction),
        GateCriterion(
            "impulse_startup_false_triggers_30s", METRIC_OFFLINE_RAIN_STARTUP_FALSE_TRIGGERS, "<=",
            criteria.impulse_startup_false_triggers_max,
        ),
        GateCriterion(
            "impulse_single_shot_localized_and_clipped", METRIC_IMPULSE_LOCALIZED_AND_CLIPPED, ">=",
            criteria.impulse_localized_and_clipped_min_count,
        ),
        GateCriterion(
            "howl_low_snr_cross_node_solve", METRIC_HOWL_LOW_SNR_CROSS_NODE, ">=",
            criteria.howl_low_snr_cross_node_solve_min_fraction,
        ),
        GateCriterion(
            "rain_false_triggers_not_above_baseline", METRIC_RAIN_SCENE_FALSE_TRIGGERS, "<=",
            criteria.rain_scene_false_triggers_per_hour_baseline_by_backend[backend.value],
        ),
    ]
    return selected
