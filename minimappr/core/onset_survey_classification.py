"""Low-priority survey classification beside onset-SRP event clips (plan 1E/1G).

With `classifier_event_clip_enabled` every onset cluster is classified from a
short clip at its own onset. The plan keeps the long render as a low-priority
*survey* on both paths, each at the cadence it had before event clips:

* the sidecar keeps its scheduled `classifier_render` (clip_kind survey, every
  `classifier_render_min_interval_seconds`), served after the event clips;
* Python direct never had a schedule: its onset stage classified one long clip
  per reported cluster of every analysis window. It now keeps one survey
  product per analysis window: the window's highest-confidence reported
  cluster classified over that legacy survey clip (the long window capped at
  the analysis span end), stamped `classifier_clip_kind = "survey"`, ranked
  last by the classification priority queue (shed first under backlog), and
  kept out of the event siblings' window label reconciliation (its own
  attribution window).

Measured on the bird chorus gate (Wave 1 review): a sidecar-style schedule
(one survey per node per 28 s) dropped Python direct's survey-render recall
below its Wave 0 baseline on the six-caller chorus (0.17 vs 0.5); one survey
per window held it on every scene.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

from minimappr.classifiers.composite_timed_labels import TIMED_LABELS_FEATURE_KEY
from minimappr.core.onset_cluster_classifier_clip import survey_classifier_clip_plan
from minimappr.core.onset_srp_types import LocalizedOnsetCluster

# Attribution window id suffix: the survey product is its own reconciliation window.
SURVEY_ATTRIBUTION_WINDOW_SUFFIX = ":survey"
SURVEY_CANDIDATE_ID_SUFFIX = ":survey"
ABSTENTION_LABEL = "unknown"


def survey_lead_cluster(
    reported_clusters: Sequence[tuple[int, LocalizedOnsetCluster]],
) -> tuple[int, LocalizedOnsetCluster] | None:
    """The reported cluster the survey product is placed at: highest confidence, first on ties."""
    if not reported_clusters:
        return None
    return max(reported_clusters, key=lambda indexed: float(indexed[1].confidence))


async def build_onset_survey_product(
    stage, fusion, reported_clusters, window_clusters, centroid_m, **product_kwargs: Any
):
    """The window's survey product, or None (no reported cluster, or no audio).

    ``stage`` is the ``OnsetSrpLocalizationStage`` (its product and attribution
    builders are reused so the survey product differs only in its clip);
    ``product_kwargs`` are ``_product_for_cluster``'s per-window arguments.
    """
    lead = survey_lead_cluster(reported_clusters)
    if lead is None:
        return None
    window_cluster_index, cluster = lead
    candidate = product_kwargs["candidate"]
    span_start_ns, span_end_ns = product_kwargs["span_start_ns"], product_kwargs["span_end_ns"]
    survey_plan = survey_classifier_clip_plan(
        survey_window_seconds=fusion.localization_config.classification_window_seconds,
        survey_pre_roll_seconds=stage.config.frame_pre_roll_seconds,
    )
    product = await stage._product_for_cluster(
        fusion, cluster=cluster, cluster_index=window_cluster_index, clip_plan=survey_plan, **product_kwargs
    )
    if product is None:
        return None
    product.candidate = dataclasses.replace(product.candidate, id=f"{candidate.id}{SURVEY_CANDIDATE_ID_SUFFIX}")
    product.classification_low_priority_survey = True
    stage._attach_attribution_context(
        product, f"{candidate.id}{SURVEY_ATTRIBUTION_WINDOW_SUFFIX}", window_clusters, window_cluster_index,
        centroid_m, span_start_ns, span_end_ns, survey_plan,
    )
    return product


def count_survey_classification_labels(counts: dict[str, int], classification) -> None:
    """Every label a survey classification named (top label and its timed labels),
    before attribution narrows it to one cluster: the survey-render recall input
    (``sim/bird_chorus_gate_scoring.py``) read from ``FusionMetrics``."""
    named = {classification.label}
    named.update(
        str(timed["label"])
        for timed in classification.features.get(TIMED_LABELS_FEATURE_KEY) or ()
        if timed.get("label")
    )
    for label in named:
        if label and label.strip().lower() != ABSTENTION_LABEL:
            counts[label] = counts.get(label, 0) + 1


__all__ = [
    "build_onset_survey_product",
    "count_survey_classification_labels",
    "SURVEY_ATTRIBUTION_WINDOW_SUFFIX",
    "SURVEY_CANDIDATE_ID_SUFFIX",
    "survey_lead_cluster",
]
