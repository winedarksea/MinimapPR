"""Python direct ingest's continuous-source classifier clip (plan 3E).

Called from ``FusionNode``'s localization worker where a continuous-source
cadence product is handed to ``observe_localized_solve`` and then, before
3E, released without classification. ``PythonIngestContinuousClassifierClips``
decides whether this cadence solve gets a clip (``continuous_classifier_clip``
rules, one site-wide gate as the Python cadence is site-wide) and builds the
product the classification queue receives: the same solve (same
``solve_id`` and localization branch, so the label attaches to the track the
fix updated) with its classification windows replaced by the clip, the
continuous policy's score pooling, and the clip span in its features.
``python_direct_classifier_clip_kind`` names the routing context the
classification runs under (``clip_kind_routing.classifier_clip_kind_scope``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

from minimappr.api.classifier_render_clip_contract import ClassifierClipKind
from minimappr.core.continuous_classifier_clip import (
    ContinuousClassifierClipConfig,
    ContinuousClassifierClipRateLimiter,
    ContinuousClassifierClipSpan,
)
from minimappr.core.continuous_source_cadence import CONTINUOUS_SOURCE_SITE_GATE_KEY
from minimappr.core.fusion_stage_carriers import LocalizedCandidate
from minimappr.core.python_ingest_detector_family_solve import candidate_is_continuous_source_cadence

# Same keys the impulse event clip stamps (impulse_detector_family.py), so a
# scorer reads every clip's kind and span alike.
CLASSIFIER_CLIP_KIND_FEATURE_KEY = "classifier_clip_kind"
CLASSIFIER_CLIP_START_FEATURE_KEY = "classifier_clip_start_ns"
CLASSIFIER_CLIP_END_FEATURE_KEY = "classifier_clip_end_ns"

AwaitWindowCoverage = Callable[..., Awaitable[Any]]


def python_direct_classifier_clip_kind(product: LocalizedCandidate) -> ClassifierClipKind:
    """A classified cadence product is always a continuous clip (unclipped
    cadence solves never reach classification)."""
    if candidate_is_continuous_source_cadence(product.candidate):
        return ClassifierClipKind.CONTINUOUS
    return ClassifierClipKind.SURVEY


class PythonIngestContinuousClassifierClips:
    def __init__(self, config: ContinuousClassifierClipConfig) -> None:
        self._config = config
        self._rate_limiter = ContinuousClassifierClipRateLimiter(config)

    @classmethod
    def from_settings(cls, settings) -> PythonIngestContinuousClassifierClips:
        return cls(ContinuousClassifierClipConfig.from_settings(settings))

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def admit(self, product: LocalizedCandidate) -> ContinuousClassifierClipSpan | None:
        """The clip span for a cadence product, or None (not a cadence solve,
        no position to label, clips off, or rate-limited)."""
        if not candidate_is_continuous_source_cadence(product.candidate) or product.localization_branch is None:
            return None
        return self._rate_limiter.admit(CONTINUOUS_SOURCE_SITE_GATE_KEY, product.candidate.event_time_ns)

    async def clip_product(
        self,
        product: LocalizedCandidate,
        span: ContinuousClassifierClipSpan,
        *,
        buffer: Any,
        await_window_coverage: AwaitWindowCoverage,
        coverage_wait_seconds: float,
    ) -> LocalizedCandidate:
        """``product`` classifying the clip instead of its cadence windows.

        ``await_window_coverage`` is ``FusionNode._await_window_coverage``; the
        clip ends at the newest audio of the triggering node, so the wait only
        covers the other nodes' delivery lag.
        """
        sensor_ids = list(product.selected_sensor_ids)
        await await_window_coverage(
            sensor_ids=sensor_ids,
            center_time_ns=span.center_time_ns,
            window_seconds=span.seconds,
            timeout_s=coverage_wait_seconds,
            total_cap_seconds=coverage_wait_seconds,
        )
        clip_windows: dict[str, np.ndarray] = await buffer.get_synchronized_window_ending_at(
            sensor_ids=sensor_ids,
            end_time_ns=span.end_ns,
            window_seconds=span.seconds,
            sample_rate_hz=product.candidate.sample_rate_hz,
        )
        return dataclasses.replace(
            product,
            classification_selected_windows={
                sensor_id: clip_windows[sensor_id] for sensor_id in sensor_ids if sensor_id in clip_windows
            },
            extra_classification_features={
                **product.extra_classification_features,
                CLASSIFIER_CLIP_KIND_FEATURE_KEY: ClassifierClipKind.CONTINUOUS.value,
                CLASSIFIER_CLIP_START_FEATURE_KEY: span.start_ns,
                CLASSIFIER_CLIP_END_FEATURE_KEY: span.end_ns,
            },
            classification_score_pooling_request=self._config.score_pooling_request,
        )


__all__ = [
    "CLASSIFIER_CLIP_END_FEATURE_KEY",
    "CLASSIFIER_CLIP_KIND_FEATURE_KEY",
    "CLASSIFIER_CLIP_START_FEATURE_KEY",
    "PythonIngestContinuousClassifierClips",
    "python_direct_classifier_clip_kind",
]
