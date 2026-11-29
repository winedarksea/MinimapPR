"""Continuous-source classifier clips (use-case plan 3E: fast drone label).

A continuous-source cadence solve (plan 2D) updates a track every 0.5 s but
was never classified, so a drone track stayed provisional until the 28 s
survey render labelled it. While the cadence is open, a rate-limited cadence
solve now also gets a short classifier clip, classified by the
``continuous_clip`` routing context (YAMNet + drone head,
``classifiers/clip_kind_routing.py``). The clip's label carries the cadence
solve's ``solve_id``, so it attaches to the track that solve's fix updated
(``position_observation_pipeline.track_for_classified_solve``): provisional
becomes labelled within one clip.

Clip rule (Rust mirror: sidecar ``dsp_continuous_classifier_clip.rs``; shared
fixture ``tests/fixtures/continuous_classifier_clip_cases.json``):

- span: the policy's ``classifier_clip_seconds`` ending at the end of the
  frame the cadence fired on: solve centre + half the window the centre was
  placed with (Python ingest: the policy's ``solve_window_seconds``,
  ``ContinuousSourceIngestFamily``; the sidecar: the global
  ``localization_window_seconds``, its buffered placement). Trailing, unlike
  an event clip: the source has been sounding since the cadence opened, so
  the newest audio is already buffered and the label is not held back
  waiting for a tail. The policy's ``classifier_clip_pre_onset_seconds`` does
  not apply (no onset).
- rate limit, per cadence gate: one clip per ``min_interval_seconds`` of
  clip-end time, clip ends strictly advancing. This bounds helper load to one
  short clip per interval per gate however fast the cadence runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from minimappr.classifiers.score_pooling import ClassifierScorePoolingRequest
from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.core.detector_family_config import DetectorFamily, DetectorFamilyPolicySet

_NANOSECONDS_PER_SECOND = 1_000_000_000


def seconds_to_nanoseconds_half_away_from_zero(seconds: float) -> int:
    """Rust ``(seconds * 1e9).round() as i128`` (Python ``round`` is banker's)."""
    scaled = seconds * _NANOSECONDS_PER_SECOND
    return int(math.copysign(math.floor(abs(scaled) + 0.5), scaled))


@dataclass(frozen=True, slots=True)
class ContinuousClassifierClipSpan:
    start_ns: int
    end_ns: int

    @property
    def seconds(self) -> float:
        return (self.end_ns - self.start_ns) / _NANOSECONDS_PER_SECOND

    @property
    def center_time_ns(self) -> int:
        return self.start_ns + (self.end_ns - self.start_ns) // 2


def continuous_classifier_clip_span(
    *, solve_center_time_ns: int, placement_window_seconds: float, clip_seconds: float
) -> ContinuousClassifierClipSpan:
    end_ns = int(solve_center_time_ns) + seconds_to_nanoseconds_half_away_from_zero(0.5 * placement_window_seconds)
    return ContinuousClassifierClipSpan(
        start_ns=end_ns - seconds_to_nanoseconds_half_away_from_zero(clip_seconds), end_ns=end_ns
    )


def continuous_classifier_clip_admitted(
    last_clip_end_ns: int | None, clip_end_ns: int, min_interval_ns: int
) -> bool:
    if last_clip_end_ns is None:
        return True
    return clip_end_ns > last_clip_end_ns and clip_end_ns - last_clip_end_ns >= min_interval_ns


@dataclass(frozen=True, slots=True)
class ContinuousClassifierClipConfig:
    enabled: bool
    min_interval_seconds: float
    # From the continuous-source policy (global Settings where it inherits);
    # the Python cadence centres its solve half this window before the frame end.
    placement_window_seconds: float
    clip_seconds: float
    score_pooling: ClassifierScorePooling

    @classmethod
    def from_policy_set(
        cls,
        policy_set: DetectorFamilyPolicySet,
        *,
        enabled: bool,
        min_interval_seconds: float,
        global_window_seconds: float,
        global_clip_seconds: float,
        global_score_pooling: ClassifierScorePooling,
    ) -> ContinuousClassifierClipConfig:
        policy = policy_set.policy(DetectorFamily.CONTINUOUS_SOURCE)
        return cls(
            # A clip rides a cadence solve: no cadence, no clips.
            enabled=enabled and policy.enabled,
            min_interval_seconds=float(min_interval_seconds),
            placement_window_seconds=policy.effective_solve_window_seconds(global_window_seconds),
            clip_seconds=policy.effective_classifier_clip_seconds(global_clip_seconds),
            score_pooling=policy.effective_classifier_score_pooling(global_score_pooling),
        )

    @classmethod
    def from_settings(cls, settings) -> ContinuousClassifierClipConfig:
        return cls.from_policy_set(
            settings.detector_family_policy_set(),
            enabled=settings.classifier_continuous_clip_enabled,
            min_interval_seconds=settings.classifier_continuous_clip_min_interval_seconds,
            global_window_seconds=settings.localization_window_seconds,
            global_clip_seconds=settings.classifier_event_clip_seconds,
            global_score_pooling=ClassifierScorePooling(settings.classifier_score_pooling),
        )

    @property
    def score_pooling_request(self) -> ClassifierScorePoolingRequest:
        # Rows are always asked for, as for every non-survey sidecar clip.
        return ClassifierScorePoolingRequest(pooling=self.score_pooling, include_segment_rows=True)


@dataclass(slots=True)
class ContinuousClassifierClipRateLimiter:
    """Which cadence solves get a clip, per cadence gate key."""

    config: ContinuousClassifierClipConfig
    _last_clip_end_ns_by_gate_key: dict[str, int] = field(default_factory=dict)

    def admit(self, gate_key: str, solve_center_time_ns: int) -> ContinuousClassifierClipSpan | None:
        if not self.config.enabled:
            return None
        span = continuous_classifier_clip_span(
            solve_center_time_ns=solve_center_time_ns,
            placement_window_seconds=self.config.placement_window_seconds,
            clip_seconds=self.config.clip_seconds,
        )
        admitted = continuous_classifier_clip_admitted(
            self._last_clip_end_ns_by_gate_key.get(gate_key),
            span.end_ns,
            seconds_to_nanoseconds_half_away_from_zero(self.config.min_interval_seconds),
        )
        if not admitted:
            return None
        self._last_clip_end_ns_by_gate_key[gate_key] = span.end_ns
        return span

    def forget_gate(self, gate_key: str) -> None:
        self._last_clip_end_ns_by_gate_key.pop(gate_key, None)


__all__ = [
    "ContinuousClassifierClipConfig",
    "ContinuousClassifierClipRateLimiter",
    "ContinuousClassifierClipSpan",
    "continuous_classifier_clip_admitted",
    "continuous_classifier_clip_span",
    "seconds_to_nanoseconds_half_away_from_zero",
]
