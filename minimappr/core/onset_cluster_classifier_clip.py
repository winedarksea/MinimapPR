"""Classifier clip bounds for onset-SRP cluster products (use-case plan 1G).

The 30 s sibling-cluster trap: the onset stage built each cluster's clip as a
`classification_window_seconds` (30 s) window ending at
`min(onset + 30 s, analysis span end)`. The analysis span ends ~1-2 s after the
trigger, so every sibling cluster of one analysis window got the *same* 30 s
clip ending at the span end, holding mostly earlier calls of other birds. The
labels of sibling birds could not differ except through attribution.

With `classifier_event_clip_enabled` the clip is per event instead: it starts
`pre_onset` before the cluster's own onset and lasts the detector family's
`classifier_clip_seconds` (`None` in the family policy = the global
`classifier_event_clip_*` Settings), the same rule the sidecar's
`dsp_event_classifier_clip.rs` applies. Flag off keeps the survey clip exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from minimappr.core.detector_family_config import DetectorFamily, DetectorFamilyPolicySet

NANOSECONDS_PER_SECOND = 1_000_000_000
# Bird gate contract (0D): which clip labelled a Python-direct detection.
CLASSIFIER_CLIP_KIND_FEATURE_KEY = "classifier_clip_kind"


class ClassifierClipKind(StrEnum):
    # Short clip anchored at one event's onset.
    EVENT = "event"
    # Long window ending at the analysis span end (the legacy onset-stage clip).
    SURVEY = "survey"


@dataclass(frozen=True, slots=True)
class OnsetClusterClassifierClipPlan:
    kind: ClassifierClipKind
    clip_seconds: float
    # Event: lead before the onset. Survey: the onset frame pre-roll.
    pre_onset_seconds: float

    def __post_init__(self) -> None:
        if not self.clip_seconds > 0.0:
            raise ValueError(f"classifier clip must be > 0 s, got {self.clip_seconds}")
        if self.pre_onset_seconds < 0.0:
            raise ValueError(f"classifier clip pre-onset must be >= 0 s, got {self.pre_onset_seconds}")
        # A lead as long as the clip would classify only audio before the call.
        if self.kind is ClassifierClipKind.EVENT and self.pre_onset_seconds >= self.clip_seconds:
            raise ValueError(
                f"event clip pre-onset ({self.pre_onset_seconds} s) must be < clip length ({self.clip_seconds} s)"
            )

    def _seconds_to_ns(self, seconds: float) -> int:
        # Event clips round to the nearest ns like the sidecar's `seconds_to_ns`
        # (shared fixture tests/fixtures/event_classifier_clip_bounds_cases.json);
        # the survey clip keeps the legacy truncation so flag-off bounds are unchanged.
        scaled = seconds * NANOSECONDS_PER_SECOND
        return round(scaled) if self.kind is ClassifierClipKind.EVENT else int(scaled)

    @property
    def clip_nanoseconds(self) -> int:
        return self._seconds_to_ns(self.clip_seconds)

    def window_bounds_ns(self, onset_ns: int, analysis_span_end_ns: int) -> tuple[int, int]:
        """`(start_ns, end_ns)` of the clip; `end - start` is always the clip length.

        An event clip may end after the analysis span (the caller waits for that
        audio); the survey clip is capped at the span end as before.
        """
        start_ns = onset_ns - self._seconds_to_ns(self.pre_onset_seconds)
        end_ns = start_ns + self.clip_nanoseconds
        if self.kind is ClassifierClipKind.SURVEY:
            end_ns = min(end_ns, analysis_span_end_ns)
        return end_ns - self.clip_nanoseconds, end_ns


def survey_classifier_clip_plan(
    *, survey_window_seconds: float, survey_pre_roll_seconds: float
) -> OnsetClusterClassifierClipPlan:
    return OnsetClusterClassifierClipPlan(
        kind=ClassifierClipKind.SURVEY,
        clip_seconds=survey_window_seconds,
        pre_onset_seconds=survey_pre_roll_seconds,
    )


def onset_cluster_classifier_clip_plan(
    *,
    event_clip_enabled: bool,
    family_policy_set: DetectorFamilyPolicySet | None,
    family: DetectorFamily,
    global_event_clip_seconds: float,
    global_event_clip_pre_onset_seconds: float,
    survey_window_seconds: float,
    survey_pre_roll_seconds: float,
) -> OnsetClusterClassifierClipPlan:
    if not event_clip_enabled:
        return survey_classifier_clip_plan(
            survey_window_seconds=survey_window_seconds, survey_pre_roll_seconds=survey_pre_roll_seconds
        )
    if family_policy_set is None:
        raise ValueError("event classifier clips need the resolved detector family policies")
    policy = family_policy_set.policy(family)
    return OnsetClusterClassifierClipPlan(
        kind=ClassifierClipKind.EVENT,
        clip_seconds=policy.effective_classifier_clip_seconds(global_event_clip_seconds),
        pre_onset_seconds=policy.effective_classifier_clip_pre_onset_seconds(global_event_clip_pre_onset_seconds),
    )


def onset_cluster_classifier_clip_plan_from_settings(
    settings,
    *,
    survey_window_seconds: float,
    survey_pre_roll_seconds: float,
    family: DetectorFamily = DetectorFamily.BROADBAND,
) -> OnsetClusterClassifierClipPlan:
    """Onset clusters come from the broadband trigger today; other families pass theirs.

    Flag off never resolves the family policies, so the survey path cannot fail on them.
    """
    event_clip_enabled = bool(settings.classifier_event_clip_enabled)
    return onset_cluster_classifier_clip_plan(
        event_clip_enabled=event_clip_enabled,
        family_policy_set=settings.detector_family_policy_set() if event_clip_enabled else None,
        family=family,
        global_event_clip_seconds=settings.classifier_event_clip_seconds,
        global_event_clip_pre_onset_seconds=settings.classifier_event_clip_pre_onset_seconds,
        survey_window_seconds=survey_window_seconds,
        survey_pre_roll_seconds=survey_pre_roll_seconds,
    )
