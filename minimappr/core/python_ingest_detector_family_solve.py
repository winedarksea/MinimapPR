"""What a detector-family opening changes in a Python-ingest solve
(Wave 2 integration of plans 2A/2C/2D; called from ``FusionNode._localize_candidate``).

- Solve window: a sustained call reads its open..close span, a point family
  (impulse, continuous source) its policy's window, each plus the layout's
  cross-node padding (``DetectorFamilyTriggerOpening.solve_window``), centred
  where the family says (the sidecar's ``family_event_solve_window_placement``
  and ``take_sustained_narrowband_solve_window``).
- Classifier clip: a family candidate carrying an event clip (impulse) is
  classified over that clip with the family's score pooling (a 30 ms shot is
  not averaged over its clip: ``max_over_frames``), and its detection carries
  the clip span (``impulse_detection_features``; the 0F scorer reads it).
- Sensors: a sustained call solves over every covered sensor (no broadband
  energy selection), as on the sidecar.
- Cadence: a continuous-source cadence solve updates tracks; it is not
  classified over its own window (no helper load: plan 2D H3). Since 3E, with
  ``classifier_continuous_clip_enabled``, a rate-limited cadence solve is
  classified over a continuous clip instead
  (``python_ingest_continuous_classifier_clip.py``).
"""

from __future__ import annotations

import dataclasses

from minimappr.classifiers.score_pooling import ClassifierScorePoolingRequest
from minimappr.core.detector_family_config import DetectorFamily
from minimappr.core.fusion_stage_carriers import EventCandidate
from minimappr.core.impulse_detector_family import ImpulseFamilyOpening, impulse_detection_features
from minimappr.core.ingest_detector_families import solve_window_center_and_seconds
from minimappr.core.localization_event_timing import DerivedEventTiming

_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclasses.dataclass(frozen=True, slots=True)
class ClassifierClipSpan:
    start_ns: int
    end_ns: int

    @property
    def center_time_ns(self) -> int:
        return self.start_ns + (self.end_ns - self.start_ns) // 2

    @property
    def seconds(self) -> float:
        return (self.end_ns - self.start_ns) / _NANOSECONDS_PER_SECOND


def candidate_is_continuous_source_cadence(candidate: EventCandidate) -> bool:
    opening = candidate.detector_family_opening
    return opening is not None and opening.detector_family is DetectorFamily.CONTINUOUS_SOURCE


def family_solve_reads_every_covered_sensor(candidate: EventCandidate) -> bool:
    """A sustained-narrowband solve keeps every covered sensor, as the
    sidecar's does (it has no per-sensor energy selection). Its detector
    already judged the call in band; a 3-6 dB in-band howl sits under the
    broadband per-sensor energy threshold on every mic, and the fallback's
    global top-N then picks one node's mics, so the call that exists to give a
    cross-node solve got none without ``localization_cross_node_admission_enabled``."""
    opening = candidate.detector_family_opening
    return opening is not None and opening.detector_family is DetectorFamily.SUSTAINED_NARROWBAND


def family_node_local_window_seconds(candidate: EventCandidate, default_window_seconds: float) -> float:
    """The node-local window the solve's event timing derives from: a point
    family's own window (impulse 0.04 s, continuous source 0.25 s), so its
    cross-node padding and coverage cap follow that window as the sidecar's
    ``derived_event_timing_for_node_local_window`` does; else the global one
    (broadband, and a sustained call, whose span replaces the window). A
    broadband trigger on a wide array brings its own."""
    if candidate.wide_array_solve_window is not None:
        return candidate.wide_array_solve_window.window_seconds
    opening = candidate.detector_family_opening
    if opening is None or opening.candidate.span_start_ns is not None:
        return default_window_seconds
    return opening.policy.effective_solve_window_seconds(default_window_seconds)


def family_solve_window(
    candidate: EventCandidate,
    *,
    event_timing: DerivedEventTiming,
    node_local_window_seconds: float,
    max_buffer_seconds: float,
) -> tuple[int, DerivedEventTiming]:
    """(solve centre, event timing with the family's span); unchanged for broadband."""
    opening = candidate.detector_family_opening
    if opening is None:
        return candidate.event_time_ns, event_timing
    center_time_ns, window_seconds = solve_window_center_and_seconds(
        opening.solve_window(
            event_span_seconds=event_timing.event_span_seconds,
            node_local_window_seconds=node_local_window_seconds,
            max_buffer_seconds=max_buffer_seconds,
        )
    )
    return center_time_ns, dataclasses.replace(event_timing, event_span_seconds=window_seconds)


def family_classifier_clip_span(candidate: EventCandidate) -> ClassifierClipSpan | None:
    opening = candidate.detector_family_opening
    if opening is None:
        return None
    family_candidate = opening.candidate
    if family_candidate.classifier_clip_start_ns is None or family_candidate.classifier_clip_end_ns is None:
        return None
    if family_candidate.classifier_clip_end_ns <= family_candidate.classifier_clip_start_ns:
        raise ValueError("a family classifier clip must end after it starts")
    return ClassifierClipSpan(
        start_ns=int(family_candidate.classifier_clip_start_ns), end_ns=int(family_candidate.classifier_clip_end_ns)
    )


def family_classification_features(candidate: EventCandidate) -> dict[str, object]:
    """Features the family solve's detection carries (impulse: its clip span)."""
    opening = candidate.detector_family_opening
    if opening is None or not isinstance(opening.candidate.family_evidence, ImpulseFamilyOpening):
        return {}
    return impulse_detection_features(opening.candidate.family_evidence)


def family_classification_score_pooling_request(candidate: EventCandidate) -> ClassifierScorePoolingRequest | None:
    """The family's pooling for its event clip (None: the pipeline default)."""
    opening = candidate.detector_family_opening
    if opening is None or not isinstance(opening.candidate.family_evidence, ImpulseFamilyOpening):
        return None
    return ClassifierScorePoolingRequest(
        pooling=opening.candidate.family_evidence.classifier_score_pooling, include_segment_rows=True
    )
