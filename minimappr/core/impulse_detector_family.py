"""Impulse detector family on the Python direct ingest path (use-case plan 2A,
flag ``localization_impulse_family_enabled``, default off). Mirror of the
sidecar's ``dsp_impulse_detector_family.rs``; both read
``tests/fixtures/impulse_detector_family_cases.json``.

A gunshot or chip 12-30 ms long is diluted by its frame's quiet remainder, so
the frame decision misses it while its loudest short block stands far above
the node floor. The family opens on the short-block sub-decision
(``core/short_block_excess_decision.py``) when the frame decision did not
fire (a frame that fired is the broadband trigger's, which wins a tie; a
loud sustained call therefore never spawns impulse solves). Each node has its
own family cooldown (``cooldown_seconds``, 0.2 s built in: a volley's shots
are 0.1-0.3 s apart) between trigger-frame ends, independent of the broadband
cooldown.

An opening carries everything downstream needs:
- the onset (first short block reaching the block bar) and the solve window
  placed by the family's ``solve_span_policy``: ``onset_centred`` centres the
  tight ``solve_window_seconds`` (40 ms) on the onset, so the transient is not
  diluted by a long window of noise; ``fixed_window`` starts the window at the
  onset (the broadband placement);
- the event classifier clip bounds (``classifier_clip_seconds`` from
  ``classifier_clip_pre_onset_seconds`` before the onset, the sidecar's
  ``event_classifier_clip_bounds`` rounding) and the score pooling
  (``max_over_frames``: a 30 ms shot must not be averaged over its clip).
  Detections from an impulse solve carry the clip bounds in their features
  (``impulse_detection_features``) so scorers see a real clip span.

Interface (the Python family dispatcher, ``core/ingest_detector_families.py``,
calls it once per frame after the relative trigger observed that frame):

    family = ImpulseDetectorFamily(ImpulseFamilyParameters.from_settings(settings))
    observation = relative_trigger.observe_with_decision(node, frame_rms, frame_s, peak_block_rms)
    opening = family.evaluate(node, observation, processed_frame, sample_rate_hz, frame_start_ns)
    if opening is not None and <the solve was enqueued>:
        family.commit(opening)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.core.detector_family_config import DetectorFamily, DetectorFamilyPolicy, SolveSpanPolicy
from minimappr.core.ingest_relative_trigger import RelativeTriggerObservation, short_block_samples
from minimappr.core.onset_cluster_classifier_clip import ClassifierClipKind, OnsetClusterClassifierClipPlan
from minimappr.core.short_block_excess_decision import ShortBlockExcessDecision, short_block_onset_offset_seconds

NANOSECONDS_PER_SECOND = 1_000_000_000
# Feature keys an impulse solve's detection carries (classifier clip span on
# the packet clock, and the family), read by the long-range ladder scorer.
DETECTOR_FAMILY_FEATURE_KEY = "detector_family"
CLASSIFIER_CLIP_START_FEATURE_KEY = "classifier_clip_start_ns"
CLASSIFIER_CLIP_END_FEATURE_KEY = "classifier_clip_end_ns"
CLASSIFIER_CLIP_KIND_FEATURE_KEY = "classifier_clip_kind"
CLASSIFIER_SCORE_POOLING_FEATURE_KEY = "classifier_score_pooling"


def seconds_to_nanoseconds(seconds: float) -> int:
    # Round half away from zero like the sidecar's `(s * 1e9).round()`.
    scaled = seconds * NANOSECONDS_PER_SECOND
    return int(np.sign(scaled) * np.floor(abs(scaled) + 0.5))


def onset_to_solve_center_seconds(solve_span_policy: SolveSpanPolicy, solve_window_seconds: float) -> float:
    """Seconds from the onset to the impulse solve window's centre."""
    if solve_span_policy is SolveSpanPolicy.ONSET_CENTRED:
        return 0.0
    if solve_span_policy is SolveSpanPolicy.FIXED_WINDOW:
        return 0.5 * solve_window_seconds
    raise ValueError(f"the impulse family cannot use solve_span_policy {solve_span_policy.value!r} (no trigger close)")


@dataclass(frozen=True, slots=True)
class ImpulseFamilyParameters:
    """The impulse policy resolved against the global Settings it inherits from."""

    solve_span_policy: SolveSpanPolicy
    solve_window_seconds: float
    cooldown_seconds: float
    classifier_clip_seconds: float
    classifier_clip_pre_onset_seconds: float
    classifier_score_pooling: ClassifierScorePooling
    short_block_seconds: float

    def __post_init__(self) -> None:
        onset_to_solve_center_seconds(self.solve_span_policy, self.solve_window_seconds)
        for name in ("solve_window_seconds", "classifier_clip_seconds", "short_block_seconds"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"impulse family {name} must be > 0, got {getattr(self, name)}")
        if self.cooldown_seconds < 0.0:
            raise ValueError(f"impulse family cooldown_seconds must be >= 0, got {self.cooldown_seconds}")

    @classmethod
    def from_policy(
        cls,
        policy: DetectorFamilyPolicy,
        *,
        global_window_seconds: float,
        global_cooldown_seconds: float,
        global_clip_seconds: float,
        global_clip_pre_onset_seconds: float,
        global_score_pooling: ClassifierScorePooling,
        short_block_seconds: float,
    ) -> ImpulseFamilyParameters:
        return cls(
            solve_span_policy=policy.solve_span_policy,
            solve_window_seconds=policy.effective_solve_window_seconds(global_window_seconds),
            cooldown_seconds=policy.effective_cooldown_seconds(global_cooldown_seconds),
            classifier_clip_seconds=policy.effective_classifier_clip_seconds(global_clip_seconds),
            classifier_clip_pre_onset_seconds=policy.effective_classifier_clip_pre_onset_seconds(
                global_clip_pre_onset_seconds
            ),
            classifier_score_pooling=policy.effective_classifier_score_pooling(global_score_pooling),
            short_block_seconds=short_block_seconds,
        )

    @classmethod
    def from_settings(cls, settings) -> ImpulseFamilyParameters:
        """Python ingest's globals: ``localization_window_seconds``,
        ``trigger_cooldown_seconds``, ``classifier_event_clip_*``,
        ``classifier_score_pooling`` and ``trigger_short_block_seconds``."""
        return cls.from_policy(
            settings.detector_family_policy_set().policy(DetectorFamily.IMPULSE),
            global_window_seconds=settings.localization_window_seconds,
            global_cooldown_seconds=settings.trigger_cooldown_seconds,
            global_clip_seconds=settings.classifier_event_clip_seconds,
            global_clip_pre_onset_seconds=settings.classifier_event_clip_pre_onset_seconds,
            global_score_pooling=ClassifierScorePooling(settings.classifier_score_pooling),
            short_block_seconds=settings.trigger_short_block_seconds,
        )

    def classifier_clip_plan(self) -> OnsetClusterClassifierClipPlan:
        return OnsetClusterClassifierClipPlan(
            kind=ClassifierClipKind.EVENT,
            clip_seconds=self.classifier_clip_seconds,
            pre_onset_seconds=self.classifier_clip_pre_onset_seconds,
        )


@dataclass(frozen=True, slots=True)
class ImpulseFamilyOpening:
    """An impulse trigger: where its solve and classifier clip lie."""

    node_id: str
    # End of the frame that fired: the family cooldown runs on trigger-frame
    # ends, as the sidecar's dispatch gate does.
    trigger_frame_end_ns: int
    onset_time_ns: int
    solve_center_time_ns: int
    solve_window_seconds: float
    classifier_clip_start_ns: int
    classifier_clip_end_ns: int
    classifier_score_pooling: ClassifierScorePooling
    short_block: ShortBlockExcessDecision


def impulse_family_opens(observation: RelativeTriggerObservation | None) -> bool:
    """The sub-decision opens the family: the block fired and the frame did not."""
    return observation is not None and observation.short_block_fired and not observation.frame_triggered


def impulse_detection_features(opening: ImpulseFamilyOpening) -> dict[str, object]:
    """Features an impulse solve's detection carries (merge into the classification features)."""
    return {
        DETECTOR_FAMILY_FEATURE_KEY: DetectorFamily.IMPULSE.value,
        CLASSIFIER_CLIP_KIND_FEATURE_KEY: ClassifierClipKind.EVENT.value,
        CLASSIFIER_CLIP_START_FEATURE_KEY: opening.classifier_clip_start_ns,
        CLASSIFIER_CLIP_END_FEATURE_KEY: opening.classifier_clip_end_ns,
        CLASSIFIER_SCORE_POOLING_FEATURE_KEY: opening.classifier_score_pooling.value,
    }


class ImpulseDetectorFamily:
    """Per-node impulse trigger with its own cooldown. Pure: no I/O, O(frame)."""

    def __init__(self, parameters: ImpulseFamilyParameters) -> None:
        self._parameters = parameters
        self._clip_plan = parameters.classifier_clip_plan()
        self._last_committed_frame_end_ns_by_node: dict[str, int] = {}

    @property
    def parameters(self) -> ImpulseFamilyParameters:
        return self._parameters

    def evaluate(
        self,
        node_id: str,
        observation: RelativeTriggerObservation | None,
        channels_first: np.ndarray,
        sample_rate_hz: float,
        frame_start_ns: int,
    ) -> ImpulseFamilyOpening | None:
        """The opening this frame makes, without starting the cooldown."""
        if not impulse_family_opens(observation):
            return None
        onset_offset_seconds = short_block_onset_offset_seconds(
            channels_first,
            sample_rate_hz,
            short_block_samples(sample_rate_hz, self._parameters.short_block_seconds),
            observation.short_block.trigger_level_rms,
        )
        return self.evaluate_evidence(
            node_id, observation, onset_offset_seconds, frame_start_ns, channels_first.shape[1] / sample_rate_hz
        )

    def evaluate_evidence(
        self,
        node_id: str,
        observation: RelativeTriggerObservation | None,
        onset_offset_seconds: float | None,
        frame_start_ns: int,
        frame_seconds: float,
    ) -> ImpulseFamilyOpening | None:
        """``evaluate`` once the onset is located (the sidecar's evidence shape)."""
        if not impulse_family_opens(observation) or onset_offset_seconds is None:
            return None
        frame_end_ns = frame_start_ns + seconds_to_nanoseconds(frame_seconds)
        last_frame_end_ns = self._last_committed_frame_end_ns_by_node.get(node_id)
        cooldown_ns = seconds_to_nanoseconds(self._parameters.cooldown_seconds)
        if last_frame_end_ns is not None and abs(frame_end_ns - last_frame_end_ns) < cooldown_ns:
            return None
        onset_time_ns = frame_start_ns + seconds_to_nanoseconds(onset_offset_seconds)
        parameters = self._parameters
        clip_start_ns, clip_end_ns = self._clip_plan.window_bounds_ns(onset_time_ns, onset_time_ns)
        return ImpulseFamilyOpening(
            node_id=node_id,
            trigger_frame_end_ns=frame_end_ns,
            onset_time_ns=onset_time_ns,
            solve_center_time_ns=onset_time_ns
            + seconds_to_nanoseconds(
                onset_to_solve_center_seconds(parameters.solve_span_policy, parameters.solve_window_seconds)
            ),
            solve_window_seconds=parameters.solve_window_seconds,
            classifier_clip_start_ns=clip_start_ns,
            classifier_clip_end_ns=clip_end_ns,
            classifier_score_pooling=parameters.classifier_score_pooling,
            short_block=observation.short_block,
        )

    def commit(self, opening: ImpulseFamilyOpening) -> None:
        """Starts the node's family cooldown; call once the impulse solve is enqueued."""
        self._last_committed_frame_end_ns_by_node[opening.node_id] = opening.trigger_frame_end_ns

    def forget_node(self, node_id: str) -> None:
        self._last_committed_frame_end_ns_by_node.pop(node_id, None)
