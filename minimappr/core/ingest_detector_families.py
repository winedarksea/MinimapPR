"""Python ingest detector-family dispatcher (use-case plan 2C): the Python
direct-ingest counterpart of the sidecar's family checks in
``resolve_buffered_manifest_timing_gates`` (``dsp_dispatch_gates.rs``).

Broadband stays exactly as today in ``core/ingest.py`` (absolute RMS gate OR
the noise-floor-relative trigger). Every enabled non-broadband family sees
every frame (its detector keeps state) in sidecar precedence order, impulse
(2A) -> sustained narrowband (2C) -> continuous-source cadence (2D); the
broadband trigger, then earlier families, win a frame. A family's candidate
passes the per-family same-event gate (each family has its own last trigger
and cooldown) before it becomes a ``DetectorFamilyTriggerOpening``. Nothing is
committed here: the caller commits ``opening.trigger`` once the candidate is
enqueued (``IngestProcessor.confirm_trigger``), exactly as for broadband.

Families implement ``IngestDetectorFamily`` (``core/ingest_detector_family_types.py``);
``build_ingest_detector_family_dispatcher`` takes the impulse and
continuous-source implementations as arguments, so the integrator registers
2A's and 2D's classes there.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

from minimappr.api.rust_localization_solve_contract import SolveAttemptKind
from minimappr.core.detector_family_config import DetectorFamily, DetectorFamilyPolicy, DetectorFamilyPolicySet
from minimappr.core.ingest_detector_family_types import (
    DetectorFamilyCandidate,
    IngestDetectorFamily,
    IngestDetectorFamilyFrame,
)
from minimappr.core.ingest_same_event_gate import IngestTrigger, SameEventTriggerGate
from minimappr.core.sustained_narrowband_ingest_family import (
    SustainedNarrowbandIngestFamily,
    SustainedNarrowbandSolveWindow,
    sustained_narrowband_detector_configuration,
    sustained_narrowband_solve_window,
)

# Same mapping as Rust `LocalizationTriggerSource::attempt_kind`.
DETECTOR_FAMILY_ATTEMPT_KIND: dict[DetectorFamily, str] = {
    DetectorFamily.IMPULSE: SolveAttemptKind.EVENT_TRIGGER_IMPULSE.value,
    DetectorFamily.SUSTAINED_NARROWBAND: SolveAttemptKind.EVENT_TRIGGER_SUSTAINED_NARROWBAND.value,
    DetectorFamily.CONTINUOUS_SOURCE: SolveAttemptKind.CONTINUOUS_SOURCE_CADENCE.value,
}

# The sidecar's order: `broadband.or(impulse).or(sustained).or(cadence)`.
DETECTOR_FAMILY_PRECEDENCE: tuple[DetectorFamily, ...] = (
    DetectorFamily.IMPULSE,
    DetectorFamily.SUSTAINED_NARROWBAND,
    DetectorFamily.CONTINUOUS_SOURCE,
)


class DetectorFamilyRegistrationError(ValueError):
    """A family is enabled without an implementation, or registered twice."""


@dataclass(frozen=True, slots=True)
class DetectorFamilyTriggerOpening:
    """A family solve to enqueue: commit ``trigger`` (and the family) once it
    is enqueued. ``trigger`` is None for a continuous-source cadence solve,
    which bypasses the same-event gate (plan 2D)."""

    candidate: DetectorFamilyCandidate
    trigger: IngestTrigger | None
    policy: DetectorFamilyPolicy

    @property
    def detector_family(self) -> DetectorFamily:
        return self.candidate.detector_family

    @property
    def may_start_track(self) -> bool:
        return self.policy.may_start_track

    @property
    def attempt_kind(self) -> str:
        """The provenance attempt kind of this family's solve."""
        return DETECTOR_FAMILY_ATTEMPT_KIND[self.candidate.detector_family]

    def solve_window(
        self, *, event_span_seconds: float, node_local_window_seconds: float, max_buffer_seconds: float
    ) -> SustainedNarrowbandSolveWindow:
        """Where the solve reads. A span (sustained call): the call plus the
        layout's cross-node padding (``sustained_narrowband_solve_window``).
        A point family: the policy's window (or the node-local one) plus the
        same padding, centred on the candidate's event time."""
        candidate = self.candidate
        if candidate.span_start_ns is not None and candidate.span_end_ns is not None:
            return sustained_narrowband_solve_window(
                span_start_ns=candidate.span_start_ns,
                span_end_ns=candidate.span_end_ns,
                policy=self.policy,
                event_span_seconds=event_span_seconds,
                node_local_window_seconds=node_local_window_seconds,
                max_buffer_seconds=max_buffer_seconds,
            )
        padding_seconds = max(0.0, event_span_seconds - node_local_window_seconds)
        window_seconds = self.policy.effective_solve_window_seconds(node_local_window_seconds) + padding_seconds
        return SustainedNarrowbandSolveWindow(
            center_time_ns=candidate.event_time_ns, window_seconds=min(window_seconds, max_buffer_seconds)
        )


class IngestDetectorFamilyDispatcher:
    def __init__(
        self,
        *,
        policy_set: DetectorFamilyPolicySet,
        same_event_gate: SameEventTriggerGate,
        families: Sequence[IngestDetectorFamily],
    ) -> None:
        by_family: dict[DetectorFamily, IngestDetectorFamily] = {}
        for family in families:
            if family.detector_family not in DETECTOR_FAMILY_PRECEDENCE:
                raise DetectorFamilyRegistrationError(f"{family.detector_family} is not a dispatchable family")
            if family.detector_family in by_family:
                raise DetectorFamilyRegistrationError(f"{family.detector_family} registered twice")
            by_family[family.detector_family] = family
        self._policy_set = policy_set
        self._same_event_gate = same_event_gate
        self._families = [by_family[family] for family in DETECTOR_FAMILY_PRECEDENCE if family in by_family]

    @property
    def has_families(self) -> bool:
        return bool(self._families)

    def family(self, detector_family: DetectorFamily) -> IngestDetectorFamily | None:
        return next((family for family in self._families if family.detector_family is detector_family), None)

    def observe_frame(
        self, frame: IngestDetectorFamilyFrame, *, broadband_triggered: bool
    ) -> DetectorFamilyTriggerOpening | None:
        """Feeds the frame to every family; returns the first admitted
        opening unless broadband already triggered on this frame."""
        opening: DetectorFamilyTriggerOpening | None = None
        frame = dataclasses.replace(
            frame, broadband_triggered=broadband_triggered, earlier_solve_opened=broadband_triggered
        )
        for family in self._families:
            if opening is not None and not frame.earlier_solve_opened:
                frame = dataclasses.replace(frame, earlier_solve_opened=True)
            candidate = family.observe_frame(frame)
            if family.detector_family is DetectorFamily.SUSTAINED_NARROWBAND and isinstance(
                family, SustainedNarrowbandIngestFamily
            ):
                frame = dataclasses.replace(frame, sustained_narrowband_call_open=family.call_is_open(None))
            if candidate is None or opening is not None or broadband_triggered:
                continue
            opening = self._admit(frame, candidate)
        return opening

    def commit(self, opening: DetectorFamilyTriggerOpening) -> None:
        """The opening's solve was enqueued: the family starts its own cooldown.
        The same-event gate commit is the caller's (``opening.trigger``)."""
        family = self.family(opening.detector_family)
        if family is not None:
            family.commit(opening.candidate)

    def forget_node(self, node_id: str) -> None:
        for family in self._families:
            family.forget_node(node_id)

    def _admit(
        self, frame: IngestDetectorFamilyFrame, candidate: DetectorFamilyCandidate
    ) -> DetectorFamilyTriggerOpening | None:
        policy = self._policy_set.policy(candidate.detector_family)
        if candidate.detector_family is DetectorFamily.CONTINUOUS_SOURCE:
            # The cadence bypasses the event cooldown by design (plan 2D).
            return DetectorFamilyTriggerOpening(candidate=candidate, trigger=None, policy=policy)
        trigger = self._same_event_gate.trigger_for(
            event_time_ns=candidate.event_time_ns,
            node_id=frame.node_id,
            node_position_m=frame.node_position_m,
            time_quality=frame.time_quality,
            detector_family=candidate.detector_family,
            span_start_ns=candidate.span_start_ns,
            span_end_ns=candidate.span_end_ns,
            span_reached_max_solve_seconds=candidate.span_reached_max_solve_seconds,
        )
        if self._same_event_gate.is_same_event_as_last(trigger):
            return None
        return DetectorFamilyTriggerOpening(candidate=candidate, trigger=trigger, policy=policy)


def build_ingest_detector_family_dispatcher(
    settings,
    same_event_gate: SameEventTriggerGate,
    *,
    impulse_family: IngestDetectorFamily | None = None,
    continuous_source_family: IngestDetectorFamily | None = None,
) -> IngestDetectorFamilyDispatcher:
    """The dispatcher for the enabled families. Registration points: the
    integrator passes 2A's impulse family and 2D's continuous-source family;
    an enabled family without an implementation is an error (a flag that
    silently does nothing would read as a failed gate)."""
    from minimappr.core.detector_family_settings import detector_family_policy_set_from_settings

    policy_set = detector_family_policy_set_from_settings(settings)
    families: list[IngestDetectorFamily] = []
    for detector_family, implementation in (
        (DetectorFamily.IMPULSE, impulse_family),
        (DetectorFamily.CONTINUOUS_SOURCE, continuous_source_family),
    ):
        if not policy_set.is_enabled(detector_family):
            continue
        if implementation is None:
            raise DetectorFamilyRegistrationError(f"{detector_family} is enabled but has no ingest implementation")
        families.append(implementation)
    if policy_set.is_enabled(DetectorFamily.SUSTAINED_NARROWBAND):
        families.append(
            SustainedNarrowbandIngestFamily(
                sustained_narrowband_detector_configuration(policy_set.policy(DetectorFamily.SUSTAINED_NARROWBAND))
            )
        )
    return IngestDetectorFamilyDispatcher(policy_set=policy_set, same_event_gate=same_event_gate, families=families)


def solve_window_center_and_seconds(window: SustainedNarrowbandSolveWindow) -> tuple[int, float]:
    """(center_time_ns, window_seconds) for ``_await_window_coverage`` /
    ``get_synchronized_window`` in place of the candidate's event time and
    event span."""
    return int(window.center_time_ns), float(window.window_seconds)


__all__ = [
    "DETECTOR_FAMILY_ATTEMPT_KIND",
    "DETECTOR_FAMILY_PRECEDENCE",
    "DetectorFamilyCandidate",
    "DetectorFamilyRegistrationError",
    "DetectorFamilyTriggerOpening",
    "IngestDetectorFamily",
    "IngestDetectorFamilyDispatcher",
    "IngestDetectorFamilyFrame",
    "build_ingest_detector_family_dispatcher",
    "solve_window_center_and_seconds",
]
