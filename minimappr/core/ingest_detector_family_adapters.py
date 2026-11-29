"""Registers plan 2A's impulse family and plan 2D's continuous-source cadence
with the Python ingest family dispatcher (``core/ingest_detector_families.py``,
plan 2C) through the ``IngestDetectorFamily`` protocol, so Python direct
ingest has one family path (Wave 2 integration).

- ``ImpulseIngestFamily`` wraps ``ImpulseDetectorFamily``: it opens on the
  relative trigger's short-block sub-decision the ingest frame carries, the
  candidate's event time is the onset-centred solve centre and it carries the
  event classifier clip; ``commit`` starts the family's per-node cooldown.
- ``ContinuousSourceIngestFamily`` wraps ``IngestContinuousSourceCadence``
  with the sidecar's open rule: the broadband level condition (cooldown
  ignored) or a sustained-narrowband call open on any node; a solve opened
  on the frame by broadband or an earlier family re-phases the grid. A due solve is centred on the
  newest ``solve_window_seconds`` of audio (the sidecar places it the same way).

``build_python_ingest_detector_family_dispatcher`` builds the dispatcher with
both registered, from Settings.
"""

from __future__ import annotations

from minimappr.core.continuous_source_cadence import (
    CONTINUOUS_SOURCE_SITE_GATE_KEY,
    IngestContinuousSourceCadence,
    continuous_source_cadence_solve_center_time_ns,
)
from minimappr.core.detector_family_config import DetectorFamily
from minimappr.core.impulse_detector_family import (
    ImpulseDetectorFamily,
    ImpulseFamilyOpening,
    ImpulseFamilyParameters,
    seconds_to_nanoseconds,
)
from minimappr.core.ingest_detector_families import (
    IngestDetectorFamilyDispatcher,
    build_ingest_detector_family_dispatcher,
)
from minimappr.core.ingest_detector_family_types import DetectorFamilyCandidate, IngestDetectorFamilyFrame
from minimappr.core.ingest_same_event_gate import SameEventTriggerGate


class ImpulseIngestFamily:
    """``IngestDetectorFamily`` for ``impulse``."""

    detector_family = DetectorFamily.IMPULSE

    def __init__(self, family: ImpulseDetectorFamily) -> None:
        self._family = family

    def observe_frame(self, frame: IngestDetectorFamilyFrame) -> DetectorFamilyCandidate | None:
        sample_count = frame.channels.shape[1]
        if sample_count == 0:
            return None
        frame_start_ns = frame.frame_end_time_ns - seconds_to_nanoseconds(sample_count / frame.sample_rate_hz)
        opening = self._family.evaluate(
            frame.node_id,
            frame.relative_trigger_observation,
            frame.channels,
            frame.sample_rate_hz,
            frame_start_ns,
        )
        if opening is None:
            return None
        return DetectorFamilyCandidate(
            detector_family=self.detector_family,
            event_time_ns=opening.solve_center_time_ns,
            classifier_clip_start_ns=opening.classifier_clip_start_ns,
            classifier_clip_end_ns=opening.classifier_clip_end_ns,
            family_evidence=opening,
        )

    def commit(self, candidate: DetectorFamilyCandidate) -> None:
        if not isinstance(candidate.family_evidence, ImpulseFamilyOpening):
            raise TypeError("an impulse candidate must carry its ImpulseFamilyOpening")
        self._family.commit(candidate.family_evidence)

    def forget_node(self, node_id: str) -> None:
        self._family.forget_node(node_id)


class ContinuousSourceIngestFamily:
    """``IngestDetectorFamily`` for ``continuous_source`` (site-wide cadence,
    as Python ingest keeps one site-wide trigger cooldown)."""

    detector_family = DetectorFamily.CONTINUOUS_SOURCE

    def __init__(self, cadence: IngestContinuousSourceCadence, *, solve_window_seconds: float) -> None:
        if not solve_window_seconds > 0.0:
            raise ValueError(f"continuous-source solve_window_seconds must be > 0, got {solve_window_seconds}")
        self._cadence = cadence
        self._solve_window_seconds = solve_window_seconds

    def observe_frame(self, frame: IngestDetectorFamilyFrame) -> DetectorFamilyCandidate | None:
        due = self._cadence.observe_frame(
            gate_key=CONTINUOUS_SOURCE_SITE_GATE_KEY,
            audio_end_ns=frame.frame_end_time_ns,
            trigger_open_evidence=frame.broadband_level_open or frame.sustained_narrowband_call_open,
            other_solve_opened=frame.earlier_solve_opened,
        )
        if not due:
            return None
        return DetectorFamilyCandidate(
            detector_family=self.detector_family,
            event_time_ns=continuous_source_cadence_solve_center_time_ns(
                frame.frame_end_time_ns, self._solve_window_seconds
            ),
        )

    def commit(self, candidate: DetectorFamilyCandidate) -> None:
        """The scheduler already advanced its grid when the solve fell due."""
        del candidate

    def forget_node(self, node_id: str) -> None:
        """The cadence is site-wide; one node leaving does not close it."""
        del node_id


def build_python_ingest_detector_family_dispatcher(
    settings, same_event_gate: SameEventTriggerGate
) -> IngestDetectorFamilyDispatcher:
    """The Python ingest dispatcher with every enabled family registered."""
    policy_set = settings.detector_family_policy_set()
    impulse_family = (
        ImpulseIngestFamily(ImpulseDetectorFamily(ImpulseFamilyParameters.from_settings(settings)))
        if policy_set.is_enabled(DetectorFamily.IMPULSE)
        else None
    )
    cadence = IngestContinuousSourceCadence.from_policy_set(policy_set)
    continuous_source_family = (
        None
        if cadence is None
        else ContinuousSourceIngestFamily(
            cadence,
            solve_window_seconds=policy_set.policy(DetectorFamily.CONTINUOUS_SOURCE).effective_solve_window_seconds(
                settings.localization_window_seconds
            ),
        )
    )
    return build_ingest_detector_family_dispatcher(
        settings,
        same_event_gate,
        impulse_family=impulse_family,
        continuous_source_family=continuous_source_family,
    )
