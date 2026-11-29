"""The contract between the Python ingest detector-family dispatcher
(``core/ingest_detector_families.py``) and each family (plan 2C).

Kept apart from the dispatcher so a family module (impulse 2A, sustained
narrowband 2C, continuous-source cadence 2D) imports only these types, never
the dispatcher that imports it.

A family sees every frame of every node while it is enabled (its detector
keeps state) and proposes at most one ``DetectorFamilyCandidate`` per frame.
It never commits anything: the dispatcher runs the per-family same-event
gate (``core/ingest_same_event_gate.py``) and the ingest caller commits the
returned trigger once its candidate is enqueued, as for broadband.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from minimappr.core.detector_family_config import DetectorFamily

if TYPE_CHECKING:
    from minimappr.core.ingest_relative_trigger import RelativeTriggerObservation


@dataclass(frozen=True, slots=True)
class IngestDetectorFamilyFrame:
    """One node's processed frame, on the buffer timeline."""

    node_id: str
    # Channels-first float audio after node preprocessing (what the buffer holds).
    channels: np.ndarray
    sample_rate_hz: int
    # Packet-time end of the frame on the buffer's sample-count timeline (the
    # value ingest anchors broadband triggers to), never server receipt time.
    frame_end_time_ns: int
    node_position_m: tuple[float, float, float] | None
    time_quality: str | None
    # Whether a sustained-narrowband call is open on any node after the
    # sustained family saw this frame (set by the dispatcher for the families
    # that run after it: plan 2D solves only while one is; site-wide like the
    # cadence and the sidecar's `call_is_open(family_gate_key)`).
    sustained_narrowband_call_open: bool = False
    # The relative trigger's view of this frame (None: no relative trigger),
    # with the short-block sub-decision apart (plan 2A impulse opens on it).
    relative_trigger_observation: "RelativeTriggerObservation | None" = None
    # The broadband trigger's level condition, cooldown ignored (plan 2D open evidence).
    broadband_level_open: bool = False
    # The broadband trigger opened a solve on this frame (set by the dispatcher).
    broadband_triggered: bool = False
    # Broadband or an earlier family (precedence order) opened a solve on this
    # frame (set by the dispatcher): the cadence re-phases on that fix instead
    # of spending its slot on a solve that loses the frame.
    earlier_solve_opened: bool = False


@dataclass(frozen=True, slots=True)
class DetectorFamilyCandidate:
    """A family's proposal to open a solve on this frame."""

    detector_family: DetectorFamily
    # Centre of the solve (a point trigger's event time, a span's midpoint).
    event_time_ns: int
    # Span families (sustained narrowband): the call span on the buffer timeline.
    span_start_ns: int | None = None
    span_end_ns: int | None = None
    span_reached_max_solve_seconds: bool = False
    # A real event clip span for the classifier (plan 2A impulse: the 0F
    # scorer reads it); None = the family policy's clip around event_time_ns.
    classifier_clip_start_ns: int | None = None
    classifier_clip_end_ns: int | None = None
    # Family-specific evidence the family's own ``commit`` (and the solve) reads
    # back, e.g. the impulse family's ``ImpulseFamilyOpening``.
    family_evidence: object | None = None


@runtime_checkable
class IngestDetectorFamily(Protocol):
    """What a family implements to be registered with the dispatcher."""

    detector_family: DetectorFamily

    def observe_frame(self, frame: IngestDetectorFamilyFrame) -> DetectorFamilyCandidate | None:
        """Feed one frame; return a candidate when this frame opens a solve."""
        ...

    def commit(self, candidate: DetectorFamilyCandidate) -> None:
        """The candidate's solve was enqueued (start any family-own cooldown)."""
        ...

    def forget_node(self, node_id: str) -> None:
        """Drop the node's state (it left, rebooted or went stale)."""
        ...
