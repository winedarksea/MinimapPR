"""Per-reason trigger funnel counters for Python direct ingest (plan 5B).

The sidecar counts the same stage in ``dsp_detection_funnel_counters.rs``;
both use the reason strings in
``tests/fixtures/detection_funnel_reason_vocabulary.json`` so one funnel view
(``core/detection_funnel_view.py``) reads either backend.

Counting granularity differs by design: Python decides per ingested frame and
counts a trigger when it opens (the caller may still lose it to a full
queue, counted as ``triggers_dropped_queue_full``); the sidecar decides per
buffered upload segment and counts a trigger when its solve is dispatched.
"""

from __future__ import annotations

from enum import StrEnum

from minimappr.api.rust_localization_solve_contract import SolveAttemptKind


class TriggerRejectionReason(StrEnum):
    """Why a frame opened no trigger (broadband gate reason)."""

    BELOW_GATE = "below_gate"
    RELATIVE_TRIGGER_WARM_UP = "relative_trigger_warm_up"
    SAME_EVENT = "same_event"
    # Loud enough, but the node's microphones did not hear the same sound.
    DIFFERENT_SOUNDS = "different_sounds"
    # Loud enough, but at most one of the node's three or more microphones is
    # alive: a broken node, not rejected noise.
    FEWER_THAN_TWO_LIVE_MICROPHONES = "fewer_than_two_live_microphones"
    # Python only: the buffer's timeline is server receipt time, which TDOA cannot use.
    RECEIPT_TIME_BUFFER = "receipt_time_buffer"


TRIGGER_OPENED_KINDS: frozenset[str] = frozenset(
    {
        SolveAttemptKind.EVENT_TRIGGER_ABSOLUTE_RMS,
        SolveAttemptKind.EVENT_TRIGGER_NOISE_FLOOR_RELATIVE,
        SolveAttemptKind.EVENT_TRIGGER_IMPULSE,
        SolveAttemptKind.EVENT_TRIGGER_SUSTAINED_NARROWBAND,
        SolveAttemptKind.CONTINUOUS_SOURCE_CADENCE,
    }
)


def frame_trigger_rejection_reason(
    *,
    buffer_uses_receipt_time: bool,
    broadband_level_open: bool,
    relative_trigger_warming_up: bool,
    same_sound_rejection: TriggerRejectionReason | None = None,
) -> TriggerRejectionReason:
    """The rejection reason of a frame no trigger opened on, in gate order."""
    if buffer_uses_receipt_time:
        return TriggerRejectionReason.RECEIPT_TIME_BUFFER
    if not broadband_level_open:
        if relative_trigger_warming_up:
            return TriggerRejectionReason.RELATIVE_TRIGGER_WARM_UP
        return TriggerRejectionReason.BELOW_GATE
    if same_sound_rejection is not None:
        return same_sound_rejection
    return TriggerRejectionReason.SAME_EVENT


def broadband_opened_kind(*, frame_energy: float, trigger_rms: float) -> SolveAttemptKind:
    """Absolute gate wins a tie, as in the sidecar (``evaluate``)."""
    if frame_energy >= trigger_rms:
        return SolveAttemptKind.EVENT_TRIGGER_ABSOLUTE_RMS
    return SolveAttemptKind.EVENT_TRIGGER_NOISE_FLOOR_RELATIVE


class IngestTriggerFunnelCounters:
    """Plain dict counters: ingest runs on the event loop, one frame at a time
    per node, so increments need no lock. Absent key means 0 (like
    ``FusionMetrics.*_drops_by_reason``)."""

    def __init__(self) -> None:
        self._triggers_opened_by_kind: dict[str, int] = {}
        self._trigger_rejections_by_reason: dict[str, int] = {}

    def record_trigger_opened(self, attempt_kind: str) -> None:
        if attempt_kind not in TRIGGER_OPENED_KINDS:
            raise ValueError(f"not a trigger attempt kind: {attempt_kind!r}")
        key = str(attempt_kind)
        self._triggers_opened_by_kind[key] = self._triggers_opened_by_kind.get(key, 0) + 1

    def record_trigger_rejected(self, reason: TriggerRejectionReason) -> None:
        key = str(reason)
        self._trigger_rejections_by_reason[key] = self._trigger_rejections_by_reason.get(key, 0) + 1

    def snapshot(self) -> dict[str, dict[str, int]]:
        """Same field names as the sidecar's ``detection_funnel``."""
        return {
            "triggers_opened_by_kind": dict(self._triggers_opened_by_kind),
            "trigger_rejections_by_reason": dict(self._trigger_rejections_by_reason),
        }
