"""Solve-ledger entry and states of the position observation pipeline (plan P5).

Split out of ``position_observation_pipeline.py`` to keep it under the file-size
limit; the pipeline docstring describes how entries move between states.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import StrEnum

from minimappr.core.localized_render_handoff_hooks import SOLVE_ORIGIN_RUST_EVENT_LOCALIZATION
from minimappr.core.position_observation import PositionObservation


class SolveLedgerState(StrEnum):
    QUEUED = "queued"
    APPLYING = "applying"
    # The solve's position reached ``track_id``.
    APPLIED = "applied"
    # Waits for the classification; ``track_id`` is the one gating (stationary_hold) track.
    HELD_FOR_LABEL = "held_for_label"
    # The classification abstained, found nothing, or labelled an untracked category:
    # the held fix never reaches the tracker.
    HELD_DROPPED = "held_dropped"
    # The position never reached the tracker; the classification will update it.
    DROPPED_QUEUE_FULL = "dropped_queue_full"
    TRACK_NOT_STARTED = "track_not_started"
    DEFERRED_AMBIGUOUS = "deferred_ambiguous"
    APPLY_FAILED = "apply_failed"


_POSITION_REACHED_TRACKER_STATES = frozenset(
    {SolveLedgerState.QUEUED, SolveLedgerState.APPLYING, SolveLedgerState.APPLIED, SolveLedgerState.HELD_FOR_LABEL}
)
# States whose ``track_id`` holds (or will hold) the solve's position.
_STATES_WITH_OBSERVED_TRACK = frozenset({SolveLedgerState.APPLIED, SolveLedgerState.HELD_FOR_LABEL})


def _solve_brings_its_classification(observation: PositionObservation) -> bool:
    """Whether the solve's own classification will follow it. An event-only
    Rust solve carries no audio: its label can come only from a covering
    render, so the hold rule holds it only under
    ``position_observation_event_solve_hold_enabled``
    (``position_observation_event_solve_hold.fix_may_wait_for_label``)."""
    return observation.solve_origin != SOLVE_ORIGIN_RUST_EVENT_LOCALIZATION


# eq=False: queue membership and removal must be by identity, never by value.
@dataclass(slots=True, eq=False)
class _SolveLedgerEntry:
    observation: PositionObservation
    state: SolveLedgerState = SolveLedgerState.QUEUED
    track_id: str | None = None
    # This solve's fix started ``track_id`` (a provisional, hidden track).
    started_track: bool = False
    # No classification will come (queue drop, suppression, failure): never hold.
    classification_abandoned: bool = False
    held_deadline: asyncio.TimerHandle | None = None
    # Serialises the drain and this solve's classifications (event + covering render).
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def cancel_held_deadline(self) -> None:
        if self.held_deadline is not None:
            self.held_deadline.cancel()
            self.held_deadline = None
