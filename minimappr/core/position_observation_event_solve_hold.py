"""Event-only Rust solves held while a covering render can still arrive.

The hold rule (``docs/tracking.md``, "Hold rule for perched tracks") keeps a
fix whose only gating track is a labelled ``stationary_hold`` track off that
track until its classification arrives. An event-only Rust solve carries no
classification itself; its label can only come from the render that covers it
(the render repeats the solve id). Applied at once, a neighbour's poorly
conditioned event fix landed on the perched filter before the covering
render's label could reject it.

With ``position_observation_event_solve_hold_enabled`` such a fix is held like
any other. A render covers only the newest event solve inside its span, so a
later render from the same reporter in the same cluster settles every older
held event solve it did not repeat:

- same solve window, different solve id: the render re-solved the event with a
  fuller sensor set, and that solve reaches the tracker itself, so the held
  fix is dropped (applying both would put one event on the track twice);
- an older solve window: no render can cover it any more, so it is applied
  geometry-only now instead of at the ``held_fix_max_wait_seconds`` deadline,
  which stays the bound when no later render arrives.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from minimappr.core.localized_render_handoff_hooks import (
    SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER,
    SOLVE_ORIGIN_RUST_EVENT_LOCALIZATION,
)
from minimappr.core.position_observation import PositionObservation
from minimappr.core.position_observation_solve_ledger import (
    SolveLedgerState,
    _solve_brings_its_classification,
    _SolveLedgerEntry,
)

# (cluster id, reporting node id): one render stream.
_RenderStreamKey = tuple[str | None, str]


def _render_stream_key(observation: PositionObservation) -> _RenderStreamKey:
    return (observation.cluster_id, observation.reporting_node_id)


def is_event_only_rust_solve(observation: PositionObservation) -> bool:
    return observation.solve_origin == SOLVE_ORIGIN_RUST_EVENT_LOCALIZATION


@dataclass(slots=True)
class UncoveredEventSolves:
    """Held event solves a render settled (see the module docstring)."""

    superseded: list[_SolveLedgerEntry]
    no_longer_coverable: list[_SolveLedgerEntry]


class HeldEventSolvesAwaitingRender:
    """Held event-only solves per render stream, oldest first."""

    def __init__(self) -> None:
        self._held_by_stream: dict[_RenderStreamKey, OrderedDict[str, _SolveLedgerEntry]] = {}

    def note_held(self, entry: _SolveLedgerEntry) -> None:
        observation = entry.observation
        if not is_event_only_rust_solve(observation):
            return
        held = self._held_by_stream.setdefault(_render_stream_key(observation), OrderedDict())
        self._forget_resolved(held)
        held[observation.solve_id] = entry

    def settled_by_render(self, render: PositionObservation) -> UncoveredEventSolves:
        """Held event solves of this render's stream that it did not repeat."""
        settled = UncoveredEventSolves(superseded=[], no_longer_coverable=[])
        if render.solve_origin != SOLVE_ORIGIN_RUST_CLASSIFIER_RENDER:
            return settled
        key = _render_stream_key(render)
        held = self._held_by_stream.get(key)
        if held is None:
            return settled
        self._forget_resolved(held)
        for solve_id, entry in list(held.items()):
            if solve_id == render.solve_id:
                continue  # the covering render: its classification resolves the fix
            window_center_time_ns = entry.observation.window_center_time_ns
            if window_center_time_ns == render.window_center_time_ns:
                settled.superseded.append(held.pop(solve_id))
            elif window_center_time_ns < render.window_center_time_ns:
                settled.no_longer_coverable.append(held.pop(solve_id))
        if not held:
            del self._held_by_stream[key]
        return settled

    def held_count(self) -> int:
        return sum(len(held) for held in self._held_by_stream.values())

    @staticmethod
    def _forget_resolved(held: OrderedDict[str, _SolveLedgerEntry]) -> None:
        for solve_id in [solve_id for solve_id, entry in held.items() if entry.state is not SolveLedgerState.HELD_FOR_LABEL]:
            del held[solve_id]


def fix_may_wait_for_label(observation: PositionObservation, *, event_solve_hold_enabled: bool) -> bool:
    """Whether the hold rule may hold this solve's fix for a classification."""
    return _solve_brings_its_classification(observation) or (
        event_solve_hold_enabled and is_event_only_rust_solve(observation)
    )


async def settle_held_event_solves(
    holds: HeldEventSolvesAwaitingRender,
    render: PositionObservation,
    *,
    drop_held_entry: Callable[[_SolveLedgerEntry], None],
    queue_held_release: Callable[[_SolveLedgerEntry], None],
) -> None:
    """Drop superseded held event fixes; release (geometry-only) ones no render can cover."""
    settled = holds.settled_by_render(render)
    for entry in settled.superseded:
        async with entry.lock:
            if entry.state is SolveLedgerState.HELD_FOR_LABEL:
                drop_held_entry(entry)
    for entry in settled.no_longer_coverable:
        queue_held_release(entry)
