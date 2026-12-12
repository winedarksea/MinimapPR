"""Event-only Rust solves held while a covering render can still arrive.

The hold rule (``docs/tracking.md``, "Hold rule for perched tracks") keeps a
fix whose only gating track is a labelled ``stationary_hold`` track off that
track until its classification arrives. An event-only Rust solve carries no
classification itself; its label can only come from the render that covers it
(the render repeats the solve id). Applied at once, a neighbour's poorly
conditioned event fix landed on the perched filter before the covering
render's label could reject it.

With ``position_observation_event_solve_hold_enabled`` such a fix is held like
any other, and leaves the hold only by:

- its covering render (same solve id): that render's classification resolves it;
- a superseding solve: a render of the same stream at the same window centre
  with a different solve id re-solved the event with a fuller sensor set and
  reaches the tracker itself, so the held fix is dropped (applying both would
  put one event on the track twice);
- the ``held_fix_max_wait_seconds`` deadline (geometry-only).

A later window's render is deliberately not a release: with
``fusion_worker_count`` > 1 renders complete out of window order, so the
covering render of an older window can still arrive after a newer one. The
cost is that an event no render will ever cover waits out the deadline. That
is most event solves, since a render covers only the newest event in its span
and renders come once per (window - overlap). So the switch ships off
(``position_observation_config.py``).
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
        settled = UncoveredEventSolves(superseded=[])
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
            if entry.observation.window_center_time_ns == render.window_center_time_ns:
                settled.superseded.append(held.pop(solve_id))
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
) -> None:
    """Drop held event fixes a fuller re-solve of the same window superseded."""
    settled = holds.settled_by_render(render)
    for entry in settled.superseded:
        async with entry.lock:
            if entry.state is SolveLedgerState.HELD_FOR_LABEL:
                drop_held_entry(entry)
