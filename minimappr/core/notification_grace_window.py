"""Field Mode W3-entity: when alert rules see an entity's calls, and which rules are done with it.

A species heard without a fix usually gets localized (or absorbed into a
mapped entity) a moment later. Evaluating rules at once would alert as "heard
nearby" for a bird that is about to be localized. Instead the calls of a new
unlocalized entity are held for ``grace_seconds``:

- the entity gains a bearing/position inside the window -> rules see the
  localizing detection, then the held calls (``release_for_spatial``);
- the window ends with no fix -> rules see the held calls as they were heard;
- the entity expires first -> nothing fires.

After that every call of the entity is evaluated at once. An animal alerts once
*per rule*: a rule that fired (or was held back by its cooldown) is used up for
that entity, one that did not match is not, so a later position or a stronger
call can still alert.

Timers are asyncio tasks off the ingest hot path. ``stop`` (FusionNode
shutdown, after the rules workers drained) evaluates every still-held call
at once rather than dropping it, and waits for in-flight evaluations.

The window keeps each call as it was heard. Where its animal is now, and so how
a rule must judge it, is up to the callback at the moment it evaluates the call.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

_logger = logging.getLogger(__name__)

# (entity id, call, track, used-up rule ids). The callback skips the used-up rules
# and adds newly used ones *before* it dispatches, so a slow or failing dispatch
# cannot lead to a second alert.
EvaluateCallCallback = Callable[[str, Any, Any, set[str]], Awaitable[None]]


@dataclass(slots=True)
class _HeldCalls:
    calls_with_tracks: list[tuple[Any, Any]] = field(default_factory=list)
    timer_task: asyncio.Task | None = None


class NotificationGraceWindow:
    def __init__(self, *, grace_seconds: float, evaluate_call: EvaluateCallCallback) -> None:
        self._grace_seconds = max(0.0, float(grace_seconds))
        self._evaluate_call = evaluate_call
        self._held_by_entity_id: dict[str, _HeldCalls] = {}
        # An entry (even an empty one) means the entity's grace window is over.
        self._used_up_rule_ids_by_entity_id: dict[str, set[str]] = {}
        # Every live timer task (held or mid-fire), so ``stop`` can await them.
        self._timer_tasks: set[asyncio.Task] = set()
        self.fired_after_grace_count = 0
        self.fired_on_localization_count = 0
        self.fired_on_shutdown_count = 0

    @property
    def grace_seconds(self) -> float:
        return self._grace_seconds

    def is_pending(self, entity_id: str) -> bool:
        return entity_id in self._held_by_entity_id

    def remembered_entity_ids(self) -> set[str]:
        return set(self._held_by_entity_id) | set(self._used_up_rule_ids_by_entity_id)

    async def notify_now(self, entity_id: str, detection: Any, track: Any) -> None:
        used_up_rule_ids = self._used_up_rule_ids_by_entity_id.setdefault(entity_id, set())
        await self._evaluate_call(entity_id, detection, track, used_up_rule_ids)

    async def hold_or_fire(self, entity_id: str, detection: Any, track: Any) -> None:
        """Hold a call of a new unlocalized entity; evaluate it once the entity's grace is over."""
        held = self._held_by_entity_id.get(entity_id)
        if held is not None:
            held.calls_with_tracks.append((detection, track))
            return
        if self._grace_seconds <= 0.0 or entity_id in self._used_up_rule_ids_by_entity_id:
            await self.notify_now(entity_id, detection, track)
            return
        held = _HeldCalls(calls_with_tracks=[(detection, track)])
        self._held_by_entity_id[entity_id] = held
        timer_task = asyncio.create_task(self._fire_after_grace(entity_id), name=f"entity-grace-{entity_id}")
        held.timer_task = timer_task
        self._timer_tasks.add(timer_task)
        timer_task.add_done_callback(self._timer_tasks.discard)

    async def release_for_spatial(self, entity_id: str, detection: Any, track: Any) -> bool:
        """The entity got a fix inside its window: evaluate this detection, then the held calls.

        One of the held calls may be the only one loud enough for a rule. A
        failed evaluation is raised only after every call had its turn.
        """
        held = self._held_by_entity_id.pop(entity_id, None)
        if held is None:
            return False
        if held.timer_task is not None:
            held.timer_task.cancel()
        self.fired_on_localization_count += 1
        errors = await self._evaluate_each(
            entity_id, [(detection, track), *((held_call, track) for held_call, _ in held.calls_with_tracks)]
        )
        if errors:
            raise errors[0]
        return True

    def forget(self, entity_id: str) -> None:
        """Entity expired: drop its hold (nothing fires) and its used-up rules."""
        held = self._held_by_entity_id.pop(entity_id, None)
        if held is not None and held.timer_task is not None:
            held.timer_task.cancel()
        self._used_up_rule_ids_by_entity_id.pop(entity_id, None)

    def retain_only(self, live_entity_ids: set[str]) -> None:
        """Bound memory: forget entities the registry no longer holds (e.g. evicted)."""
        for entity_id in self.remembered_entity_ids() - live_entity_ids:
            self.forget(entity_id)

    async def stop(self) -> None:
        """Shutdown: evaluate every still-held call now (no lost alerts), then
        wait for timers that were already firing."""
        held_items = list(self._held_by_entity_id.items())
        self._held_by_entity_id.clear()
        for _, held in held_items:
            if held.timer_task is not None:
                held.timer_task.cancel()
        for entity_id, held in held_items:
            self.fired_on_shutdown_count += 1
            await self._evaluate_each(entity_id, held.calls_with_tracks)
        if self._timer_tasks:
            await asyncio.gather(*list(self._timer_tasks), return_exceptions=True)

    async def _fire_after_grace(self, entity_id: str) -> None:
        try:
            await asyncio.sleep(self._grace_seconds)
        except asyncio.CancelledError:
            return
        held = self._held_by_entity_id.pop(entity_id, None)
        if held is None:
            return
        self.fired_after_grace_count += 1
        await self._evaluate_each(entity_id, held.calls_with_tracks)

    async def _evaluate_each(self, entity_id: str, calls_with_tracks: list[tuple[Any, Any]]) -> list[Exception]:
        errors: list[Exception] = []
        for call, track in calls_with_tracks:
            try:
                await self.notify_now(entity_id, call, track)
            except Exception as exc:  # noqa: BLE001 - one failing rule action must not drop the other calls
                _logger.exception("grace-window rule evaluation failed for entity %s", entity_id)
                errors.append(exc)
        return errors
