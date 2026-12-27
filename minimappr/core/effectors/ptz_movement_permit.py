"""Whether a request to move a camera still stands when the motor is about to start.

Between the two a request waits for the database, the zone check and other movements. A Stop
in that time finds nothing to stop, so the request carries what was true when it arrived.
Requests are numbered on arrival too: of two people, the camera obeys the one who asked last.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from minimappr.core.effectors.follow_endings import CAMERA_REPLACED
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.ptz_runtime import PtzRuntime
from minimappr.core.effectors.requesting_page import requesting_page


@dataclass(frozen=True, slots=True)
class MovementPermit:
    """One camera as a request found it. The default stands for a camera that was not there."""

    runtime: PtzRuntime | None = None
    stop_count: int = 0
    armed: bool = False
    # Higher for a request that arrived later, whatever camera it is for.
    arrival: int = 0


class PtzMovementPermitMixin:
    """Uses the manager's runtimes and arrival numbers. Nothing here awaits: a gap is what this closes."""

    def next_arrival(self) -> int:
        return next(self._arrivals)

    def movement_permit(self, node_id: str) -> MovementPermit:
        """Take it when a request arrives, before the first ``await``."""
        return self._permit_as_of(node_id, self.next_arrival())

    def movement_permits(self) -> dict[str, MovementPermit]:
        """For a request whose camera is only known later."""
        arrival = self.next_arrival()
        return {node_id: self._permit_as_of(node_id, arrival) for node_id in self._runtimes}

    def _permit_as_of(self, node_id: str, arrival: int) -> MovementPermit:
        runtime = self._runtimes.get(node_id)
        if runtime is None:
            return MovementPermit(arrival=arrival)
        return MovementPermit(runtime, runtime.movement.stop_count, runtime.armed, arrival)

    def permit_stands(self, node_id: str, permit: MovementPermit) -> bool:
        """Nobody stopped, disarmed or took the camera since the permit's request arrived."""
        runtime = self._runtimes.get(node_id)
        return runtime is not None and self._permit_refusal(runtime, permit) is None

    def take_camera(
        self, node_id: str, permit: MovementPermit, *, owner: MovementOwner, reason: str, hold_id: str | None = None
    ) -> None:
        """For each request of a person to move or calibrate it, as soon as the camera is known.

        It counts even if the request is refused later: whoever asked wants the camera, so an
        earlier request that still waits, or Follow, must not turn it afterwards.
        """
        runtime = self._runtimes.get(node_id)
        if runtime is not None and self._permit_refusal(runtime, permit) is None:
            runtime.movement.take(permit.arrival, owner, reason, hold_id=hold_id, page=requesting_page.get())

    def meant_camera_id(self, target_id: str | None) -> str | None:
        """Known without a lookup: the named one, or the only one."""
        if target_id is not None:
            return target_id
        return next(iter(self._runtimes)) if len(self._runtimes) == 1 else None

    def _permit_refusal(self, runtime: PtzRuntime, permit: MovementPermit) -> str | None:
        if permit.runtime is not runtime or self._runtimes.get(runtime.spec.id) is not runtime:
            replaced = permit.runtime.movement if permit.runtime is not None else None
            has_ended = replaced is not None and replaced.stop_count != permit.stop_count
            return replaced.stop_reason if has_ended else CAMERA_REPLACED
        movement = runtime.movement
        if movement.stop_count != permit.stop_count:
            return movement.stop_reason
        if movement.taken_by_arrival > permit.arrival:
            return movement.taken_for
        # Armed since: the request was made for a camera that was not to move.
        return None if runtime.armed == permit.armed else "interlock:disarmed"

    def _permit_check(self, runtime: PtzRuntime, permit: MovementPermit) -> Callable[[], str | None]:
        """For ``PtzMovementControl``."""
        return lambda: self._permit_refusal(runtime, permit)

    def _permit_check_of_person(
        self, runtime: PtzRuntime, permit: MovementPermit | None, owner: MovementOwner, reason: str
    ) -> Callable[[], str | None]:
        """Takes the camera as well. Without a permit the request counts as arriving now."""
        held = permit if permit is not None else self.movement_permit(runtime.spec.id)
        self.take_camera(runtime.spec.id, held, owner=owner, reason=reason)
        return self._permit_check(runtime, held)

    def _permit_of_cue(self, node_id: str, arrival: int | None) -> MovementPermit:
        """A cue waits in its queue, where only what people did meanwhile counts."""
        now = self.movement_permit(node_id)
        return now if arrival is None else replace(now, arrival=arrival)
