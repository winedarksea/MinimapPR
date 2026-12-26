"""Whether a request to move a camera still stands when the motor is about to start.

Between the two a request waits for the database, the zone check and other movements. A Stop
in that time finds nothing to stop, so the request carries what was true when it arrived.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from minimappr.core.effectors.ptz_runtime import PtzRuntime

STOPPED_REASON = "stopped"


@dataclass(frozen=True, slots=True)
class MovementPermit:
    """One camera as a request found it. The default stands for a camera that was not there."""

    runtime: PtzRuntime | None = None
    stop_count: int = 0
    armed: bool = False


class PtzMovementPermitMixin:
    """Uses the manager's runtimes. Nothing here awaits: a gap is what this closes."""

    def movement_permit(self, node_id: str) -> MovementPermit:
        """Take it when a request arrives, before the first ``await``."""
        runtime = self._runtimes.get(node_id)
        if runtime is None:
            return MovementPermit()
        return MovementPermit(runtime, runtime.movement.stop_count, runtime.armed)

    def movement_permits(self) -> dict[str, MovementPermit]:
        """For a request whose camera is only known later."""
        return {node_id: self.movement_permit(node_id) for node_id in self._runtimes}

    def _permit_refusal(self, runtime: PtzRuntime, permit: MovementPermit) -> str | None:
        stands = (
            permit.runtime is runtime
            and self._runtimes.get(runtime.spec.id) is runtime
            and runtime.movement.stop_count == permit.stop_count
            and runtime.armed == permit.armed
        )
        return None if stands else STOPPED_REASON

    def _permit_check(self, runtime: PtzRuntime, permit: MovementPermit | None) -> Callable[[], str | None]:
        """For ``PtzMovementControl``. Without a permit the request counts as arriving now."""
        held = permit if permit is not None else self.movement_permit(runtime.spec.id)
        return lambda: self._permit_refusal(runtime, held)
