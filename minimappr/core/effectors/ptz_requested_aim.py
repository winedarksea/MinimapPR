"""Aiming because a person asked for it, for ``EffectorManager``: a manual move with a still on arrival."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.ptz_movement_permit import MovementPermit
from minimappr.core.effectors.ptz_runtime import PtzRuntime
from minimappr.models import Vec3


@dataclass(frozen=True, slots=True)
class AimClaim:
    """One finished aim. It stands until the camera is moved, stopped, disarmed or replaced."""

    runtime: PtzRuntime
    movement_task: asyncio.Task[ExecutionResult] | None
    stop_count: int

    def stands(self) -> bool:
        movement = self.runtime.movement
        return (
            not self.runtime.shut_down
            and movement.task is self.movement_task
            and movement.stop_count == self.stop_count
        )


class PtzRequestedAimMixin:
    """Uses the manager's runtimes, ``slew_to_target`` with its interlocks, and ``capture``."""

    async def foreseeable_aim_refusal(self, node_id: str, target_pos: Vec3) -> str | None:
        """For a menu: why this aim would be refused, as far as that is known without trying.

        The rate limit does not count: it is over before a person has chosen. The
        interlocks report it last, so it hides no reason that stays.
        """
        runtime = self._runtimes.get(node_id)
        if runtime is None or runtime.driver is None:
            return "not_found"
        rejection = await self._check_interlocks(runtime, target_pos)
        if rejection is not None and rejection != "rate_limited":
            return rejection
        driver_refusal = getattr(runtime.driver, "aim_refusal", None)
        refusal = driver_refusal() if driver_refusal is not None else None
        return refusal.failure_class if refusal is not None else None

    async def aim_for_person(
        self,
        node_id: str,
        target_pos: Vec3,
        *,
        permit: MovementPermit,
        track_id: str | None = None,
        detection_id: str | None = None,
    ) -> tuple[ExecutionResult, AimClaim | None]:
        """A manual aim, and the claim on it that a following ``capture_on_arrival`` needs.

        ``permit`` has no default: a person can press Stop while their request is looked up.
        """
        runtime = self._runtimes.get(node_id)
        claims: list[AimClaim] = []

        def _claim() -> None:
            claims.append(AimClaim(runtime, runtime.movement.task, runtime.movement.stop_count))

        result = await self.slew_to_target(
            node_id,
            target_pos,
            track_id=track_id,
            detection_id=detection_id,
            owner=MovementOwner.MANUAL,
            on_started=_claim,
            permit=permit,
        )
        return result, claims[0] if claims else None

    async def capture_on_arrival(
        self, claim: AimClaim, *, execution_id: str, track_id: str | None = None, detection_id: str | None = None
    ) -> ExecutionResult:
        """Save one still of what was aimed at, or say in ``detail`` that only the aim worked."""
        failure = await self._arrival_failure(claim.runtime)
        if failure is None and not claim.stands():
            # Someone turned the camera away: a still would show something else.
            failure = "superseded"
        if failure is not None:
            return ExecutionResult(
                status="FAILED", execution_id=execution_id, failure_class=failure, detail="aimed_without_still"
            )
        still = await self.capture(
            claim.runtime.spec.id, track_id=track_id, detection_id=detection_id, execution_id=execution_id
        )
        if still.status != "COMPLETED":
            still.detail = "aimed_without_still"
        elif not claim.stands():
            still.detail = "camera_moved_during_still"
        return still
