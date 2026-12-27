"""Automatic camera requests: one background worker per camera, newest target wins.

The detection pipeline only queues here and never waits on a camera. A worker
finishes the request it is on, then takes the newest one, and writes what
happened on the alert that asked for it. It exists only while there is work.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.follow_endings import FOLLOW_ENDINGS_IN_WORDS
from minimappr.interfaces import StorageBackend
from minimappr.models import AlertStatus, Vec3

if TYPE_CHECKING:
    from minimappr.core.effectors.registry import EffectorManager

logger = logging.getLogger(__name__)

_NANOSECONDS = 1_000_000_000
SHUT_DOWN_REASON = "camera_shut_down"
SUPERSEDED_REASON = "superseded"
# Ordinary reasons to leave a target alone. Nobody has to act on them, so the
# alert stays "sent"; a failure, or a refusal such as "not calibrated", makes it "action_failed".
ROUTINE_SKIP_REASONS = frozenset(
    {
        SUPERSEDED_REASON,
        SHUT_DOWN_REASON,
        "held_by_manual",
        "held_by_follow",
        "held_by_calibration",
        # What people did after the sound was heard.
        *FOLLOW_ENDINGS_IN_WORDS,
        "placed_at_node",
        "bearing_only_camera_far",
        "target_too_old",
    }
)


@dataclass(frozen=True, slots=True)
class AutomaticAimConfig:
    # A walking person covers about 25 m in this time; a move takes up to 10 s more.
    max_target_age_seconds: float = 20.0
    # A bearing starts at the microphones. From 3 m beside them, a source 10 m
    # away can be 17 degrees off, which is still inside a wide picture.
    bearing_only_max_node_distance_m: float = 3.0
    # Above every camera timeout added up, so it ends only a request that is stuck.
    request_time_limit_seconds: float = 60.0


class CameraRequestKind(str, Enum):
    CUE = "cue"
    CAPTURE = "capture"
    CUE_AND_CAPTURE = "cue_and_capture"


@dataclass(slots=True)
class CameraRequest:
    node_id: str
    kind: CameraRequestKind
    alert_id: str | None = None
    detection_id: str | None = None
    track_id: str | None = None
    # Only a request that aims has these two.
    target_position_m: Vec3 | None = None
    heard_ns: int | None = None
    # Its place among the requests of people; see ``ptz_movement_permit``.
    arrival: int | None = None
    # Kept until it is stored, so a shutdown in between can store it.
    result: ExecutionResult | None = None

    @property
    def aims(self) -> bool:
        return self.target_position_m is not None


def target_age_refusal(heard_ns: int, *, now_ns: int, max_age_seconds: float) -> str | None:
    age_seconds = (now_ns - heard_ns) / _NANOSECONDS
    if age_seconds > max_age_seconds:
        return "target_too_old"
    if age_seconds < -max_age_seconds:
        # The node's clock is wrong, so nothing says how old the target is.
        return "target_time_in_future"
    return None


@dataclass(slots=True)
class _CameraQueue:
    """Holds at most three requests: a still, an aim, and a still of that aim."""

    waiting: deque[CameraRequest] = field(default_factory=deque)
    running: CameraRequest | None = None
    worker: asyncio.Task[None] | None = None

    def put(self, request: CameraRequest) -> list[CameraRequest]:
        """Add ``request``; returns those not needed any more, which can be ``request`` itself."""
        replaced: list[CameraRequest] = []
        if request.aims:
            if any(waiting.aims and waiting.heard_ns > request.heard_ns for waiting in self.waiting):
                # Slow classification can deliver an older sound after a newer one.
                return [request]
            # Stills behind a replaced aim go too: they would show the new target.
            while any(waiting.aims for waiting in self.waiting):
                replaced.append(self.waiting.pop())
        elif self.waiting and not self.waiting[-1].aims:
            replaced.append(self.waiting.pop())
        self.waiting.append(request)
        return replaced


class AutomaticAimWorkers:
    def __init__(self, manager: "EffectorManager", *, storage: StorageBackend, config: AutomaticAimConfig) -> None:
        self._manager = manager
        self._storage = storage
        self._config = config
        self._queues: dict[str, _CameraQueue] = {}
        self._stopped = False

    @property
    def busy_node_ids(self) -> list[str]:
        return list(self._queues)

    async def queue(self, request: CameraRequest) -> str | None:
        """Hand a request to its camera's worker, or return why that is not possible.

        Waits for alert storage at most, never for the camera.
        """
        if self._stopped:
            return SHUT_DOWN_REASON
        if not self._manager.has_camera(request.node_id):
            return "not_found"
        request.arrival = self._manager.next_arrival()
        camera = self._queues.setdefault(request.node_id, _CameraQueue())
        replaced = camera.put(request)
        if camera.worker is None:
            camera.worker = asyncio.create_task(
                self._work(request.node_id, camera), name=f"ptz-automatic-aim-{request.node_id}"
            )
        for older in replaced:
            await self._record(older, _rejected(SUPERSEDED_REASON))
        return None

    async def end_camera(self, node_id: str) -> None:
        """End this camera's worker and say so on the alerts it still held."""
        camera = self._queues.pop(node_id, None)
        if camera is None or camera.worker is None:
            return
        camera.worker.cancel()
        await asyncio.wait({camera.worker})
        unfinished = [camera.running] if camera.running is not None else []
        for request in [*unfinished, *camera.waiting]:
            await self._record(request, request.result or _rejected(SHUT_DOWN_REASON))

    async def stop(self) -> None:
        self._stopped = True
        await asyncio.gather(*(self.end_camera(node_id) for node_id in list(self._queues)))

    async def _work(self, node_id: str, camera: _CameraQueue) -> None:
        while camera.waiting:
            if camera.waiting[0].aims:
                # Waiting here leaves the aim replaceable; asking at once would only be
                # refused, and the target that came in during the last move lost. A longer
                # limit than a target's lifetime is left to refuse it.
                wait_seconds = self._manager.seconds_until_next_slew(node_id)
                if 0.0 < wait_seconds <= self._config.max_target_age_seconds:
                    await asyncio.sleep(wait_seconds)
                    continue
            request = camera.running = camera.waiting.popleft()
            request.result = await self._carry_out(request)
            await self._record(request, request.result)
            camera.running = None
        # No await since the last look at ``waiting``, so no request can be left behind.
        del self._queues[node_id]

    async def _carry_out(self, request: CameraRequest) -> ExecutionResult:
        if request.aims:
            refusal = target_age_refusal(
                request.heard_ns, now_ns=time.time_ns(), max_age_seconds=self._config.max_target_age_seconds
            )
            if refusal is not None:
                return _rejected(refusal)
        links = {"track_id": request.track_id, "detection_id": request.detection_id}
        aim = {**links, "arrival": request.arrival}
        try:
            async with asyncio.timeout(self._config.request_time_limit_seconds):
                if request.kind is CameraRequestKind.CAPTURE:
                    return await self._manager.capture(request.node_id, **links)
                if request.kind is CameraRequestKind.CUE_AND_CAPTURE:
                    return await self._manager.aim_and_capture(request.node_id, request.target_position_m, **aim)
                return await self._manager.slew_to_target(request.node_id, request.target_position_m, **aim)
        except Exception as exc:  # noqa: BLE001 - one failed request must not end the worker
            reason = short_failure_reason(exc)
            logger.warning("ptz node %s automatic %s failed: %s", request.node_id, request.kind.value, reason)
            return ExecutionResult(status="FAILED", failure_class=reason)

    async def _record(self, request: CameraRequest, result: ExecutionResult) -> None:
        delivered = result.status == "COMPLETED"
        skipped = not delivered and result.failure_class in ROUTINE_SKIP_REASONS
        if not delivered:
            logger.info(
                "ptz node %s automatic %s: %s (%s)",
                request.node_id, request.kind.value, result.status, result.failure_class,
            )
        if request.alert_id is None:
            return
        try:
            await self._storage.update_alert_status(
                alert_id=request.alert_id,
                status=(AlertStatus.SENT if delivered or skipped else AlertStatus.ACTION_FAILED).value,
                # A person may have acknowledged or dismissed it while the camera moved.
                only_if_status=AlertStatus.SENT.value,
                updated_ns=time.time_ns(),
                payload_patch={
                    "delivered": delivered,
                    "skipped": skipped,
                    "status": result.status,
                    "execution_id": result.execution_id,
                    "failure_class": result.failure_class,
                    "detail": result.detail,
                    "artifact_ids": list(result.result_refs),
                },
            )
        except Exception:  # noqa: BLE001 - the next target matters more than this note
            logger.exception("could not record the camera's outcome on alert %s", request.alert_id)


def _rejected(reason: str) -> ExecutionResult:
    return ExecutionResult(status="REJECTED", failure_class=reason)
