"""Pictures from a camera, for ``EffectorManager``: stored stills, and the live view."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.error_redaction import short_failure_reason
from minimappr.core.effectors.ptz_connection import describe_camera_error

logger = logging.getLogger(__name__)


class PtzCaptureMixin:
    """Uses the manager's runtimes, configuration and storage."""

    async def capture(
        self,
        node_id: str,
        *,
        track_id: str | None = None,
        detection_id: str | None = None,
        execution_id: str | None = None,
    ) -> ExecutionResult:
        runtime = self._runtimes.get(node_id)
        if runtime is None or runtime.driver is None:
            return ExecutionResult(
                status="FAILED",
                execution_id=execution_id or uuid.uuid4().hex,
                failure_class="not_found",
            )
        if not hasattr(runtime.driver, "snapshot"):
            return ExecutionResult(
                status="FAILED",
                execution_id=execution_id or uuid.uuid4().hex,
                failure_class="snapshot_unsupported",
            )

        now_ns = time.time_ns()
        dest_path = self._config.snapshot_dir / f"{node_id}-{now_ns}.jpg"
        insert: asyncio.Future[str] | None = None
        try:
            await runtime.driver.snapshot(dest_path=dest_path)  # type: ignore[attr-defined]
            insert = asyncio.ensure_future(
                self._storage.insert_node_artifact(
                    node_id=node_id,
                    track_id=track_id,
                    detection_id=detection_id,
                    kind="snapshot",
                    path=str(dest_path),
                    created_ns=now_ns,
                )
            )
            artifact_id = await asyncio.shield(insert)
        except BaseException as exc:
            if insert is not None:
                await asyncio.wait({insert})
            if insert is None or insert.cancelled() or insert.exception() is not None:
                # Cleanup goes by database rows, so a file without one would stay for good.
                dest_path.unlink(missing_ok=True)
            if not isinstance(exc, Exception):
                raise
            logger.warning("ptz node %s snapshot failed: %s", node_id, describe_camera_error(runtime, exc))
            return ExecutionResult(
                status="FAILED",
                execution_id=execution_id or uuid.uuid4().hex,
                failure_class=short_failure_reason(exc),
            )

        await self._broadcast_status(node_id)
        return ExecutionResult(
            status="COMPLETED",
            execution_id=execution_id or uuid.uuid4().hex,
            result_refs=[artifact_id],
        )

    async def live_frame(self, node_id: str) -> bytes | None:
        """Current picture for the live view, from memory and shared by all viewers.

        Nothing is written to disk; ``capture()`` is the persisted, linked still.
        """
        runtime = self._runtimes.get(node_id)
        if runtime is None or runtime.driver is None or runtime.live_frame is None:
            return None
        return await runtime.live_frame.get()
