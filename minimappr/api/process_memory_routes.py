"""Memory of each process in a split deployment, for the diagnostics endpoint.

The web client only reaches the API process, while the classifiers run in the
ingest process. The API process asks for just this figure: the ingest process's
full diagnostics would run fusion status work next to the audio path on every
poll of the Server page.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from fastapi import APIRouter, HTTPException

from minimappr.api.ingest_worker_proxy import proxy_json_to_python_worker, should_proxy_ingest_to_python_worker
from minimappr.core.process_memory import read_process_memory

PROCESS_MEMORY_PATH = "/api/v1/diagnostics/process-memory"
# The Server page polls every 3 s, so a hung ingest process must not hold it longer.
PROCESS_MEMORY_TIMEOUT_SECONDS = 1.0

process_memory_router = APIRouter()


@process_memory_router.get(PROCESS_MEMORY_PATH)
async def get_process_memory() -> dict[str, Any]:
    """Memory of the process that answers; see ``read_process_memory``."""
    return {"pid": os.getpid(), "memory": await asyncio.to_thread(read_process_memory)}


async def collect_process_memory_by_role(state: Any, own_process: dict[str, Any]) -> dict[str, Any] | None:
    """Memory per process as seen from the API process; None when there is only one Python process."""
    if not should_proxy_ingest_to_python_worker(state):
        return None
    return {
        "api": _available(own_process),
        "ingest": await _fetch_ingest_process_memory(state),
    }


async def _fetch_ingest_process_memory(state: Any) -> dict[str, Any]:
    try:
        answer = await proxy_json_to_python_worker(
            state,
            method="GET",
            endpoint_path=PROCESS_MEMORY_PATH,
            timeout_seconds=PROCESS_MEMORY_TIMEOUT_SECONDS,
        )
    except HTTPException as exc:
        return _unavailable(str(exc.detail))
    if not isinstance(answer, dict) or "memory" not in answer:
        return _unavailable("Ingest worker answered without memory figures")
    return _available(answer)


def _available(process: dict[str, Any]) -> dict[str, Any]:
    return {"available": True, "pid": process.get("pid"), "memory": process["memory"], "unavailable_reason": None}


def _unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "pid": None, "memory": None, "unavailable_reason": reason}
