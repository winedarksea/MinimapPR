"""Lazy ``visual`` download: the COP-style MP4 is rendered on first request, then cached.

The request blocks until the MP4 exists. The frontend's download is a plain
``<a href download>`` link, which would save a 202 body as the file, so the
existing route contract (200 + file, or 404 + reason) is kept. The render runs
in a worker thread with its own event loop (frame drawing + the ffmpeg pipe),
never on the server loop, and in the API process in split mode (the download
route is not proxied to ingest). One ``asyncio.Lock`` per session makes
concurrent requests render once; later requests (and waiters) find
``visual_path`` set and stream the cached file.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import HTTPException

from minimappr.core.capture_session import CaptureState
from minimappr.core.capture_session_rows import capture_session_record_from_row
from minimappr.recording_render.recording_visual_export import (
    RECORDING_VISUAL_FILE_SUFFIX,
    RecordingVisualExportConfig,
    RecordingVisualUnavailableError,
    render_session_recording_visual_blocking,
)
from minimappr.recording_render.session_manifest import load_session_manifest

logger = logging.getLogger(__name__)

APP_STATE_VISUAL_RENDER_LOCKS_ATTRIBUTE = "recording_visual_render_locks"
DEFAULT_RECORDING_VISUAL_CONFIG = RecordingVisualExportConfig()


def session_visual_available(row: dict) -> bool:
    """Rendered already, or renderable on demand (a completed session with objects and a manifest)."""
    visual_path = Path(row["visual_path"]) if row.get("visual_path") else None
    if visual_path is not None and visual_path.exists():
        return True
    manifest_path = Path(row["manifest_path"]) if row.get("manifest_path") else None
    return (
        row.get("state") == CaptureState.COMPLETED.value
        and int(row.get("object_count") or 0) > 0
        and manifest_path is not None
        and manifest_path.is_file()
    )


async def ensure_session_visual(state, session_id: str) -> Path:
    """Path of the session's visual MP4, rendering it first if needed; HTTP 404 with the reason otherwise."""
    # One small lock per session ever downloaded (kept: dropping it safely needs the waiter count).
    lock = _visual_render_locks(state).setdefault(session_id, asyncio.Lock())
    async with lock:
        row = await state.storage.get_capture_session(session_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"session {session_id} not found")
        cached = Path(row["visual_path"]) if row.get("visual_path") else None
        if cached is not None and cached.exists():
            return cached
        return await _render_and_record(state, row, session_id)

async def _render_and_record(state, row: dict, session_id: str) -> Path:
    manifest_path = Path(row["manifest_path"]) if row.get("manifest_path") else None
    if row.get("state") != CaptureState.COMPLETED.value or manifest_path is None or not manifest_path.is_file():
        raise HTTPException(status_code=404, detail="Recording visual not available: the session has no finished render")
    manifest = await asyncio.to_thread(load_session_manifest, manifest_path)
    output_path = manifest_path.parent / f"{session_id}{RECORDING_VISUAL_FILE_SUFFIX}"
    config = getattr(state, "recording_visual_config", DEFAULT_RECORDING_VISUAL_CONFIG)
    logger.info("[%s] rendering recording visual on first download", session_id[:8])
    try:
        await asyncio.to_thread(render_session_recording_visual_blocking, manifest, manifest_path.parent, output_path, config)
    except RecordingVisualUnavailableError as exc:
        raise HTTPException(status_code=404, detail=f"Recording visual not available: {exc}") from exc
    record = _live_or_stored_record(state, row)
    record.visual_path = output_path
    await state.storage.upsert_capture_session(record)
    return output_path


def _live_or_stored_record(state, row: dict):
    # The in-memory record wins so this upsert cannot clobber a newer status held by the manager.
    manager = getattr(state, "capture_manager", None)
    live = manager.get(row["session_id"]) if manager is not None else None
    return live if live is not None else capture_session_record_from_row(row)


def _visual_render_locks(state) -> dict[str, asyncio.Lock]:
    locks = getattr(state, APP_STATE_VISUAL_RENDER_LOCKS_ATTRIBUTE, None)
    if locks is None:
        locks = {}
        setattr(state, APP_STATE_VISUAL_RENDER_LOCKS_ATTRIBUTE, locks)
    return locks
