"""Recording / capture HTTP routes (moved out of ``main.py`` by the C1 contract).

Same paths and response shapes as before. ``/api/v1/capture/*`` is the raw
capture API; ``/api/v1/recordings*`` adapts it to the frontend's
RecordingSession / RecordingLibraryEntry shapes. Object-recording
exports (R12: manifest, ``/download/{format}`` for adm/ambix/iamf/stems/
trajectories/raw, render status, re-render) live in
``api/recording_export_routes.py`` and are included below; ``main.py`` only
includes this router.

Session length is capped by ``object_recording_max_duration_seconds``
(``Settings.object_recording_config().max_duration_seconds``); calibration
captures keep their own ``calibration_max_duration_s`` cap.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from minimappr.api.capture_route_support import (
    build_capture_start_request,
    capture_pipeline_available,
    capture_pipeline_unavailable_reason,
)
from minimappr.api.capture_work_dir import DEFAULT_CAPTURE_WORK_DIR, resolve_contained_capture_work_dir
from minimappr.api.recording_visual_download import ensure_session_visual, session_visual_available
from minimappr.api.recording_export_routes import APP_STATE_RERENDER_JOBS_ATTRIBUTE, recording_export_router
from minimappr.api.recording_session_views import (
    broadcast_recording_status,
    capture_state_to_recording_status,
    session_record_to_recording_session,
)
from minimappr.api.ingest_worker_proxy import (
    ingest_runtime_base_url,
    proxy_json_to_python_worker,
    should_proxy_ingest_to_python_worker,
)
from minimappr.config import Settings
from minimappr.core.capture_session import CaptureSessionManager, CaptureState
from minimappr.core.capture_session_rows import (
    capture_session_record_from_row,
    delete_capture_session_raw_store,
    delete_capture_session_rendered_files,
)
from minimappr.storage.db import Storage

recording_router = APIRouter()


def resolve_recording_max_duration_seconds(settings: Settings, requested_seconds: float | None) -> float:
    """Requested length clamped to the configured cap; no request means the cap."""
    cap_seconds = settings.object_recording_config().max_duration_seconds
    if requested_seconds is None:
        return cap_seconds
    if requested_seconds <= 0.0:
        raise HTTPException(status_code=422, detail="max_duration_s must be > 0")
    return min(float(requested_seconds), cap_seconds)


# ── Capture API ────────────────────────────────────────────────────────────────

class _CaptureStartBody(BaseModel):
    stream_key: str
    # None -> object_recording_max_duration_seconds; larger values are clamped to it.
    max_duration_s: float | None = None
    video_source: str | None = None
    libcamera_mode: bool = False
    deployment_profile: str = "auto"
    work_dir: str | None = None
    capture_kind: str = "recording"


@recording_router.post("/api/v1/capture/start")
async def capture_start(request: Request, body: _CaptureStartBody):
    state = request.app.state
    manager: CaptureSessionManager = state.capture_manager
    if should_proxy_ingest_to_python_worker(state):
        return await proxy_json_to_python_worker(
            state,
            method="POST",
            endpoint_path="/api/v1/capture/start",
            json_body=body.model_dump(mode="json"),
        )
    if not capture_pipeline_available(state):
        raise HTTPException(
            status_code=503,
            detail=capture_pipeline_unavailable_reason(state),
        )

    work_dir_path = resolve_contained_capture_work_dir(body.work_dir)
    req = await build_capture_start_request(
        state,
        stream_key=body.stream_key,
        work_dir_path=work_dir_path,
        max_duration_s=resolve_recording_max_duration_seconds(state.settings, body.max_duration_s),
        video_source=body.video_source,
        libcamera_mode=body.libcamera_mode,
        deployment_profile=body.deployment_profile,
        capture_kind=body.capture_kind,
    )
    record = await manager.start(req)

    if record.state == CaptureState.FAILED:
        raise HTTPException(status_code=500, detail=record.error or "capture start failed")

    storage: Storage = state.storage
    await storage.upsert_capture_session(record)
    await broadcast_recording_status(state, record)

    return {
        "session_id": record.session_id,
        "state": record.state.value,
        "stream_key": record.stream_key,
        "range_lease_id": record.range_lease_id,
        "start_time_ns": record.start_time_ns,
        # What the server's own limits left of the length asked for.
        "max_duration_s": record.max_duration_seconds,
    }


@recording_router.post("/api/v1/capture/{session_id}/stop")
async def capture_stop(session_id: str, request: Request):
    state = request.app.state
    manager: CaptureSessionManager = state.capture_manager
    settings: Settings = state.settings
    if should_proxy_ingest_to_python_worker(state):
        return await proxy_json_to_python_worker(
            state,
            method="POST",
            endpoint_path=f"/api/v1/capture/{session_id}/stop",
        )
    if not capture_pipeline_available(state):
        raise HTTPException(
            status_code=503,
            detail=capture_pipeline_unavailable_reason(state),
        )
    sidecar_url = "" if settings.ingest_backend == "python" else ingest_runtime_base_url(settings)

    try:
        record = await manager.stop(session_id, sidecar_url)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found")
    except ValueError as exc:
        record = manager.get(session_id)
        if record is not None and record.state in {
            CaptureState.AWAITING_FINAL_TRACKS,
            CaptureState.PROCESSING,
            CaptureState.COMPLETED,
            CaptureState.FAILED,
        }:
            return {
                "session_id": record.session_id,
                "state": record.state.value,
                "end_time_ns": record.end_time_ns,
            }
        raise HTTPException(status_code=409, detail=str(exc))

    storage: Storage = state.storage
    await storage.upsert_capture_session(record)
    await broadcast_recording_status(state, record)

    return {
        "session_id": record.session_id,
        "state": record.state.value,
        "end_time_ns": record.end_time_ns,
    }


@recording_router.get("/api/v1/capture/{session_id}/status")
async def capture_status(session_id: str, request: Request):
    state = request.app.state
    if should_proxy_ingest_to_python_worker(state):
        return await proxy_json_to_python_worker(
            state,
            method="GET",
            endpoint_path=f"/api/v1/capture/{session_id}/status",
        )
    manager: CaptureSessionManager = state.capture_manager
    record = manager.get(session_id)
    if record is None:
        # Fall back to DB for completed / failed sessions that left memory.
        storage: Storage = state.storage
        row = await storage.get_capture_session(session_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"session {session_id} not found")
        return row
    return {
        "session_id": record.session_id,
        "state": record.state.value,
        "stream_key": record.stream_key,
        "range_lease_id": record.range_lease_id,
        "start_time_ns": record.start_time_ns,
        "end_time_ns": record.end_time_ns,
        "first_frame_pts_ns": record.first_frame_pts_ns,
        "ambix_path": str(record.ambix_path) if record.ambix_path else None,
        "iamf_path": str(record.iamf_path) if record.iamf_path else None,
        "object_path": str(record.object_path) if record.object_path else None,
        "visual_path": str(record.visual_path) if record.visual_path else None,
        "youtube_path": str(record.youtube_path) if record.youtube_path else None,
        "error": record.error,
        "created_ns": record.created_ns,
    }


@recording_router.get("/api/v1/capture")
async def capture_list(request: Request):
    state = request.app.state
    if should_proxy_ingest_to_python_worker(state):
        return await proxy_json_to_python_worker(
            state,
            method="GET",
            endpoint_path="/api/v1/capture",
        )
    manager: CaptureSessionManager = state.capture_manager
    records = manager.list_sessions()
    return [
        {
            "session_id": r.session_id,
            "state": r.state.value,
            "stream_key": r.stream_key,
            "created_ns": r.created_ns,
            "error": r.error,
        }
        for r in records
    ]


# ── Recordings API (Frontend Adapter) ─────────────────────────────────────────
# Maps the frontend's RecordingSession / RecordingLibraryEntry shapes to the
# existing CaptureSessionManager and Storage layer.

class _StartRecordingBody(BaseModel):
    listener_node_id: str
    include_ambisonics: bool = True
    include_iamf: bool = True
    include_video: bool = True
    camera_source: str | None = None
    capture_kind: str = "recording"


@recording_router.post("/api/v1/recordings")
async def recordings_start(request: Request, body: _StartRecordingBody):
    """Start a new recording session (frontend adapter).

    Translates the frontend's StartRecordingRequest into a CaptureStartRequest,
    resolving listener_node_id → stream_key and deriving channel_sensor_ids
    from the node's sensor_offsets_m.
    """
    state = request.app.state
    manager: CaptureSessionManager = state.capture_manager
    settings: Settings = state.settings
    storage: Storage = state.storage
    if should_proxy_ingest_to_python_worker(state):
        return await proxy_json_to_python_worker(
            state,
            method="POST",
            endpoint_path="/api/v1/recordings",
            json_body=body.model_dump(mode="json"),
        )

    if not capture_pipeline_available(state):
        raise HTTPException(
            status_code=503,
            detail=capture_pipeline_unavailable_reason(state),
        )

    stream_key = body.listener_node_id
    work_dir_path = DEFAULT_CAPTURE_WORK_DIR
    req = await build_capture_start_request(
        state,
        stream_key=stream_key,
        work_dir_path=work_dir_path,
        max_duration_s=(
            settings.calibration_max_duration_s
            if body.capture_kind == "calibration"
            else resolve_recording_max_duration_seconds(settings, None)
        ),
        video_source=body.camera_source,
        record_video=body.include_video,
        include_iamf=body.include_iamf,
        capture_kind=body.capture_kind,
    )

    record = await manager.start(req)
    if record.state == CaptureState.FAILED:
        raise HTTPException(status_code=500, detail=record.error or "capture start failed")

    await storage.upsert_capture_session(record)
    await broadcast_recording_status(state, record)
    return session_record_to_recording_session(record)


@recording_router.patch("/api/v1/recordings/{session_id}/stop")
async def recordings_stop(session_id: str, request: Request):
    """Stop an active recording session (frontend adapter)."""
    state = request.app.state
    manager: CaptureSessionManager = state.capture_manager
    settings: Settings = state.settings
    if should_proxy_ingest_to_python_worker(state):
        return await proxy_json_to_python_worker(
            state,
            method="PATCH",
            endpoint_path=f"/api/v1/recordings/{session_id}/stop",
        )

    if not capture_pipeline_available(state):
        raise HTTPException(status_code=503, detail=capture_pipeline_unavailable_reason(state))

    sidecar_url = "" if settings.ingest_backend == "python" else ingest_runtime_base_url(settings)

    try:
        record = await manager.stop(session_id, sidecar_url)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found")
    except ValueError as exc:
        record = manager.get(session_id)
        if record is not None and record.state in {
            CaptureState.AWAITING_FINAL_TRACKS,
            CaptureState.PROCESSING,
            CaptureState.COMPLETED,
            CaptureState.FAILED,
        }:
            return session_record_to_recording_session(record)
        raise HTTPException(status_code=409, detail=str(exc))

    storage: Storage = state.storage
    await storage.upsert_capture_session(record)
    await broadcast_recording_status(state, record)
    return session_record_to_recording_session(record)


@recording_router.get("/api/v1/recordings/{session_id}")
async def recordings_get(session_id: str, request: Request):
    """Get a single recording session status (frontend adapter)."""
    state = request.app.state
    manager: CaptureSessionManager = state.capture_manager

    record = manager.get(session_id)
    if record is not None:
        return session_record_to_recording_session(record)

    # Fall back to DB for completed/failed sessions no longer in memory.
    storage: Storage = state.storage
    row = await storage.get_capture_session(session_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found")

    record = capture_session_record_from_row(row)
    return session_record_to_recording_session(record)


@recording_router.get("/api/v1/recordings")
async def recordings_list(request: Request):
    """List all recording sessions (frontend adapter)."""
    state = request.app.state
    storage: Storage = state.storage
    rows = await storage.list_capture_sessions(limit=200)

    results = []
    for row in rows:
        started_at_ms = (row["start_time_ns"] / 1_000_000) if row.get("start_time_ns") else None
        ended_at_ms = (row["end_time_ns"] / 1_000_000) if row.get("end_time_ns") else None
        duration_seconds = None
        if row.get("start_time_ns") and row.get("end_time_ns"):
            duration_seconds = (row["end_time_ns"] - row["start_time_ns"]) / 1_000_000_000.0

        iamf_path = Path(row["iamf_path"]) if row.get("iamf_path") else None
        ambix_path = Path(row["ambix_path"]) if row.get("ambix_path") else None
        object_path = Path(row["object_path"]) if row.get("object_path") else None
        youtube_path = Path(row["youtube_path"]) if row.get("youtube_path") else None

        results.append({
            "session_id": row["session_id"],
            "started_at_ms": started_at_ms or 0.0,
            "ended_at_ms": ended_at_ms,
            "duration_seconds": duration_seconds,
            "listener_node_id": row["stream_key"],
            "capture_kind": row.get("capture_kind") or "recording",
            "ambisonics_available": ambix_path is not None and ambix_path.exists() if ambix_path else False,
            "iamf_available": iamf_path is not None and iamf_path.exists() if iamf_path else False,
            "object_available": object_path is not None and object_path.exists() if object_path else False,
            "visual_available": session_visual_available(row),
            "video_available": youtube_path is not None and youtube_path.exists() if youtube_path else False,
            "size_bytes": None,
            "status": capture_state_to_recording_status(CaptureState(row["state"])),
            "error_message": row.get("error"),
            "stop_reason": row.get("stop_reason"),
        })

    return results


@recording_router.delete("/api/v1/recordings/{session_id}")
async def recordings_delete(session_id: str, request: Request):
    """Delete a recording session and its artifacts."""
    state = request.app.state
    if should_proxy_ingest_to_python_worker(state):
        return await proxy_json_to_python_worker(
            state,
            method="DELETE",
            endpoint_path=f"/api/v1/recordings/{session_id}",
        )
    manager: CaptureSessionManager = state.capture_manager
    storage: Storage = state.storage
    # A running re-render upserts the row when it finishes and would resurrect it.
    if session_id in getattr(state, APP_STATE_RERENDER_JOBS_ATTRIBUTE, {}):
        raise HTTPException(status_code=409, detail=f"session {session_id} is re-rendering; delete it when done")

    record = manager.get(session_id)
    row = await storage.get_capture_session(session_id)
    if record is None and row is None:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found")

    # If the session is still active, stop it first.
    if record is not None and record.state == CaptureState.RECORDING:
        settings: Settings = state.settings
        sidecar_url = "" if settings.ingest_backend == "python" else ingest_runtime_base_url(settings)
        try:
            await manager.stop(session_id, sidecar_url)
        except (KeyError, ValueError):
            pass

    # Clean up artifacts from disk; re-read because stopping may persist final paths.
    row = await storage.get_capture_session(session_id)
    if row is not None:
        # Raw stores can be many GB: never rmtree on the (possibly ingest) event loop.
        await asyncio.to_thread(delete_capture_session_rendered_files, row)
        await asyncio.to_thread(delete_capture_session_raw_store, row)

    # Remove from in-memory manager.
    manager._sessions.pop(session_id, None)
    await storage.delete_large_artifacts_for_session(session_id)
    await storage.delete_capture_session(session_id)

    return Response(status_code=204)


@recording_router.get("/api/v1/recordings/{session_id}/download")
async def recordings_download(session_id: str, format: str = Query(...), request: Request = None):
    """Download a recording artifact by format (ambisonics, iamf, video)."""
    state = request.app.state
    storage: Storage = state.storage

    row = await storage.get_capture_session(session_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found")

    if format == "iamf":
        path = row.get("iamf_path")
        if not path or not Path(path).exists():
            raise HTTPException(status_code=404, detail="IAMF file not available")
        return FileResponse(
            path,
            media_type="application/octet-stream",
            filename=f"{session_id}_audio.iamf",
        )
    elif format == "video":
        path = row.get("youtube_path")
        if not path or not Path(path).exists():
            raise HTTPException(status_code=404, detail="Video file not available")
        return FileResponse(
            path,
            media_type="video/mp4",
            filename=f"{session_id}_youtube.mp4",
        )
    elif format in ("ambisonics", "ambix"):
        path = row.get("ambix_path")
        if path and Path(path).exists():
            return FileResponse(
                path,
                media_type="audio/wav",
                filename=f"{session_id}_ambix.wav",
            )
        raise HTTPException(status_code=404, detail="Ambisonics file not available")
    elif format in ("object", "object-wav", "selected-object"):
        path = row.get("object_path")
        if path and Path(path).exists():
            return FileResponse(
                path,
                media_type="audio/wav",
                filename=f"{session_id}_object.wav",
            )
        raise HTTPException(status_code=404, detail="Selected object file not available")
    elif format in ("visual", "recording-visual"):
        # Rendered on the first request (blocking, off the loop), cached after.
        path = await ensure_session_visual(state, session_id)
        return FileResponse(path, media_type="video/mp4", filename=f"{session_id}_visual.mp4")
    else:
        raise HTTPException(status_code=400, detail=f"Unknown format: {format}. Use ambisonics, object, iamf, visual, or video.")


# Object-recording exports (manifest, per-format downloads, render status, re-render).
recording_router.include_router(recording_export_router)
