"""Object-recording exports: manifest, per-format downloads, render status, re-render.

Included into ``recording_router`` (``api/recording_routes.py``), so ``main.py``
is unchanged. The session manifest (``capture_sessions.manifest_path``) is the
index: a format downloads only when its manifest entry is ``completed`` and the
file is on disk; otherwise 404 with the reason (status + error). The raw store
is served from ``capture_sessions.raw_store_path`` (retention clears it).

Big payloads stream: single files through ``FileResponse``, zips through
``stream_zip_members`` (never assembled in memory).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from minimappr.api.ingest_worker_proxy import proxy_json_to_python_worker, should_proxy_ingest_to_python_worker
from minimappr.api.recording_zip_streaming import (
    ZipMember,
    directory_zip_members,
    stream_zip_members,
)
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.core.capture_session_rows import capture_session_record_from_row
from minimappr.core.object_recording_config import (
    EXPORT_FORMAT_ADM,
    EXPORT_FORMAT_AMBIX,
    EXPORT_FORMAT_IAMF,
    EXPORT_FORMAT_RAW,
    EXPORT_FORMAT_STEMS,
    EXPORT_FORMAT_TRAJECTORIES,
    OBJECT_RECORDING_EXPORT_FORMATS,
)
from minimappr.object_render.types import RecordingRenderRequest, RenderStatus
from minimappr.recording_render.artifacts import mark_render_formats, persist_render_result
from minimappr.recording_render.object_trajectory_files import (
    ObjectTrajectoryFileError,
    load_object_trajectory_document,
    trajectory_csv_text,
)
from minimappr.recording_render.raw_store_audio_source import resolve_raw_store_node_id
from minimappr.recording_render.rerender_seam import resolve_recording_rerender_handler
from minimappr.recording_render.session_manifest import (
    SessionManifest,
    SessionManifestValidationError,
    load_session_manifest,
    resolve_manifest_path,
    session_manifest_to_json_dict,
)
from minimappr.recording_store.raw_store_reader import RawRecordingStoreReader, RawStoreReadError

logger = logging.getLogger(__name__)

recording_export_router = APIRouter()

RERENDERABLE_EXPORT_FORMATS: tuple[str, ...] = tuple(
    name for name in OBJECT_RECORDING_EXPORT_FORMATS if name != EXPORT_FORMAT_RAW
)
TRAJECTORY_LAYOUTS = ("json", "csv")
# app.state attribute: session_id -> running re-render task (one per session at a time).
APP_STATE_RERENDER_JOBS_ATTRIBUTE = "recording_rerender_jobs"
_RERENDERABLE_SESSION_STATES = {CaptureState.COMPLETED, CaptureState.FAILED}
_IAMF_MEDIA_TYPE_BY_SUFFIX = {".mp4": "audio/mp4", ".iamf": "application/octet-stream"}


# ── Lookups ───────────────────────────────────────────────────────────────────

async def _session_row(request: Request, session_id: str) -> dict:
    row = await request.app.state.storage.get_capture_session(session_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found")
    return row


def _session_manifest(row: dict) -> tuple[SessionManifest, Path]:
    manifest_path = Path(row["manifest_path"]) if row.get("manifest_path") else None
    if manifest_path is None:
        raise HTTPException(status_code=404, detail="session has no manifest (not rendered yet)")
    if not manifest_path.is_file():
        raise HTTPException(status_code=404, detail=f"session manifest missing on disk: {manifest_path}")
    try:
        return load_session_manifest(manifest_path), manifest_path.parent
    except SessionManifestValidationError as exc:
        raise HTTPException(status_code=500, detail=f"session manifest invalid: {exc}") from exc


def _completed_artifact_path(manifest: SessionManifest, manifest_dir: Path, export_format: str) -> Path:
    entry = manifest.artifact(export_format)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"format {export_format} was not rendered for this session")
    if entry.status != RenderStatus.COMPLETED.value:
        reason = f"format {export_format} is {entry.status}"
        raise HTTPException(status_code=404, detail=f"{reason}: {entry.error}" if entry.error else reason)
    assert entry.path is not None  # loader enforces a path on completed entries
    path = resolve_manifest_path(manifest_dir, entry.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"format {export_format} artifact missing on disk: {path}")
    return path


def _object_member_paths(manifest: SessionManifest, manifest_dir: Path, attribute: str, what: str) -> list[tuple[str, Path]]:
    members: list[tuple[str, Path]] = []
    for entry in manifest.objects:
        stored = getattr(entry, attribute)
        if stored is None:
            continue
        path = resolve_manifest_path(manifest_dir, stored)
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"{what} for {entry.source_id} missing on disk: {path}")
        members.append((entry.source_id, path))
    return members


def _attachment(filename: str) -> dict[str, str]:
    return {"Content-Disposition": f'attachment; filename="{filename}"'}


# ── Routes ────────────────────────────────────────────────────────────────────

@recording_export_router.get("/api/v1/recordings/{session_id}/manifest")
async def recordings_manifest(session_id: str, request: Request):
    manifest, _manifest_dir = _session_manifest(await _session_row(request, session_id))
    return JSONResponse(session_manifest_to_json_dict(manifest))


@recording_export_router.get("/api/v1/recordings/{session_id}/render-status")
async def recordings_render_status(session_id: str, request: Request):
    record = capture_session_record_from_row(await _session_row(request, session_id))
    jobs = getattr(request.app.state, APP_STATE_RERENDER_JOBS_ATTRIBUTE, {})
    return {
        "session_id": session_id,
        "render_status": record.render_status,
        "render_errors": record.render_errors,
        "object_count": record.object_count,
        "render_backend": record.render_backend,
        "manifest_available": record.manifest_path is not None and record.manifest_path.is_file(),
        "raw_store_available": record.raw_store_path is not None and record.raw_store_path.is_dir(),
        "rerender_in_progress": session_id in jobs,
    }


@recording_export_router.get("/api/v1/recordings/{session_id}/download/{export_format}")
async def recordings_download_format(
    session_id: str,
    export_format: str,
    request: Request,
    layout: str = Query("json", description="trajectories only: json or csv"),
):
    if export_format not in OBJECT_RECORDING_EXPORT_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"unknown format {export_format!r}; use one of {list(OBJECT_RECORDING_EXPORT_FORMATS)}",
        )
    row = await _session_row(request, session_id)
    if export_format == EXPORT_FORMAT_RAW:
        return _raw_store_download(session_id, row)

    manifest, manifest_dir = _session_manifest(row)
    artifact_path = _completed_artifact_path(manifest, manifest_dir, export_format)
    if export_format == EXPORT_FORMAT_ADM:
        return FileResponse(artifact_path, media_type="audio/wav", filename=f"{session_id}_adm.wav")
    if export_format == EXPORT_FORMAT_AMBIX:
        return FileResponse(artifact_path, media_type="audio/wav", filename=f"{session_id}_ambix_3oa.wav")
    if export_format == EXPORT_FORMAT_IAMF:
        suffix = artifact_path.suffix.lower()
        if suffix not in _IAMF_MEDIA_TYPE_BY_SUFFIX:
            raise HTTPException(status_code=500, detail=f"IAMF artifact has unexpected suffix {suffix!r}")
        return FileResponse(
            artifact_path, media_type=_IAMF_MEDIA_TYPE_BY_SUFFIX[suffix], filename=f"{session_id}_audio{suffix}"
        )
    if export_format == EXPORT_FORMAT_STEMS:
        return _stems_download(session_id, manifest, manifest_dir, row)
    assert export_format == EXPORT_FORMAT_TRAJECTORIES
    if layout not in TRAJECTORY_LAYOUTS:
        raise HTTPException(status_code=400, detail=f"layout must be one of {list(TRAJECTORY_LAYOUTS)}")
    return await _trajectories_download(session_id, manifest, manifest_dir, layout)


def _raw_store_download(session_id: str, row: dict) -> StreamingResponse:
    raw_store_path = Path(row["raw_store_path"]) if row.get("raw_store_path") else None
    if raw_store_path is None:
        raise HTTPException(status_code=404, detail="raw store not available (never written or removed by retention)")
    if not raw_store_path.is_dir():
        raise HTTPException(status_code=404, detail=f"raw store missing on disk: {raw_store_path}")
    members = directory_zip_members(raw_store_path, archive_prefix=f"{session_id}_raw")
    return StreamingResponse(
        stream_zip_members(members), media_type="application/zip", headers=_attachment(f"{session_id}_raw.zip")
    )


def _stems_download(session_id: str, manifest: SessionManifest, manifest_dir: Path, row: dict) -> StreamingResponse:
    prefix = f"{session_id}_stems"
    members = [
        ZipMember(archive_name=f"{prefix}/{path.name}", source_path=path)
        for _source_id, path in _object_member_paths(manifest, manifest_dir, "stem_file", "stem")
    ]
    if manifest.bed.bed_file is not None:
        bed_path = resolve_manifest_path(manifest_dir, manifest.bed.bed_file)
        if not bed_path.is_file():
            raise HTTPException(status_code=404, detail=f"residual bed missing on disk: {bed_path}")
        members.append(ZipMember(archive_name=f"{prefix}/{bed_path.name}", source_path=bed_path))
    members.append(
        ZipMember(archive_name=f"{prefix}/manifest.json", content=Path(row["manifest_path"]).read_bytes())
    )
    return StreamingResponse(
        stream_zip_members(members), media_type="application/zip", headers=_attachment(f"{prefix}.zip")
    )


async def _trajectories_download(session_id: str, manifest: SessionManifest, manifest_dir: Path, layout: str):
    paths = [path for _source_id, path in _object_member_paths(manifest, manifest_dir, "trajectory_file", "trajectory")]

    def _load_documents() -> list[dict]:
        return [load_object_trajectory_document(path) for path in paths]

    try:
        documents = await asyncio.to_thread(_load_documents)
    except ObjectTrajectoryFileError as exc:
        raise HTTPException(status_code=500, detail=f"trajectory file invalid: {exc}") from exc
    if layout == "csv":
        return PlainTextResponse(
            trajectory_csv_text(documents),
            media_type="text/csv",
            headers=_attachment(f"{session_id}_trajectories.csv"),
        )
    return JSONResponse(
        {"session_id": session_id, "listener_pose": asdict(manifest.listener_pose), "objects": documents},
        headers=_attachment(f"{session_id}_trajectories.json"),
    )


class _RerenderBody(BaseModel):
    # None -> every enabled format except raw (raw is the input, not an output).
    formats: list[str] | None = None


@recording_export_router.post("/api/v1/recordings/{session_id}/rerender", status_code=202)
async def recordings_rerender(session_id: str, request: Request, body: _RerenderBody | None = None):
    state = request.app.state
    body = body or _RerenderBody()
    if should_proxy_ingest_to_python_worker(state):
        return await proxy_json_to_python_worker(
            state,
            method="POST",
            endpoint_path=f"/api/v1/recordings/{session_id}/rerender",
            json_body=body.model_dump(mode="json"),
        )
    row = await _session_row(request, session_id)
    record = _live_or_stored_record(state, row)
    if record.capture_kind != "recording":
        raise HTTPException(status_code=409, detail=f"{record.capture_kind} captures are not object-rendered")
    if record.state not in _RERENDERABLE_SESSION_STATES:
        raise HTTPException(status_code=409, detail=f"session is {record.state.value}; re-render needs it finished")
    if record.raw_store_path is None or not record.raw_store_path.is_dir():
        raise HTTPException(status_code=409, detail="raw store missing (never written or removed by retention)")
    if record.start_time_ns is None or record.end_time_ns is None:
        raise HTTPException(status_code=409, detail="session has no start/end time")
    try:
        node_ids = tuple(RawRecordingStoreReader(record.raw_store_path).node_ids())
    except (RawStoreReadError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=f"raw store unreadable: {exc}") from exc
    if not node_ids:
        raise HTTPException(status_code=409, detail="raw store holds no node audio")
    try:
        resolve_raw_store_node_id(record.raw_store_path, record.stream_key)
    except RawStoreReadError as exc:
        raise HTTPException(status_code=409, detail=f"raw store has no listener audio: {exc}") from exc

    config = state.settings.object_recording_config()
    export_formats = _requested_rerender_formats(body.formats, config.export_formats)
    handler = resolve_recording_rerender_handler(state)
    if handler is None:
        raise HTTPException(status_code=503, detail="re-render pipeline not registered in this process")
    # session_id -> running task (None while the pending status is being persisted).
    jobs: dict[str, asyncio.Task | None] = _rerender_jobs(state)
    if session_id in jobs:
        raise HTTPException(status_code=409, detail="a re-render of this session is already running")

    render_request = RecordingRenderRequest(
        session_id=session_id,
        listener_node_id=record.stream_key,
        node_ids=node_ids,
        start_time_ns=record.start_time_ns,
        end_time_ns=record.end_time_ns,
        raw_store_path=record.raw_store_path,
        work_dir=record.work_dir / f"rerender_{time.time_ns()}",
        export_formats=export_formats,
        render_backend=config.render_backend,
        config=config,
        is_rerender=True,
    )
    # Claim the slot before the first await so a concurrent request gets 409, not a second job.
    jobs[session_id] = None
    try:
        mark_render_formats(record, export_formats, RenderStatus.PENDING.value)
        await state.storage.upsert_capture_session(record)
    except BaseException:
        jobs.pop(session_id, None)
        raise
    jobs[session_id] = asyncio.create_task(_run_rerender_job(state, record, render_request, handler))
    return {
        "session_id": session_id,
        "state": "rerender_queued",
        "export_formats": list(export_formats),
        "node_ids": list(node_ids),
        "render_status": record.render_status,
    }


def _requested_rerender_formats(requested: list[str] | None, enabled: tuple[str, ...]) -> tuple[str, ...]:
    if requested is None:
        formats = tuple(name for name in enabled if name in RERENDERABLE_EXPORT_FORMATS)
    else:
        unknown = sorted(set(requested) - set(RERENDERABLE_EXPORT_FORMATS))
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=f"cannot re-render {unknown}; choose from {list(RERENDERABLE_EXPORT_FORMATS)}",
            )
        formats = tuple(dict.fromkeys(requested))
    if not formats:
        raise HTTPException(status_code=422, detail="no formats to re-render")
    return formats


def _live_or_stored_record(state, row: dict) -> CaptureSessionRecord:
    # Prefer the in-memory record so a later manager upsert cannot clobber our status.
    manager = getattr(state, "capture_manager", None)
    live = manager.get(row["session_id"]) if manager is not None else None
    return live if live is not None else capture_session_record_from_row(row)


def _rerender_jobs(state) -> dict:
    jobs = getattr(state, APP_STATE_RERENDER_JOBS_ATTRIBUTE, None)
    if jobs is None:
        jobs = {}
        setattr(state, APP_STATE_RERENDER_JOBS_ATTRIBUTE, jobs)
    return jobs


async def _run_rerender_job(state, record: CaptureSessionRecord, render_request: RecordingRenderRequest, handler) -> None:
    try:
        result = await handler(render_request)
        # The visual is drawn from the trajectory files the re-render just replaced: drop the cached
        # one so the next ``visual`` download renders it again from the new manifest.
        record.visual_path = None
        await persist_render_result(state.storage, record, result)
    except Exception as exc:  # the job must always leave a terminal status behind
        logger.exception("re-render of %s failed", render_request.session_id)
        mark_render_formats(
            record, render_request.export_formats, RenderStatus.FAILED.value, error=f"re-render failed: {exc}"
        )
        try:
            await state.storage.upsert_capture_session(record)
        except Exception:
            logger.exception("could not persist re-render failure for %s", render_request.session_id)
    finally:
        _rerender_jobs(state).pop(render_request.session_id, None)
