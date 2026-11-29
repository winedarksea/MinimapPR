"""Speech / transcript HTTP routes (C3 stub router, included from ``main.py``).

The three ``/api/v1/transcripts`` routes moved here from ``main.py`` unchanged.
``GET /api/v1/speech/status`` reports the pipeline the fusion node built.
S4 adds the zone / time / track / conversation query with a cursor
(``Storage.query_transcripts(TranscriptQuery) -> TranscriptPage``) and the
split-process live relay here.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

speech_router = APIRouter()


def _require_storage_state(request: Request):
    if not hasattr(request.app.state, "storage"):
        raise RuntimeError("Storage is not initialized")
    return request.app.state


@speech_router.get("/api/v1/speech/status")
async def speech_status(request: Request) -> dict:
    state = _require_storage_state(request)
    fusion_node = getattr(state, "fusion_node", None)
    speech_pipeline = getattr(fusion_node, "speech_pipeline", None)
    if speech_pipeline is None:
        # Split process_role=api: the pipeline lives in the ingest process.
        return {"enabled": bool(state.settings.stt_enabled), "pipeline_kind": None, "available": False}
    return {**speech_pipeline.status(), "available": True}


@speech_router.get("/api/v1/transcripts")
async def list_transcripts(
    request: Request,
    since_ns: int | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
) -> list[dict]:
    state = _require_storage_state(request)
    return await state.storage.list_transcripts(since_ns=since_ns, limit=limit)


@speech_router.get("/api/v1/transcripts/{transcript_id}")
async def get_transcript(transcript_id: str, request: Request) -> dict:
    """Return one persisted transcript for the transcript-review view."""
    state = _require_storage_state(request)
    row = await state.storage.get_transcript(transcript_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Transcript not found")
    return row


@speech_router.get("/api/v1/transcripts/{transcript_id}/audio")
async def get_transcript_audio(transcript_id: str, request: Request) -> FileResponse:
    state = _require_storage_state(request)
    row = await state.storage.get_transcript(transcript_id)
    if row is None or not row.get("audio_path"):
        raise HTTPException(status_code=404, detail="Transcript audio not found")
    audio_path = Path(str(row["audio_path"]))
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Transcript audio not found")
    return FileResponse(path=audio_path, media_type="audio/wav")
