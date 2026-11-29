"""Speech / transcript HTTP routes (``speech_router``, included from ``main.py``).

Legacy routes (moved from ``main.py`` unchanged): ``GET /api/v1/transcripts``,
``GET /api/v1/transcripts/{id}``, ``GET /api/v1/transcripts/{id}/audio``.

Hand-off API for the (future) LLM workflow
-----------------------------------------
``GET /api/v1/speech/transcripts`` and ``GET /api/v1/speech/conversations/{id}``
return utterances in audio-time order (``utterance_start_ns``, else the clip
start; ties by id) with an opaque keyset cursor. Pass ``next_cursor`` back as
``cursor`` with the SAME filters to get the next page; ``next_cursor`` is null on
the last page. Paging never duplicates or skips a row that existed when the page
was read, and rows inserted later at or after the cursor position appear on a
later page. A row inserted later with an audio time BEFORE the cursor (a late
utterance) is not revisited: re-query its time window to pick it up.

Utterance object (stable; additive changes only)::

    {"id": str, "text": str, "language": str|null, "confidence": float|null,
     "stt_engine": str|null, "stt_model": str|null,
     "node_id": str|null, "sensor_id": str|null,
     "attribution_tier": "track_position"|"node_bearing"|"node_only"|null,
     "track_id": str|null, "zone_ids": [str], "conversation_id": str|null,
     "utterance_start_ns": int|null, "utterance_end_ns": int|null,   # voiced span, audio time
     "clip_start_ns": int, "clip_end_ns": int,                        # extracted clip incl. rolls
     "extraction_method": str|null,
     "word_timings": [{"word", "start_ns", "end_ns", "confidence"}]|null,  # null = engine has none
     "speech_probability": float|null, "detection_id": str|null, "created_ns": int,
     "has_audio": bool, "audio_url": str|null}

Errors: 400 for a malformed cursor or ``start_ns >= end_ns``; 422 for an unknown
``attribution_tier``; 404 for a conversation with no utterances.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from minimappr.api.transcript_live_relay import TRANSCRIPT_LIVE_RELAY_STATE_ATTRIBUTE
from minimappr.api.transcript_row_views import transcript_api_view
from minimappr.core.speech_contracts import AttributionTier, TranscriptPage, TranscriptQuery

speech_router = APIRouter()


@dataclass(frozen=True, slots=True)
class TranscriptQueryApiConfig:
    default_page_size: int = 200
    # Matches the storage clamp in ``storage/transcript_store.py``.
    max_page_size: int = 2000


TRANSCRIPT_QUERY_API_CONFIG = TranscriptQueryApiConfig()


def _require_storage_state(request: Request):
    if not hasattr(request.app.state, "storage"):
        raise RuntimeError("Storage is not initialized")
    return request.app.state


async def _query_transcript_page(request: Request, query: TranscriptQuery) -> TranscriptPage:
    if query.start_ns is not None and query.end_ns is not None and query.start_ns >= query.end_ns:
        raise HTTPException(status_code=400, detail="start_ns must be before end_ns")
    state = _require_storage_state(request)
    try:
        return await state.storage.query_transcripts(query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _utterance_bounds_ns(utterance: dict) -> tuple[int, int]:
    """Voiced span when the row has one, else the clip (legacy rows)."""
    start_ns = utterance["utterance_start_ns"]
    end_ns = utterance["utterance_end_ns"]
    return (
        start_ns if start_ns is not None else utterance["clip_start_ns"],
        end_ns if end_ns is not None else utterance["clip_end_ns"],
    )


@speech_router.get("/api/v1/speech/status")
async def speech_status(request: Request) -> dict:
    state = _require_storage_state(request)
    relay = getattr(state, TRANSCRIPT_LIVE_RELAY_STATE_ATTRIBUTE, None)
    relay_stats = relay.stats() if relay is not None else None
    fusion_node = getattr(state, "fusion_node", None)
    speech_pipeline = getattr(fusion_node, "speech_pipeline", None)
    if speech_pipeline is None:
        # Split process_role=api: the pipeline lives in the ingest process.
        return {
            "enabled": bool(state.settings.stt_enabled),
            "pipeline_kind": None,
            "available": False,
            "live_relay": relay_stats,
        }
    # The pipeline's own ``available`` (False: enabled but no buffer / VAD model) wins.
    return {"available": True, **speech_pipeline.status(), "live_relay": relay_stats}


@speech_router.get("/api/v1/speech/transcripts")
async def query_speech_transcripts(
    request: Request,
    start_ns: int | None = Query(default=None, description="Inclusive audio-time lower bound (ns)."),
    end_ns: int | None = Query(default=None, description="Exclusive audio-time upper bound (ns)."),
    zone_id: str | None = Query(default=None),
    track_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    node_id: str | None = Query(default=None),
    attribution_tier: AttributionTier | None = Query(default=None),
    cursor: str | None = Query(default=None, description="next_cursor from the previous page."),
    limit: int = Query(
        default=TRANSCRIPT_QUERY_API_CONFIG.default_page_size, ge=1, le=TRANSCRIPT_QUERY_API_CONFIG.max_page_size
    ),
) -> dict:
    """Filtered utterance page: ``{"transcripts": [utterance], "count": int, "next_cursor": str|null}``.

    Filters are AND-ed; ``zone_id`` matches any zone in the utterance's ``zone_ids``.
    """
    page = await _query_transcript_page(
        request,
        TranscriptQuery(
            start_ns=start_ns,
            end_ns=end_ns,
            zone_id=zone_id,
            track_id=track_id,
            conversation_id=conversation_id,
            node_id=node_id,
            attribution_tier=attribution_tier,
            cursor=cursor,
            limit=limit,
        ),
    )
    utterances = [transcript_api_view(row) for row in page.rows]
    return {"transcripts": utterances, "count": len(utterances), "next_cursor": page.next_cursor}


@speech_router.get("/api/v1/speech/conversations/{conversation_id}")
async def get_speech_conversation(
    conversation_id: str,
    request: Request,
    cursor: str | None = Query(default=None),
    limit: int = Query(
        default=TRANSCRIPT_QUERY_API_CONFIG.max_page_size, ge=1, le=TRANSCRIPT_QUERY_API_CONFIG.max_page_size
    ),
) -> dict:
    """One conversation's utterances in audio-time order.

    ``{"conversation_id": str, "utterances": [utterance], "count": int,
    "next_cursor": str|null, "zone_ids": [str], "track_ids": [str], "node_ids": [str],
    "start_ns": int|null, "end_ns": int|null}`` -- the summary fields cover this page;
    ``start_ns``/``end_ns`` use the voiced span (clip bounds for legacy rows).
    """
    page = await _query_transcript_page(
        request, TranscriptQuery(conversation_id=conversation_id, cursor=cursor, limit=limit)
    )
    if not page.rows and cursor is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    utterances = [transcript_api_view(row) for row in page.rows]
    bounds = [_utterance_bounds_ns(utterance) for utterance in utterances]
    return {
        "conversation_id": conversation_id,
        "utterances": utterances,
        "count": len(utterances),
        "next_cursor": page.next_cursor,
        "zone_ids": sorted({zone_id for utterance in utterances for zone_id in utterance["zone_ids"]}),
        "track_ids": sorted({u["track_id"] for u in utterances if u["track_id"] is not None}),
        "node_ids": sorted({u["node_id"] for u in utterances if u["node_id"] is not None}),
        "start_ns": min(start for start, _ in bounds) if bounds else None,
        "end_ns": max(end for _, end in bounds) if bounds else None,
    }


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
    # Retention switched off means text only from now on, not "until the next cleanup cycle".
    if not state.settings.speech_config().audio_retention_enabled:
        raise HTTPException(status_code=404, detail="Transcript audio retention is disabled")
    row = await state.storage.get_transcript(transcript_id)
    if row is None or not row.get("audio_path"):
        raise HTTPException(status_code=404, detail="Transcript audio not found")
    audio_path = Path(str(row["audio_path"]))
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Transcript audio not found")
    return FileResponse(path=audio_path, media_type="audio/wav")
