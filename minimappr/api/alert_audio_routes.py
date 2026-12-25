"""``GET /api/v1/alerts/{id}/audio``: the sound that raised the alert.

Only an alert from before evidence existed falls back to its detection's audio, which a
later call may have replaced. An alert whose evidence was not kept says why instead.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from minimappr.audio_processing.wav_serving import level_report_headers, listening_wav_bytes
from minimappr.storage.evidence_clip_queries import (
    AUDIO_SOURCE_DETECTION,
    AUDIO_SOURCE_EVIDENCE,
    alert_audio_view,
)

alert_audio_router = APIRouter()

AUDIO_SOURCE_HEADER = "X-Minimappr-Alert-Audio-Source"


def _existing_file_inside(path: Path, root: Path) -> Path | None:
    resolved = path.resolve()
    return resolved if resolved.is_file() and resolved.is_relative_to(root.resolve()) else None


@alert_audio_router.get("/api/v1/alerts/{alert_id}/audio")
async def get_alert_audio(
    alert_id: str,
    request: Request,
    download: bool = Query(default=False),
    level: Literal["listening", "canonical"] = Query(default="listening"),
) -> Response:
    storage = getattr(request.app.state, "storage", None)
    settings = getattr(request.app.state, "settings", None)
    if storage is None or settings is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    alert = await storage.get_alert(alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    view = alert_audio_view(alert, now_ns=time.time_ns())
    source = view["audio_source"]
    audio_path: Path | None = None
    if source == AUDIO_SOURCE_EVIDENCE:
        root = settings.evidence_clip_config().clip_dir
        audio_path = root / alert["evidence_file_name"]
    elif source == AUDIO_SOURCE_DETECTION:
        root = Path(settings.snippet_dir)
        snippet_path = await storage.snippet_path_for_detection(alert["detection_id"])
        audio_path = Path(snippet_path) if snippet_path else None
    if audio_path is None:
        reason = view["audio_unavailable_reason"] or source
        raise HTTPException(status_code=404, detail=f"No audio for this alert ({reason})")
    audio_file = await asyncio.to_thread(_existing_file_inside, audio_path, root)
    if audio_file is None:
        raise HTTPException(status_code=404, detail="Audio file no longer exists")

    file_name = f"alert_{alert_id}_{source}_{level}.wav"
    headers = {
        "Content-Disposition": f'{"attachment" if download else "inline"}; filename="{file_name}"',
        AUDIO_SOURCE_HEADER: source,
    }
    try:
        # Read here, not by a ``FileResponse``: cleanup may delete the file until it is open.
        if level == "canonical":
            wav_bytes = await asyncio.to_thread(audio_file.read_bytes)
        else:
            wav_bytes, report = await asyncio.to_thread(
                listening_wav_bytes, audio_file, settings.audio_processing_config_path
            )
            headers.update(level_report_headers(report))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Audio file no longer exists") from None
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
