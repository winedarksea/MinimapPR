"""``GET /api/v1/audio-outages`` (``audio_outage_router``): lost audio, for finding its cause.

Read from the shared database, so a split ``process_role=api`` process answers
too. An outage appears about a second after the node has been silent for the
late-audio window, daily totals within about a minute.

``server_*_ns`` are on the server's clock, to be matched with other logs;
``capture_*_ns`` are on the node's, which may not be set.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel

from minimappr.core.ingest_health import failure_counter_changes
from minimappr.storage.audio_outage_store import NANOSECONDS_PER_DAY, AudioOutageRow

audio_outage_router = APIRouter()

_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class AudioOutageApiConfig:
    default_days: int = 7
    max_days: int = 366
    default_limit: int = 100
    max_limit: int = 1000


AUDIO_OUTAGE_API_CONFIG = AudioOutageApiConfig()


class AudioOutageView(BaseModel):
    id: str
    node_id: str
    ongoing: bool
    server_start_ns: int
    server_end_ns: int | None  # None: ongoing, or the end was not seen.
    capture_start_ns: int
    capture_end_ns: int | None
    # Until uploads resumed; for an ongoing outage, so far. None: end or duration unknown.
    silent_seconds: float | None
    # None: ongoing, or not measurable: the node restarted (also when it did so with
    # audio from before still unsent), or the end was not seen.
    lost_seconds: float | None
    # Zero with audio lost: the node itself failed to capture it.
    lost_frames: int | None
    node_restarted: bool
    # The server stopping began it.
    server_was_stopped: bool
    # A server stop during it, whatever began it.
    server_stopped_ns: int | None
    # After a server was killed, lost_seconds may be too high by this much.
    start_uncertain_seconds: float
    # The server's clock was changed while it was stopped: the times do not tell the duration.
    times_uncertain: bool
    # None: not watched for the whole outage.
    server_longest_stall_seconds: float | None
    server_stalled_seconds: float | None
    # Failure counters, last failure and signal strength on either side.
    node_state_before: dict | None
    node_state_after: dict | None
    failure_counter_changes: dict[str, int]


class DailyAudioLossView(BaseModel):
    node_id: str
    day_utc: str
    lost_seconds: float
    short_gap_count: int
    short_gap_lost_seconds: float
    outage_count: int
    outages_with_unknown_loss: int
    outages_without_record: int


class AudioOutagesResponse(BaseModel):
    generated_ns: int
    outages: list[AudioOutageView]
    daily: list[DailyAudioLossView]


def _outage_view(row: AudioOutageRow, now_ns: int) -> AudioOutageView:
    silence_end_ns = now_ns if row.is_open else row.server_end_ns
    values = {name: getattr(row, name) for name in AudioOutageView.model_fields if hasattr(row, name)}
    return AudioOutageView(
        **values,
        ongoing=row.is_open,
        silent_seconds=(
            None
            if silence_end_ns is None or row.times_uncertain
            else max(0, silence_end_ns - row.server_start_ns) / _NANOSECONDS_PER_SECOND
        ),
        failure_counter_changes=failure_counter_changes(row.node_state_before, row.node_state_after),
    )


@audio_outage_router.get("/api/v1/audio-outages", response_model=AudioOutagesResponse)
async def list_audio_outages(
    request: Request,
    node_id: str | None = Query(default=None),
    days: int = Query(default=AUDIO_OUTAGE_API_CONFIG.default_days, ge=1, le=AUDIO_OUTAGE_API_CONFIG.max_days),
    limit: int = Query(default=AUDIO_OUTAGE_API_CONFIG.default_limit, ge=1, le=AUDIO_OUTAGE_API_CONFIG.max_limit),
) -> AudioOutagesResponse:
    """Outages (newest first, at most ``limit``) and daily totals of the last ``days`` UTC days."""
    state = request.app.state
    if not hasattr(state, "storage"):
        raise RuntimeError("Storage is not initialized")
    now_ns = time.time_ns()
    since_ns = now_ns - now_ns % NANOSECONDS_PER_DAY - (days - 1) * NANOSECONDS_PER_DAY
    outages = await state.storage.list_audio_outages(node_id=node_id, since_ns=since_ns, limit=limit)
    daily = await state.storage.list_daily_audio_loss(node_id=node_id, since_ns=since_ns)
    return AudioOutagesResponse(
        generated_ns=now_ns,
        outages=[_outage_view(row, now_ns) for row in outages],
        daily=[
            DailyAudioLossView(
                node_id=daily_node_id,
                day_utc=datetime.fromtimestamp(day_start_ns // _NANOSECONDS_PER_SECOND, timezone.utc).date().isoformat(),
                **asdict(totals),
            )
            for daily_node_id, day_start_ns, totals in daily
        ],
    )
