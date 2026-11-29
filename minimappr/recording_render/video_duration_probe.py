"""ffprobe a captured video and derive the exact audio sample count it implies."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


async def _probe_video_target_sample_count(
    video_path: Path,
    sample_rate_hz: int,
) -> int | None:
    """Return the exact 48 kHz audio sample count implied by the video duration."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=duration,duration_ts,time_base,nb_frames,r_frame_rate:format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        logger.warning(
            "ffprobe duration probe failed (rc=%d): %s",
            proc.returncode,
            stderr.decode(errors="replace")[-300:],
        )
        return None

    try:
        data = json.loads(stdout.decode("utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("ffprobe returned invalid JSON: %s", exc)
        return None

    duration_s = _duration_seconds_from_ffprobe_json(data)
    if duration_s is None or duration_s <= 0.0:
        return None
    return max(1, int(round(duration_s * sample_rate_hz)))


def _duration_seconds_from_ffprobe_json(data: dict[str, Any]) -> float | None:
    streams = data.get("streams") or []
    stream = streams[0] if streams else {}

    duration_ts = stream.get("duration_ts")
    time_base = stream.get("time_base")
    if duration_ts is not None and time_base:
        num, den = _parse_rational(str(time_base))
        if num > 0 and den > 0:
            return float(duration_ts) * num / den

    duration = stream.get("duration") or (data.get("format") or {}).get("duration")
    if duration is not None:
        try:
            return float(duration)
        except (TypeError, ValueError):
            return None

    nb_frames = stream.get("nb_frames")
    frame_rate = stream.get("r_frame_rate")
    if nb_frames is not None and frame_rate:
        num, den = _parse_rational(str(frame_rate))
        if num > 0 and den > 0:
            return float(nb_frames) * den / num
    return None


def _parse_rational(value: str) -> tuple[int, int]:
    if "/" not in value:
        try:
            return int(value), 1
        except ValueError:
            return 0, 0
    left, right = value.split("/", 1)
    try:
        return int(left), int(right)
    except ValueError:
        return 0, 0
