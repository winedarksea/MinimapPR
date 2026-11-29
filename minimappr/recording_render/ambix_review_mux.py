"""Mux a 4-channel AmbiX WAV as stereo-folded AAC into an MP4 for review exports."""

from __future__ import annotations

import asyncio
from pathlib import Path


async def _ambix_aac_mux(
    video_path: Path,
    ambix_wav: Path,
    output_path: Path,
    offset_s: float,
) -> None:
    """Mux 4-channel AmbiX WAV as AAC into MP4 for review exports."""
    itsoffset_args: list[str] = []
    if abs(offset_s) > 0.001:
        itsoffset_args = ["-itsoffset", f"{offset_s:.6f}"]

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        *itsoffset_args,
        "-i", str(ambix_wav),
        "-filter:a", "pan=stereo|c0=0.707*c0+0.5*c1+0.5*c2|c1=0.707*c0-0.5*c1+0.5*c2",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "320k",
        "-map", "0:v:0", "-map", "1:a:0",
        str(output_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg AmbiX mux failed (rc={proc.returncode}): "
            f"{stderr.decode(errors='replace')[-500:]}"
        )
