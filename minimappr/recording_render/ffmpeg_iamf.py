"""ffmpeg IAMF encode, IAMF stream-group probe and IAMF-in-MP4 mux.

ffmpeg is the IAMF writer; the hand-rolled OBU writers in ``core/iamf_writer``
are off the production path.

This module is the first-order (``ambisonic 1`` + mono object) path used by the
current pipeline. The 16-channel third-order export (``ambisonic 3`` scene,
objects encoded in) lives in :mod:`ffmpeg_third_order_iamf`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import tempfile
from pathlib import Path

from minimappr.recording_render.render_types import (
    OUTPUT_RATE_HZ,
    IamfStreamGroupLayout,
    LoudnessMeasurement,
)

logger = logging.getLogger(__name__)


_ffmpeg_object_based_support: bool | None = None


async def _ffmpeg_supports_iamf_object_based() -> bool:
    """Probe whether the installed ffmpeg accepts audio_element_type=object.

    IAMF's OBJECT_BASED audio element type (and the per-frame
    SINGLE_POSITION parameter used to animate an object's position) were
    added to the spec after v1.1.0 and have no `-stream_group` support in
    ffmpeg as of 8.0.1 -- it rejects `audio_element_type=object` with
    "Unable to parse option value". This runs a throwaway 1-frame encode to
    detect support so a future ffmpeg with OBJECT_BASED support is picked up
    automatically. The result is cached for the process lifetime.
    """
    global _ffmpeg_object_based_support
    if _ffmpeg_object_based_support is not None:
        return _ffmpeg_object_based_support

    with tempfile.TemporaryDirectory() as tmp:
        probe_path = Path(tmp) / "probe.iamf"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=0.02",
            "-c:a", "libopus",
            "-stream_group",
            "type=iamf_audio_element:id=1:st=0:audio_element_type=object,"
            "layer=ch_layout=mono",
            "-stream_group",
            "type=iamf_mix_presentation:id=2:stg=0:"
            "submix=parameter_id=100:parameter_rate=48000:default_mix_gain=0.0|"
            "element=stg=0:headphones_rendering_mode=binaural:"
            "parameter_id=101:parameter_rate=48000:default_mix_gain=0.0|"
            "layout=sound_system=stereo:integrated_loudness=0:digital_peak=0",
            str(probe_path),
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await proc.communicate()
            supported = proc.returncode == 0 and probe_path.exists()
        except FileNotFoundError:
            supported = False

    _ffmpeg_object_based_support = supported
    return supported


async def _encode_iamf_ffmpeg_objects_v11(
    bed_path: Path,
    object_path: Path,
    positions_path: Path,
    output_iamf_path: Path,
    bed_loudness: LoudnessMeasurement,
    object_loudness: list[LoudnessMeasurement],
) -> None:
    """Encode an OBJECT_BASED export with per-frame SINGLE_POSITION automation.

    Stub: only reached once `_ffmpeg_supports_iamf_object_based()` returns
    True, which it does not for any ffmpeg release as of 8.0.1. When ffmpeg
    adds `-stream_group` support for `audio_element_type=object` and a
    per-frame position parameter, implement the encode here using
    `positions_path` (`*_object_positions.json`, written by
    `_write_iamf_positions_sidecar` -- `positions_per_unit` gives
    azimuth_deg/elevation_deg/distance_norm per temporal unit) as the
    parameter source.
    """
    raise NotImplementedError("ffmpeg OBJECT_BASED IAMF export not yet available")


async def _ffmpeg_mux(
    video_path: Path,
    iamf_path: Path,
    ambix_wav: Path,
    output_path: Path,
    *,
    video_audio_offset_s: float = 0.0,
) -> None:
    """Mux video with audio into a YouTube-ready MP4.

    Prefer embedding the .iamf file directly and recreating IAMF stream groups
    in the MP4. If the host ffmpeg build cannot mux IAMF into MP4, fail the
    export instead of silently switching to a different audio format.

    The video_audio_offset_s corrects for the gap between the video
    first-frame PTS anchor and the actual start of the extracted audio.
    A positive value means audio starts after the video clock origin and
    the audio stream is delayed by that amount in the output container.
    """
    iamf_success = await _try_iamf_mux(
        video_path, iamf_path, output_path, video_audio_offset_s
    )
    if iamf_success:
        logger.info("mux: IAMF-in-MP4 succeeded → %s", output_path.name)
        return

    raise RuntimeError(f"IAMF-in-MP4 mux failed for {output_path.name}")


async def _encode_iamf_ffmpeg(
    bed_path: Path,
    object_path: Path | None,
    output_iamf_path: Path,
    bed_loudness: LoudnessMeasurement,
    object_loudness: list[LoudnessMeasurement],
) -> None:
    """Encode AmbiX bed plus optional mono object as standalone IAMF/Opus."""
    if object_path is not None and len(object_loudness) != 1:
        raise ValueError("IAMF object export requires exactly one object loudness measurement")

    filter_complex = (
        "[0:a]channelmap=0:mono[bed0];"
        "[0:a]channelmap=1:mono[bed1];"
        "[0:a]channelmap=2:mono[bed2];"
        "[0:a]channelmap=3:mono[bed3]"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", str(bed_path),
    ]
    if object_path is not None:
        cmd.extend(["-i", str(object_path)])
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[bed0]",
        "-map", "[bed1]",
        "-map", "[bed2]",
        "-map", "[bed3]",
    ])
    if object_path is not None:
        cmd.extend(["-map", "1:a:0"])

    output_stream_count = 5 if object_path is not None else 4
    for stream_index in range(output_stream_count):
        cmd.extend(["-streamid", f"{stream_index}:{stream_index}"])

    bed_lufs = _format_iamf_loudness(bed_loudness.integrated_lufs)
    bed_peak = _format_iamf_loudness(bed_loudness.true_peak_dbfs)
    cmd.extend([
        "-c:a", "libopus",
        "-ar", str(OUTPUT_RATE_HZ),
        "-b:a", "128000",
        "-stream_group",
        "type=iamf_audio_element:id=1:st=0:st=1:st=2:st=3:"
        "audio_element_type=scene,layer=ch_layout=ambisonic 1:ambisonics_mode=mono",
    ])

    if object_path is not None:
        mix_lufs = _format_iamf_loudness(
            min(bed_loudness.integrated_lufs, object_loudness[0].integrated_lufs)
        )
        mix_peak = _format_iamf_loudness(
            max(bed_loudness.true_peak_dbfs, object_loudness[0].true_peak_dbfs)
        )
        cmd.extend([
            "-stream_group",
            "type=iamf_audio_element:id=2:st=4,layer=ch_layout=mono",
            "-stream_group",
            "type=iamf_mix_presentation:id=3:stg=0:stg=1:"
            "annotations=en-us=MinimapPR IAMF,"
            "submix=parameter_id=100:parameter_rate=48000:default_mix_gain=0.0|"
            "element=stg=0:headphones_rendering_mode=binaural:"
            "annotations=en-us=Ambisonics:parameter_id=101:parameter_rate=48000:"
            "default_mix_gain=0.0|"
            "element=stg=1:headphones_rendering_mode=binaural:"
            "annotations=en-us=Bird Object:parameter_id=102:parameter_rate=48000:"
            "default_mix_gain=0.0|"
            f"layout=sound_system=stereo:integrated_loudness={mix_lufs}:"
            f"digital_peak={mix_peak}",
        ])
    else:
        cmd.extend([
            "-stream_group",
            "type=iamf_mix_presentation:id=3:stg=0:"
            "annotations=en-us=MinimapPR IAMF,"
            "submix=parameter_id=100:parameter_rate=48000:default_mix_gain=0.0|"
            "element=stg=0:headphones_rendering_mode=binaural:"
            "annotations=en-us=Ambisonics:parameter_id=101:parameter_rate=48000:"
            "default_mix_gain=0.0|"
            f"layout=sound_system=stereo:integrated_loudness={bed_lufs}:"
            f"digital_peak={bed_peak}",
        ])
    cmd.append(str(output_iamf_path))

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        output_iamf_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg IAMF encode failed (rc={proc.returncode}): "
            f"{stderr.decode(errors='replace')[-800:]}"
        )


async def _try_iamf_mux(
    video_path: Path,
    iamf_path: Path,
    output_path: Path,
    offset_s: float,
) -> bool:
    """Attempt IAMF-in-MP4 mux; returns True on success."""
    try:
        stream_groups = await _probe_iamf_stream_groups(iamf_path)
    except RuntimeError as exc:
        logger.debug("IAMF mux probe failed: %s", exc)
        return False

    input_stream_indices = sorted({
        stream_index
        for group in stream_groups
        for stream_index in group.stream_indices
    })
    if not input_stream_indices:
        logger.debug("IAMF mux failed: no IAMF audio streams in %s", iamf_path)
        return False
    input_to_output_index = {
        input_stream_index: output_index
        for output_index, input_stream_index in enumerate(input_stream_indices, start=1)
    }
    audio_element_output_group_indices: list[int] = []
    stream_group_args: list[str] = []
    for group in stream_groups:
        if group.group_type == "IAMF Audio Element":
            stream_parts = [
                f"st={input_to_output_index[input_stream_index]}"
                for input_stream_index in group.stream_indices
                if input_stream_index in input_to_output_index
            ]
            if not stream_parts:
                logger.debug("IAMF mux failed: audio element group has no streams")
                return False
            stream_group_args.extend([
                "-stream_group",
                f"map=1={group.group_index}:" + ":".join(stream_parts),
            ])
            audio_element_output_group_indices.append(len(audio_element_output_group_indices))
        elif group.group_type == "IAMF Mix Presentation":
            if not audio_element_output_group_indices:
                logger.debug("IAMF mux failed: mix presentation before audio elements")
                return False
            stg_parts = [f"stg={idx}" for idx in audio_element_output_group_indices]
            stream_group_args.extend([
                "-stream_group",
                f"map=1={group.group_index}:" + ":".join(stg_parts),
            ])

    if not stream_group_args:
        logger.debug("IAMF mux failed: no mappable IAMF stream groups")
        return False

    itsoffset_args: list[str] = []
    if abs(offset_s) > 0.001:
        itsoffset_args = ["-itsoffset", f"{offset_s:.6f}"]

    stream_map_args: list[str] = []
    for input_stream_index in input_stream_indices:
        stream_map_args.extend(["-map", f"1:{input_stream_index}"])
    stream_id_args = ["-streamid", "0:1"]
    for output_stream_index in range(1, len(input_stream_indices) + 1):
        stream_id_args.extend([
            "-streamid",
            f"{output_stream_index}:{output_stream_index + 1}",
        ])

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        *itsoffset_args,
        "-i", str(iamf_path),
        "-map", "0:v:0",
        *stream_map_args,
        "-c:v", "copy", "-c:a", "copy",
        *stream_id_args,
        *stream_group_args,
        str(output_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        logger.debug(
            "IAMF mux failed (rc=%d): %s",
            proc.returncode,
            stderr.decode(errors="replace")[-300:],
        )
        output_path.unlink(missing_ok=True)
        return False
    return True



async def _probe_iamf_stream_groups(iamf_path: Path) -> list[IamfStreamGroupLayout]:
    cmd = [
        "ffprobe",
        "-hide_banner",
        "-v", "error",
        "-show_stream_groups",
        "-of", "json",
        str(iamf_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe IAMF stream-group probe failed (rc={proc.returncode}): "
            f"{stderr.decode(errors='replace')[-500:]}"
        )
    try:
        payload = json.loads(stdout.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe IAMF stream-group JSON parse failed: {exc}") from exc

    groups: list[IamfStreamGroupLayout] = []
    for group in payload.get("stream_groups", []):
        group_type = str(group.get("type") or "")
        if group_type not in {"IAMF Audio Element", "IAMF Mix Presentation"}:
            continue
        stream_indices = tuple(
            int(stream["index"])
            for stream in group.get("streams", [])
            if "index" in stream
        )
        groups.append(
            IamfStreamGroupLayout(
                group_index=int(group.get("index", len(groups))),
                group_type=group_type,
                stream_indices=stream_indices,
            )
        )
    if not groups:
        raise RuntimeError(f"no IAMF stream groups found in {iamf_path}")
    return groups


def _format_iamf_loudness(value: float) -> str:
    if not math.isfinite(value):
        return "0.0"
    return f"{value:.1f}"


async def encode_session_iamf(
    bed_loudness: LoudnessMeasurement,
    object_loudness: list[LoudnessMeasurement],
    *,
    bed_path: Path,
    object_path: Path | None,
    positions_path: Path,
    output_iamf_path: Path,
) -> None:
    """Encode bed + objects as IAMF with FFmpeg/libopus.

    Object coordinates stay in the JSON sidecar until the custom writer has
    decoder coverage. FFmpeg's muxer reliably remuxes its own IAMF stream
    groups into MP4; the experimental coordinate-bearing writer does not.
    """
    await _encode_iamf_ffmpeg(
        bed_path,
        object_path,
        output_iamf_path,
        bed_loudness,
        object_loudness,
    )

    # Groundwork for a future IAMF spec version: OBJECT_BASED audio
    # elements with per-frame SINGLE_POSITION automation. No-op today
    # (ffmpeg has no support for either as of 8.0.1); once ffmpeg adds
    # `-stream_group audio_element_type=object` support, this starts
    # producing a second, positional export alongside the v1.0 file
    # above without affecting it.
    try:
        if object_path is not None and await _ffmpeg_supports_iamf_object_based():
            v11_path = output_iamf_path.with_name(
                output_iamf_path.stem + "_objects_v11" + output_iamf_path.suffix
            )
            await _encode_iamf_ffmpeg_objects_v11(
                bed_path,
                object_path,
                positions_path,
                v11_path,
                bed_loudness,
                object_loudness,
            )
    except Exception:
        logger.debug("v1.1 OBJECT_BASED IAMF export skipped", exc_info=True)
