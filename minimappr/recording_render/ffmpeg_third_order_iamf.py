"""Third-order AmbiX -> IAMF (``ambisonic 3`` scene element) and IAMF-in-MP4, via ffmpeg.

Commands follow the Wave 0 probe (ffmpeg 9.0.2):

* encode: the 16-channel AmbiX WAV is split into 16 mono streams (``pan``) in
  ACN order and grouped into ONE scene audio element ``ch_layout=ambisonic 3``
  with ``ambisonics_mode=mono`` (identity channel mapping), plus a mix
  presentation. ffmpeg has no IAMF object elements, so objects are already
  encoded into the 16 channels upstream.
* MP4: a bare ``-c copy`` remux silently drops the IAMF stream groups, so the
  groups are re-declared with ``-stream_group map=`` and every stream gets a
  unique non-zero ``-streamid``.
* Every encode/mux is verified with ffprobe; a file that does not report
  ``ambisonic 3`` is deleted and the call raises.

The first-order functions in :mod:`ffmpeg_iamf` are untouched for current callers.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from minimappr.export.third_order_mixdown import THIRD_ORDER_CHANNEL_COUNT

THIRD_ORDER_IAMF_CHANNEL_LAYOUT = "ambisonic 3"
IAMF_AUDIO_ELEMENT_GROUP_TYPE = "IAMF Audio Element"
OPUS_REQUIRED_SAMPLE_RATE_HZ = 48000


class IamfAudioCodec(str, Enum):
    OPUS = "opus"
    FLAC = "flac"

    @property
    def ffmpeg_encoder(self) -> str:
        return {IamfAudioCodec.OPUS: "libopus", IamfAudioCodec.FLAC: "flac"}[self]


@dataclass(frozen=True, slots=True)
class ThirdOrderIamfEncodingConfig:
    """ffmpeg IAMF settings.

    opus_bitrate_bits_per_second_per_stream: 64 kb/s x 16 streams ~= 1 Mb/s;
        the probe measured order/sign preserved through Opus at ~60 kb/s.
    iamf_parameter_rate_hz: rate of the (constant) mix-gain parameter blocks.
    stderr_tail_characters: how much ffmpeg stderr is kept in raised errors.
    """

    codec: IamfAudioCodec = IamfAudioCodec.OPUS
    opus_bitrate_bits_per_second_per_stream: int = 64000
    iamf_parameter_rate_hz: int = 48000
    mix_presentation_annotation: str = "MinimapPR third-order ambisonics"
    audio_element_annotation: str = "Ambisonics"
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    stderr_tail_characters: int = 800


DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG = ThirdOrderIamfEncodingConfig()


async def _run_subprocess(command: list[str]) -> tuple[int, bytes, bytes]:
    process = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await process.communicate()
    return int(process.returncode or 0), stdout, stderr


def _format_iamf_db(value_db: float) -> str:
    """IAMF loudness fields are Q7.8 dB; non-finite (silent mix) is written as the floor."""
    q7_8_floor_db = -128.0
    if not math.isfinite(value_db):
        return f"{q7_8_floor_db:.1f}"
    return f"{max(value_db, q7_8_floor_db):.2f}"


def build_third_order_iamf_encode_command(
    ambix_wav_path: Path,
    output_iamf_path: Path,
    *,
    integrated_loudness_lufs: float,
    digital_peak_dbfs: float,
    source_sample_rate_hz: int,
    config: ThirdOrderIamfEncodingConfig = DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG,
) -> list[str]:
    split_filters = [f"[0:a]pan=mono|c0=c{acn}[acn{acn}]" for acn in range(THIRD_ORDER_CHANNEL_COUNT)]
    command = [config.ffmpeg_binary, "-y", "-hide_banner", "-loglevel", "error", "-i", str(ambix_wav_path),
               "-filter_complex", ";".join(split_filters)]
    for acn in range(THIRD_ORDER_CHANNEL_COUNT):
        command += ["-map", f"[acn{acn}]"]
    for acn in range(THIRD_ORDER_CHANNEL_COUNT):
        command += ["-streamid", f"{acn}:{acn}"]
    command += ["-c:a", config.codec.ffmpeg_encoder]
    if config.codec is IamfAudioCodec.OPUS:
        command += ["-b:a", str(config.opus_bitrate_bits_per_second_per_stream)]
        if source_sample_rate_hz != OPUS_REQUIRED_SAMPLE_RATE_HZ:
            command += ["-ar", str(OPUS_REQUIRED_SAMPLE_RATE_HZ)]
    stream_refs = "".join(f":st={acn}" for acn in range(THIRD_ORDER_CHANNEL_COUNT))
    rate = config.iamf_parameter_rate_hz
    command += [
        "-stream_group",
        f"type=iamf_audio_element:id=1{stream_refs}:audio_element_type=scene,"
        f"layer=ch_layout={THIRD_ORDER_IAMF_CHANNEL_LAYOUT}:ambisonics_mode=mono",
        "-stream_group",
        f"type=iamf_mix_presentation:id=2:stg=0:annotations=en-us={config.mix_presentation_annotation},"
        f"submix=parameter_id=100:parameter_rate={rate}:default_mix_gain=0.0|"
        f"element=stg=0:headphones_rendering_mode=binaural:annotations=en-us={config.audio_element_annotation}:"
        f"parameter_id=101:parameter_rate={rate}:default_mix_gain=0.0|"
        f"layout=sound_system=stereo:integrated_loudness={_format_iamf_db(integrated_loudness_lufs)}:"
        f"digital_peak={_format_iamf_db(digital_peak_dbfs)}",
        str(output_iamf_path),
    ]
    return command


async def encode_third_order_ambix_to_iamf(
    ambix_wav_path: Path,
    output_iamf_path: Path,
    *,
    integrated_loudness_lufs: float,
    digital_peak_dbfs: float,
    source_sample_rate_hz: int,
    config: ThirdOrderIamfEncodingConfig = DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG,
) -> None:
    """Encode a 16-channel AmbiX WAV into a standalone ``.iamf``; raises unless it probes as ``ambisonic 3``."""
    command = build_third_order_iamf_encode_command(
        ambix_wav_path, output_iamf_path, integrated_loudness_lufs=integrated_loudness_lufs,
        digital_peak_dbfs=digital_peak_dbfs, source_sample_rate_hz=source_sample_rate_hz, config=config,
    )
    return_code, _, stderr = await _run_subprocess(command)
    if return_code != 0:
        output_iamf_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg third-order IAMF encode failed (rc={return_code}): "
            f"{stderr.decode(errors='replace')[-config.stderr_tail_characters:]}"
        )
    await require_third_order_iamf_layout(output_iamf_path, config=config)


def build_iamf_to_mp4_mux_command(
    iamf_path: Path,
    output_mp4_path: Path,
    *,
    stream_count: int = THIRD_ORDER_CHANNEL_COUNT,
    config: ThirdOrderIamfEncodingConfig = DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG,
) -> list[str]:
    """Audio-only IAMF-in-MP4: element group 0 + mix presentation group 1 re-declared explicitly."""
    command = [config.ffmpeg_binary, "-y", "-hide_banner", "-loglevel", "error", "-i", str(iamf_path)]
    for stream in range(stream_count):
        command += ["-map", f"0:{stream}"]
    command += ["-c:a", "copy"]
    for stream in range(stream_count):
        # MP4 track ids must be unique and non-zero ("Duplicate id 0" otherwise).
        command += ["-streamid", f"{stream}:{stream + 1}"]
    stream_refs = "".join(f":st={stream}" for stream in range(stream_count))
    command += ["-stream_group", f"map=0=0{stream_refs}", "-stream_group", "map=0=1:stg=0",
                "-f", "mp4", str(output_mp4_path)]
    return command


async def mux_third_order_iamf_to_mp4(
    iamf_path: Path,
    output_mp4_path: Path,
    *,
    config: ThirdOrderIamfEncodingConfig = DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG,
) -> None:
    """Remux the IAMF into MP4 keeping its stream groups; raises unless the MP4 probes as ``ambisonic 3``."""
    command = build_iamf_to_mp4_mux_command(iamf_path, output_mp4_path, config=config)
    return_code, _, stderr = await _run_subprocess(command)
    if return_code != 0:
        output_mp4_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg IAMF-in-MP4 mux failed (rc={return_code}): "
            f"{stderr.decode(errors='replace')[-config.stderr_tail_characters:]}"
        )
    await require_third_order_iamf_layout(output_mp4_path, config=config)


async def probe_iamf_audio_element_layouts(
    path: Path,
    *,
    config: ThirdOrderIamfEncodingConfig = DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG,
) -> tuple[tuple[str, int], ...]:
    """``(channel_layout, stream_count)`` for every IAMF audio element ffprobe reports."""
    command = [config.ffprobe_binary, "-hide_banner", "-v", "error", "-show_stream_groups", "-of", "json", str(path)]
    return_code, stdout, stderr = await _run_subprocess(command)
    if return_code != 0:
        raise RuntimeError(
            f"ffprobe stream-group probe failed (rc={return_code}): "
            f"{stderr.decode(errors='replace')[-config.stderr_tail_characters:]}"
        )
    try:
        payload = json.loads(stdout.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe stream-group JSON parse failed: {exc}") from exc
    layouts: list[tuple[str, int]] = []
    for group in payload.get("stream_groups", []):
        if group.get("type") != IAMF_AUDIO_ELEMENT_GROUP_TYPE:
            continue
        for component in group.get("components", []):
            for subcomponent in component.get("subcomponents", []):
                if "channel_layout" in subcomponent:
                    layouts.append((str(subcomponent["channel_layout"]), int(group.get("nb_streams", 0))))
    return tuple(layouts)


async def require_third_order_iamf_layout(
    path: Path,
    *,
    config: ThirdOrderIamfEncodingConfig = DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG,
) -> None:
    layouts = await probe_iamf_audio_element_layouts(path, config=config)
    if (THIRD_ORDER_IAMF_CHANNEL_LAYOUT, THIRD_ORDER_CHANNEL_COUNT) not in layouts:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{path.name}: expected an IAMF audio element '{THIRD_ORDER_IAMF_CHANNEL_LAYOUT}' with "
            f"{THIRD_ORDER_CHANNEL_COUNT} streams, ffprobe reports {layouts or 'none'}"
        )


async def decode_iamf_substreams_to_ambix_wav(
    iamf_or_mp4_path: Path,
    output_wav_path: Path,
    *,
    stream_count: int = THIRD_ORDER_CHANNEL_COUNT,
    config: ThirdOrderIamfEncodingConfig = DEFAULT_THIRD_ORDER_IAMF_ENCODING_CONFIG,
) -> None:
    """Verification decode: ffmpeg does not render IAMF, so amerge the substreams in ACN order to float WAV."""
    inputs = "".join(f"[0:a:{stream}]" for stream in range(stream_count))
    command = [config.ffmpeg_binary, "-y", "-hide_banner", "-loglevel", "error", "-i", str(iamf_or_mp4_path),
               "-filter_complex", f"{inputs}amerge=inputs={stream_count}[merged]", "-map", "[merged]",
               "-c:a", "pcm_f32le", str(output_wav_path)]
    return_code, _, stderr = await _run_subprocess(command)
    if return_code != 0:
        output_wav_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg IAMF substream decode failed (rc={return_code}): "
            f"{stderr.decode(errors='replace')[-config.stderr_tail_characters:]}"
        )
