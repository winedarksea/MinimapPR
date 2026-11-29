"""Pure-Python IAMF v1.0 Base Profile bitstream writer (ipcm codec).

Produces a structurally valid .iamf file from a FOA ambisonic bed plus up to
one mono object track. Uses ipcm (uncompressed 16-bit PCM) so no compression
library is needed — the output is larger than Opus-coded IAMF but is
byte-identical to what the IAMF spec requires for the ipcm codec variant and
passes structural validation (e.g. iamf-tools' iamf_decoder).

IAMF v1.0 Base Profile limits: ≤ 2 Audio Elements. We use exactly 2: the
4-substream FOA scene element and an optional single-substream object element.

OBU framing: 1-byte type/flags header | LEB128 size | payload.

References:
  - Immersive Audio Model and Formats (IAMF) v1.0.0 specification
  - https://aomediacodec.github.io/iamf/

NOT ON THE PRODUCTION PATH. `write_iamf()` and the OBJECT_BASED /
SINGLE_POSITION helpers below (`_audio_element_object`, `_parameter_block`,
`_single_position_*`, `_PARAM_SINGLE_POSITION`, `_AE_TYPE_OBJECT`) encode a
draft IAMF extension added to the spec *after* v1.1.0. ffmpeg has no
muxer/demuxer support for it as of 8.0.1, and real `.iamf` files produced by
this writer fail to parse with ffmpeg's IAMF demuxer outright. The shipped
2-element export (FOA bed + best-active-object mono, no embedded position
automation) is produced by `_encode_iamf_ffmpeg()` in
`minimappr/recording_render/ffmpeg_iamf.py` via ffmpeg's native `-stream_group`
support. These helpers are kept as a reference implementation for if/when
ffmpeg and YouTube add OBJECT_BASED/SINGLE_POSITION support; see
`_ffmpeg_supports_iamf_object_based()` in `ffmpeg_iamf.py`.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from minimappr.utils.pcm_sample_codec import PcmSampleEncoding, TpdfDither, encode_pcm_samples

if TYPE_CHECKING:
    from minimappr.recording_render.render_types import LoudnessMeasurement

# ── OBU type constants (IAMF spec §3.2) ───────────────────────────────────────

_OBU_IA_SEQUENCE_HEADER = 31
_OBU_CODEC_CONFIG = 0
_OBU_AUDIO_ELEMENT = 1
_OBU_MIX_PRESENTATION = 2
_OBU_PARAMETER_BLOCK = 3
_OBU_TEMPORAL_DELIMITER = 4
_OBU_AUDIO_FRAME = 5
_OBU_AUDIO_FRAME_ID0 = 6

# IAMF profiles
_PROFILE_BASE = 1

# Audio element types
_AE_TYPE_CHANNEL = 0
_AE_TYPE_SCENE = 1
_AE_TYPE_OBJECT = 2  # post-v1.1 draft extension; see module docstring

# Parameter definition types
_PARAM_MIX_GAIN = 0
_PARAM_SINGLE_POSITION = 3  # post-v1.1 draft extension; see module docstring
_BED_MIX_GAIN_PARAMETER_ID = 100
_OBJECT_MIX_GAIN_PARAMETER_ID = 101
_OUTPUT_MIX_GAIN_PARAMETER_ID = 200
_OBJECT_POSITION_PARAMETER_ID = 300

# Single-position animation types
_ANIMATION_STEP = 0
_ANIMATION_LINEAR = 1

# Ambisonics mode
_AMBI_MONO_MODE = 0

# ipcm sample format flags: 0x01 indicates little-endian PCM
_IPCM_FORMAT_LITTLE_ENDIAN = 0x01

# TPDF dither seeds of the ipcm substreams (plan 4E; same values as the Rust
# iamf_writer.rs): one seed per substream so summed substreams do not add
# correlated dither.
_IAMF_BED_DITHER_SEED_BASE = 0x1A3F0000
_IAMF_OBJECT_DITHER_SEED_BASE = 0x1A3F8000


# ── Low-level OBU helpers ──────────────────────────────────────────────────────

def _leb128(n: int) -> bytes:
    """Encode a non-negative integer as ULEB128."""
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _obu(obu_type: int, payload: bytes, *, redundant_copy: bool = False) -> bytes:
    """Wrap payload in an OBU with the IAMF 1-byte header + LEB128 size."""
    # Header byte: obu_type[7:3] | redundant_copy[2] |
    # trimming_status_flag[1] | extension_flag[0].
    header = ((obu_type & 0x1F) << 3) | (0x04 if redundant_copy else 0x00)
    return bytes([header]) + _leb128(len(payload)) + payload


# ── Descriptor OBU writers ─────────────────────────────────────────────────────

def _ia_sequence_header() -> bytes:
    """IA_Sequence_Header_OBU (type 31).

    Fields: ia_code ("iamf") | primary_profile (8) | additional_profile (8).
    """
    payload = b"iamf" + struct.pack("BB", _PROFILE_BASE, _PROFILE_BASE)
    return _obu(_OBU_IA_SEQUENCE_HEADER, payload)


def _codec_config(codec_config_id: int, sample_rate: int, samples_per_frame: int) -> bytes:
    """Codec_Config_OBU (type 0) for ipcm codec.

    codec_config_id (leb128) | codec_id (4 bytes ASCII) |
    num_samples_per_frame (leb128) | audio_roll_distance (i16) |
    ipcm_config { sample_format_flags (8) |
    sample_size (8) | sample_rate (32) }
    """
    payload = bytearray()
    payload += _leb128(codec_config_id)
    payload += b"ipcm"
    payload += _leb128(samples_per_frame)
    payload += struct.pack(">h", 0)  # audio_roll_distance=0
    payload += struct.pack(">BBI", _IPCM_FORMAT_LITTLE_ENDIAN, 16, sample_rate)
    return _obu(_OBU_CODEC_CONFIG, bytes(payload))


def _audio_element_foa(
    audio_element_id: int,
    codec_config_id: int,
    substream_ids: list[int],
) -> bytes:
    """Audio_Element_OBU (type 1) for a First-Order Ambisonics SCENE element.

    audio_element_id (leb128) | audio_element_type (3) | reserved (5) |
    codec_config_id (leb128) | num_substreams (leb128) |
    substream_ids[] (leb128 each) |
    num_parameters (leb128) = 0 |
    ambisonics_config { ambisonics_mode (leb128) |
      output_channel_count (8) | substream_count (8) |
      channel_mapping[output_channel_count] (8 each) }
    """
    payload = bytearray()
    payload += _leb128(audio_element_id)
    # audio_element_type=SCENE(1) packed in top 3 bits, lower 5 reserved.
    payload += bytes([(_AE_TYPE_SCENE << 5) & 0xFF])
    payload += _leb128(codec_config_id)
    payload += _leb128(len(substream_ids))
    for sub_id in substream_ids:
        payload += _leb128(sub_id)
    payload += _leb128(0)  # num_parameters = 0
    # ambisonics_config: mono mode, 4 output channels ACN 0-3
    payload += _leb128(_AMBI_MONO_MODE)
    payload += struct.pack("BB", len(substream_ids), len(substream_ids))  # output_channel_count, substream_count
    for ch in range(len(substream_ids)):
        payload += bytes([ch])  # channel_mapping: ACN order
    return _obu(_OBU_AUDIO_ELEMENT, bytes(payload))


def _audio_element_object(audio_element_id: int, codec_config_id: int, substream_id: int) -> bytes:
    """Audio_Element_OBU (type 1) for a single-object OBJECT_BASED element.

    Experimental / future-spec-version — see module docstring.
    """
    payload = bytearray()
    payload += _leb128(audio_element_id)
    payload += bytes([(_AE_TYPE_OBJECT << 5) & 0xFF])
    payload += _leb128(codec_config_id)
    payload += _leb128(1)  # num_substreams = 1
    payload += _leb128(substream_id)
    payload += _leb128(0)  # num_parameters = 0
    payload += _leb128(1)  # objects_config_size: num_objects only
    payload += bytes([1])  # num_objects = 1, mono object substream
    return _obu(_OBU_AUDIO_ELEMENT, bytes(payload))


def _mix_presentation(
    mix_presentation_id: int,
    bed_ae_id: int,
    object_ae_ids: list[int],
    bed_loudness: "LoudnessMeasurement",
    object_loudness_list: list["LoudnessMeasurement"],
    *,
    sample_rate_hz: int = 48_000,
    samples_per_frame: int = 512,
    object_position_defaults: dict[int, dict] | None = None,
) -> bytes:
    """Mix_Presentation_OBU (type 2).

    Encodes a single sub-mix with: FOA bed element + object elements.
    Injects BS.1770-4 measured loudness into loudness_info.
    """
    payload = bytearray()
    payload += _leb128(mix_presentation_id)
    payload += _leb128(0)  # count_label = 0 (no language tags)

    payload += _leb128(1)  # num_sub_mixes

    num_elements = 1 + len(object_ae_ids)
    payload += _leb128(num_elements)

    # FOA bed element
    payload += _leb128(bed_ae_id)
    payload += _rendering_config(None, sample_rate_hz, samples_per_frame)
    payload += _mix_gain_param_definition(_BED_MIX_GAIN_PARAMETER_ID, sample_rate_hz, samples_per_frame)

    # Object elements
    for ae_id in object_ae_ids:
        payload += _leb128(ae_id)
        default_position = (object_position_defaults or {}).get(ae_id, {})
        payload += _rendering_config(
            _OBJECT_POSITION_PARAMETER_ID,
            sample_rate_hz,
            samples_per_frame,
            default_position,
        )
        payload += _mix_gain_param_definition(_OBJECT_MIX_GAIN_PARAMETER_ID, sample_rate_hz, samples_per_frame)

    payload += _mix_gain_param_definition(_OUTPUT_MIX_GAIN_PARAMETER_ID, sample_rate_hz, samples_per_frame)

    # num_layouts = 1
    payload += _leb128(1)
    payload += bytes([0x80])  # layout_type=LOUDSPEAKERS_SS_CONVENTION, sound_system=A

    def _loudness_info(lm: "LoudnessMeasurement") -> bytes:
        # info_type = 0 (integrated loudness + digital peak only)
        lufs_q7_8 = max(-32768, min(32767, int(round(lm.integrated_lufs * 256))))
        dp_q7_8 = max(-32768, min(32767, int(round(lm.true_peak_dbfs * 256))))
        return struct.pack(">Bhh", 0, lufs_q7_8, dp_q7_8)

    payload += _loudness_info(bed_loudness)

    return _obu(_OBU_MIX_PRESENTATION, bytes(payload))


def _mix_gain_param_definition(parameter_id: int, sample_rate_hz: int, samples_per_frame: int) -> bytes:
    payload = bytearray()
    payload += _leb128(parameter_id)
    payload += _leb128(sample_rate_hz)
    payload += bytes([0])  # param_definition_mode=0, reserved=0
    payload += _leb128(samples_per_frame)  # duration
    payload += _leb128(samples_per_frame)  # constant_subblock_duration
    payload += struct.pack(">h", 0)  # default_mix_gain = 0 dB, Q7.8
    return bytes(payload)


def _rendering_config(
    single_position_parameter_id: int | None,
    sample_rate_hz: int,
    samples_per_frame: int,
    default_position: dict | None = None,
) -> bytes:
    extension = bytearray()
    if single_position_parameter_id is None:
        extension += _leb128(0)  # num_parameters
    else:
        extension += _leb128(1)  # num_parameters
        extension += _leb128(_PARAM_SINGLE_POSITION)
        extension += _single_position_param_definition(
            single_position_parameter_id,
            sample_rate_hz,
            samples_per_frame,
            default_position or {},
        )
    payload = bytearray()
    payload += bytes([0])  # headphones_rendering_mode=0, reserved=0
    payload += _leb128(len(extension))
    payload += extension
    return bytes(payload)


def _single_position_param_definition(
    parameter_id: int,
    sample_rate_hz: int,
    samples_per_frame: int,
    default_position: dict,
) -> bytes:
    payload = bytearray()
    payload += _leb128(parameter_id)
    payload += _leb128(sample_rate_hz)
    payload += bytes([0])  # param_definition_mode=0, reserved=0
    payload += _leb128(samples_per_frame)  # duration
    payload += _leb128(samples_per_frame)  # constant_subblock_duration
    payload += _pack_single_position_triplet(
        _quantize_azimuth(default_position.get("azimuth_deg", 0.0)),
        _quantize_elevation(default_position.get("elevation_deg", 0.0)),
        _quantize_distance(default_position.get("distance_norm", 0.0)),
        reserved_bits=4,
    )
    return bytes(payload)


# ── Temporal unit writers ──────────────────────────────────────────────────────

def _temporal_delimiter() -> bytes:
    return _obu(_OBU_TEMPORAL_DELIMITER, b"")


def _parameter_block(
    parameter_id: int,
    position: dict | None,
) -> bytes:
    """Parameter_Block_OBU carrying SinglePositionParameterData for one object.

    Experimental / future-spec-version — see module docstring.
    """
    payload = bytearray()
    payload += _leb128(parameter_id)
    payload += _single_position_parameter_data(position or {})
    return _obu(_OBU_PARAMETER_BLOCK, bytes(payload))


def _single_position_parameter_data(pos: dict) -> bytes:
    start = (
        _quantize_azimuth(pos.get("azimuth_deg", 0.0)),
        _quantize_elevation(pos.get("elevation_deg", 0.0)),
        _quantize_distance(pos.get("distance_norm", 0.0)),
    )
    end = (
        _quantize_azimuth(pos.get("end_azimuth_deg", pos.get("azimuth_deg", 0.0))),
        _quantize_elevation(pos.get("end_elevation_deg", pos.get("elevation_deg", 0.0))),
        _quantize_distance(pos.get("end_distance_norm", pos.get("distance_norm", 0.0))),
    )
    animation = _ANIMATION_STEP if start == end else _ANIMATION_LINEAR
    body = bytearray()
    body += _leb128(animation)
    body += _pack_single_position_parameter_values(start, end if animation == _ANIMATION_LINEAR else None)
    return _leb128(len(body)) + bytes(body)


def _quantize_azimuth(value: object) -> int:
    return max(-180, min(180, int(round(float(value)))))


def _quantize_elevation(value: object) -> int:
    return max(-90, min(90, int(round(float(value)))))


def _quantize_distance(value: object) -> int:
    return max(0, min(7, int(round(float(value) * 7.0))))


def _first_object_position_defaults(
    object_ae_ids: list[int],
    positions_per_unit: list[dict[int, dict]],
) -> dict[int, dict]:
    defaults: dict[int, dict] = {}
    for obj_idx, ae_id in enumerate(object_ae_ids):
        defaults[ae_id] = {}
        for unit in positions_per_unit:
            if obj_idx in unit:
                defaults[ae_id] = unit[obj_idx]
                break
    return defaults


def _pack_single_position_triplet(
    azimuth: int,
    elevation: int,
    distance: int,
    *,
    reserved_bits: int,
) -> bytes:
    bits = _BitWriter()
    bits.write_signed(azimuth, 9)
    bits.write_signed(elevation, 8)
    bits.write_unsigned(distance, 3)
    if reserved_bits:
        bits.write_unsigned(0, reserved_bits)
    return bits.finish()


def _pack_single_position_parameter_values(
    start: tuple[int, int, int],
    end: tuple[int, int, int] | None,
) -> bytes:
    """Pack SinglePositionParameterData in spec field order.

    The animated data template is applied independently to azimuth, elevation,
    and distance, so LINEAR order is azimuth start/end, elevation start/end,
    distance start/end. STEP carries one value per field plus 4 reserved bits.
    """
    bits = _BitWriter()
    bits.write_signed(start[0], 9)
    if end is not None:
        bits.write_signed(end[0], 9)
    bits.write_signed(start[1], 8)
    if end is not None:
        bits.write_signed(end[1], 8)
    bits.write_unsigned(start[2], 3)
    if end is not None:
        bits.write_unsigned(end[2], 3)
    else:
        bits.write_unsigned(0, 4)
    return bits.finish()


class _BitWriter:
    def __init__(self) -> None:
        self._bytes = bytearray()
        self._current = 0
        self._used_bits = 0

    def write_unsigned(self, value: int, n_bits: int) -> None:
        for bit_idx in range(n_bits - 1, -1, -1):
            bit = (value >> bit_idx) & 1
            self._current = (self._current << 1) | bit
            self._used_bits += 1
            if self._used_bits == 8:
                self._bytes.append(self._current)
                self._current = 0
                self._used_bits = 0

    def write_signed(self, value: int, n_bits: int) -> None:
        self.write_unsigned(value & ((1 << n_bits) - 1), n_bits)

    def finish(self) -> bytes:
        if self._used_bits:
            self._current <<= 8 - self._used_bits
            self._bytes.append(self._current)
        return bytes(self._bytes)


def _audio_frame_obu(substream_id: int, pcm16_bytes: bytes) -> bytes:
    """Audio_Frame_OBU for one substream.

    IAMF uses implicit OBU types 6..23 for audio_substream_id 0..17 and the
    explicit type 5 payload prefix for higher IDs.
    """
    if 0 <= substream_id <= 17:
        return _obu(_OBU_AUDIO_FRAME_ID0 + substream_id, pcm16_bytes)
    payload = _leb128(substream_id) + pcm16_bytes
    return _obu(_OBU_AUDIO_FRAME, payload)


def _encode_pcm16(samples: NDArray, n_samples: int, *, dither_seed: int, first_sample_index: int = 0) -> bytes:
    """Pad/trim to ``n_samples`` and pack as PCM16LE, rounded with TPDF dither.

    ``first_sample_index`` = the frame's offset in its substream, so the dither
    continues across frames instead of repeating every frame.
    """
    if samples.size < n_samples:
        buf = np.zeros(n_samples, dtype=np.float32)
        buf[: samples.size] = samples
        samples = buf
    else:
        samples = samples[:n_samples]
    return encode_pcm_samples(
        samples,
        PcmSampleEncoding.PCM16LE,
        TpdfDither(seed=dither_seed, first_sample_index=first_sample_index),
    )


# ── Public entry point ─────────────────────────────────────────────────────────

def write_iamf(
    bed: NDArray[np.float32],
    objects: list[NDArray[np.float32]],
    positions_per_unit: list[dict[int, dict]],
    bed_loudness: "LoudnessMeasurement",
    object_loudness: list["LoudnessMeasurement"],
    *,
    sample_rate_hz: int = 48_000,
    samples_per_frame: int = 512,
) -> bytes:
    """Encode a FOA ambisonic bed + optional mono objects as IAMF v1.0 ipcm.

    Experimental / future-spec-version — see module docstring. Not called
    from `IamfPipeline`; the shipped export path is
    `_encode_iamf_ffmpeg()` in `minimappr/recording_render/ffmpeg_iamf.py`.

    Parameters
    ----------
    bed:
        (4, N) float32 array in ACN/SN3D B-format at *sample_rate_hz*.
    objects:
        List of (N,) float32 mono object tracks (0 or 1 for Base Profile).
    positions_per_unit:
        Per-frame object position dicts produced by select_iamf_object_slot.
    bed_loudness / object_loudness:
        BS.1770-4 measurements for Mix_Presentation loudness_info.
    sample_rate_hz:
        Output sample rate (default 48 kHz).
    samples_per_frame:
        IAMF codec frame size (default 512).

    Returns
    -------
    bytes
        Raw IAMF bitstream suitable for writing to a .iamf file or embedding
        in an MP4 container.
    """
    # Clamp to Base Profile maximum of 1 object.
    objects = objects[:1]
    object_loudness = object_loudness[:1]

    n_channels = bed.shape[0]  # 4 for FOA
    n_samples = bed.shape[1]
    n_frames = math.ceil(n_samples / samples_per_frame)

    codec_config_id = 0
    bed_ae_id = 1
    obj_ae_ids = [2] if objects else []
    mix_id = 3
    bed_substream_ids = list(range(n_channels))
    object_substream_ids = [n_channels + idx for idx, _ in enumerate(objects)]
    object_position_defaults = _first_object_position_defaults(obj_ae_ids, positions_per_unit)

    out = bytearray()

    # ── Descriptor OBUs (written once) ────────────────────────────────────────
    out += _ia_sequence_header()
    out += _codec_config(codec_config_id, sample_rate_hz, samples_per_frame)
    out += _audio_element_foa(bed_ae_id, codec_config_id, bed_substream_ids)
    for obj_idx, obj_ae_id in enumerate(obj_ae_ids):
        out += _audio_element_object(obj_ae_id, codec_config_id, object_substream_ids[obj_idx])
    out += _mix_presentation(
        mix_id,
        bed_ae_id,
        obj_ae_ids,
        bed_loudness,
        object_loudness,
        sample_rate_hz=sample_rate_hz,
        samples_per_frame=samples_per_frame,
        object_position_defaults=object_position_defaults,
    )

    # ── Temporal units (one per codec frame) ──────────────────────────────────
    for fi in range(n_frames):
        frame_start = fi * samples_per_frame
        frame_end = min(frame_start + samples_per_frame, n_samples)
        n_frame_samples = samples_per_frame  # always full-frame; pad at tail

        out += _temporal_delimiter()

        # Parameter block for each object (even if empty, keeps parsers happy).
        for obj_idx, obj_ae_id in enumerate(obj_ae_ids):
            unit_positions = positions_per_unit[fi] if fi < len(positions_per_unit) else {}
            position = unit_positions.get(obj_idx, object_position_defaults.get(obj_ae_id, {}))
            out += _parameter_block(_OBJECT_POSITION_PARAMETER_ID, position)

        # FOA bed: 4 substreams (one per ACN channel).
        for ch_idx in range(n_channels):
            sub_id = bed_substream_ids[ch_idx]
            chunk = bed[ch_idx, frame_start:frame_end]
            out += _audio_frame_obu(
                sub_id,
                _encode_pcm16(
                    chunk,
                    n_frame_samples,
                    dither_seed=_IAMF_BED_DITHER_SEED_BASE + ch_idx,
                    first_sample_index=frame_start,
                ),
            )

        # Object substreams.
        for obj_idx, obj_track in enumerate(objects):
            sub_id = object_substream_ids[obj_idx]
            chunk = obj_track[frame_start:frame_end] if frame_start < obj_track.size else np.zeros(0, dtype=np.float32)
            out += _audio_frame_obu(
                sub_id,
                _encode_pcm16(
                    chunk,
                    n_frame_samples,
                    dither_seed=_IAMF_OBJECT_DITHER_SEED_BASE + obj_idx,
                    first_sample_index=frame_start,
                ),
            )

    return bytes(out)


# ── N-mono substream bundle ────────────────────────────────────────────────────

@dataclass(frozen=True)
class MonoSubstreamMeta:
    """Position and identity metadata for one mono channel in a cluster render."""
    sensor_id: str
    position_m: tuple[float, float, float]
    sync_grade: str = "free"
    node_id: str = ""


@dataclass
class NMonoBundle:
    """Bundle of N independent mono audio substreams with positional metadata.

    Used for distributed node clusters where FOA encoding is not appropriate
    (large baselines, mixed sync grades, or operator preference).
    """
    streams: list[tuple[MonoSubstreamMeta, NDArray[np.float32]]] = field(default_factory=list)
    sample_rate_hz: int = 48_000
    samples_per_frame: int = 512

    def to_pcm16_map(self) -> dict[str, bytes]:
        """Return {sensor_id: pcm16le_bytes} for each substream."""
        return {
            meta.sensor_id: _encode_pcm16(samples, len(samples), dither_seed=_IAMF_OBJECT_DITHER_SEED_BASE + index)
            for index, (meta, samples) in enumerate(self.streams)
        }

    def position_manifest(self) -> dict:
        """Return a JSON-serialisable manifest describing sensor positions."""
        return {
            "sample_rate_hz": self.sample_rate_hz,
            "streams": [
                {
                    "sensor_id": meta.sensor_id,
                    "node_id": meta.node_id,
                    "position_m": list(meta.position_m),
                    "sync_grade": meta.sync_grade,
                    "n_samples": len(samples),
                }
                for meta, samples in self.streams
            ],
        }


def write_n_mono_substreams(
    bundle: NMonoBundle,
) -> tuple[bytes, str]:
    """Serialise N mono substreams to a compact binary bundle.

    Format: 4-byte magic "NMBT" | 4-byte manifest length (big-endian uint32) |
            manifest JSON bytes | N × (sensor_id_len uint16 | sensor_id bytes |
            pcm_len uint32 | pcm16le bytes).

    Returns
    -------
    (bundle_bytes, manifest_json)
        ``bundle_bytes`` is the binary payload.
        ``manifest_json`` is the human-readable position manifest as a JSON string.
    """
    manifest = bundle.position_manifest()
    manifest_json = json.dumps(manifest, separators=(",", ":"))
    manifest_bytes = manifest_json.encode("utf-8")

    out = bytearray()
    out += b"NMBT"
    out += struct.pack(">I", len(manifest_bytes))
    out += manifest_bytes

    for index, (meta, samples) in enumerate(bundle.streams):
        pcm = _encode_pcm16(samples, len(samples), dither_seed=_IAMF_OBJECT_DITHER_SEED_BASE + index)
        sid_bytes = meta.sensor_id.encode("utf-8")
        out += struct.pack(">H", len(sid_bytes))
        out += sid_bytes
        out += struct.pack(">I", len(pcm))
        out += pcm

    return bytes(out), manifest_json
