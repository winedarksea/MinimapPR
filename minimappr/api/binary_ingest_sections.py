"""MMB3 frame sections added by use-case plan Wave 4 (firmware package 4B).

``0x0040 audio_sample_format`` (4 bytes) and ``0x0080 position_fix`` (36 bytes,
first frame of a batch). Rust twin: ``minimappr-core/src/binary_frame_sections.rs``;
both decode ``tests/fixtures/mmb3_frame_section_parity_cases.json``, which the
firmware host test writes (never hand-edit it).

Absence of either section is the pre-Wave-4 format: pcm16, no gain shift, no
position source. Samples decode as ``int / 2^(bits-1) / 2^shift`` so the
firmware's pre-quantisation gain is undone and absolute level gates stay
calibrated.
"""

from __future__ import annotations

import math

import struct
from dataclasses import asdict, dataclass

import numpy as np

AUDIO_SAMPLE_FORMAT_SECTION_BIT = 0x0040
POSITION_FIX_SECTION_BIT = 0x0080
AUDIO_SAMPLE_FORMAT_SECTION_BYTES = 4
POSITION_FIX_SECTION_BYTES = 36

PCM16_BITS_PER_SAMPLE = 16
PCM24_BITS_PER_SAMPLE = 24
AUDIO_SAMPLE_FORMAT_TPDF_DITHER_FLAG = 0x01

POSITION_FIX_HAS_FIX_FLAG = 0x01
POSITION_FIX_HAS_ALTITUDE_FLAG = 0x02
POSITION_FIX_HAS_HDOP_FLAG = 0x04
POSITION_FIX_HAS_HORIZONTAL_ACCURACY_FLAG = 0x08
POSITION_FIX_HAS_SATELLITES_USED_FLAG = 0x10
POSITION_FIX_HAS_GGA_FIX_QUALITY_FLAG = 0x20
POSITION_FIX_HAS_BAKED_HEADING_FLAG = 0x40

# NodeSpec.metadata key carrying ReportedPositionFix.as_json(); the sidecar's
# node JSON uses the same key (envelope.rs REPORTED_POSITION_FIX_METADATA_KEY).
REPORTED_POSITION_FIX_METADATA_KEY = "reported_position_fix"

# u16 flags, f64 lat, f64 lon, f32 alt, f32 hdop, f32 h_acc, u8 sats, u8 gga, f32 heading.
_POSITION_FIX_STRUCT = struct.Struct("<HddfffBBf")
_AUDIO_SAMPLE_FORMAT_STRUCT = struct.Struct("<BBBB")
assert _POSITION_FIX_STRUCT.size == POSITION_FIX_SECTION_BYTES
assert _AUDIO_SAMPLE_FORMAT_STRUCT.size == AUDIO_SAMPLE_FORMAT_SECTION_BYTES


@dataclass(frozen=True, slots=True)
class AudioSampleFormat:
    """How a frame's interleaved audio integers are packed and scaled."""

    bits_per_sample: int
    gain_shift_bits: int
    flags: int

    @property
    def tpdf_dither(self) -> bool:
        return bool(self.flags & AUDIO_SAMPLE_FORMAT_TPDF_DITHER_FLAG)

    @property
    def decoded_full_scale(self) -> float:
        """Magnitude a full-scale integer decodes to: the gain shift moves it to
        2^-shift (legacy pcm16 and pcm24 decode to +-1)."""
        return 2.0 ** -self.gain_shift_bits

    @property
    def bytes_per_sample(self) -> int:
        return self.bits_per_sample // 8

    def audio_payload_byte_count(self, samples_per_channel: int, channels: int) -> int:
        return int(samples_per_channel) * int(channels) * self.bytes_per_sample

    def decode_channels_first(self, raw_audio: bytes, *, samples_per_channel: int, channels: int) -> np.ndarray:
        """Interleaved little-endian integers -> float32 ``(channels, samples)``.

        The scale is an exact power of two, so legacy pcm16 output is bit-identical
        to the old ``/ 32768.0``.
        """
        if self.bits_per_sample == PCM16_BITS_PER_SAMPLE:
            integers = np.frombuffer(raw_audio, dtype="<i2").astype(np.float32)
        elif self.bits_per_sample == PCM24_BITS_PER_SAMPLE:
            integers = _packed_pcm24le_to_float32(raw_audio)
        else:
            raise ValueError(f"Unsupported bits_per_sample {self.bits_per_sample}")
        scale = np.float32(2.0 ** -(self.bits_per_sample - 1 + self.gain_shift_bits))
        return (integers * scale).reshape((samples_per_channel, channels)).T

    def encode_section(self) -> bytes:
        return _AUDIO_SAMPLE_FORMAT_STRUCT.pack(self.bits_per_sample, self.gain_shift_bits, self.flags, 0)


LEGACY_PCM16_AUDIO_SAMPLE_FORMAT = AudioSampleFormat(
    bits_per_sample=PCM16_BITS_PER_SAMPLE, gain_shift_bits=0, flags=0
)


def decoded_full_scale_of(sample_format: AudioSampleFormat | None) -> float:
    """A frame's decoded full scale; no 0x0040 section is legacy pcm16 (+-1)."""
    return (sample_format or LEGACY_PCM16_AUDIO_SAMPLE_FORMAT).decoded_full_scale


def _packed_pcm24le_to_float32(raw_audio: bytes) -> np.ndarray:
    if len(raw_audio) % 3 != 0:
        raise ValueError("pcm24le audio payload is not a whole number of 3-byte samples")
    triplets = np.frombuffer(raw_audio, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    unsigned = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
    signed = np.where(unsigned >= 1 << 23, unsigned - (1 << 24), unsigned)
    return signed.astype(np.float32)


def decode_audio_sample_format_section(payload: bytes) -> AudioSampleFormat:
    """Decode a 0x0040 payload; the reserved byte is ignored for forward use."""
    if len(payload) != AUDIO_SAMPLE_FORMAT_SECTION_BYTES:
        raise ValueError(
            f"audio_sample_format section must be {AUDIO_SAMPLE_FORMAT_SECTION_BYTES} bytes, got {len(payload)}"
        )
    bits_per_sample, gain_shift_bits, flags, _reserved = _AUDIO_SAMPLE_FORMAT_STRUCT.unpack(payload)
    if bits_per_sample not in (PCM16_BITS_PER_SAMPLE, PCM24_BITS_PER_SAMPLE):
        raise ValueError(f"audio_sample_format bits_per_sample must be 16 or 24, got {bits_per_sample}")
    # A shift as wide as the sample leaves no signal bits; treat it as corrupt.
    if gain_shift_bits >= bits_per_sample:
        raise ValueError(
            f"audio_sample_format gain_shift_bits {gain_shift_bits} must be below bits_per_sample {bits_per_sample}"
        )
    return AudioSampleFormat(bits_per_sample=bits_per_sample, gain_shift_bits=gain_shift_bits, flags=flags)


@dataclass(frozen=True, slots=True)
class ReportedPositionFix:
    """Node position / heading the firmware reported.

    A field whose flag is clear is ``None``. A section with ``latitude_deg is
    None`` means "GPS present, no fix" (unplaced); no section at all means the
    node has no position source. ``baked_heading_deg`` is the heading theta the
    firmware already rotated its sensor offsets by.
    """

    flags: int
    latitude_deg: float | None
    longitude_deg: float | None
    altitude_msl_m: float | None
    hdop: float | None
    horizontal_accuracy_m: float | None
    satellites_used: int | None
    gga_fix_quality: int | None
    baked_heading_deg: float | None

    @property
    def has_fix(self) -> bool:
        return bool(self.flags & POSITION_FIX_HAS_FIX_FLAG)

    def as_json(self) -> dict:
        return asdict(self)

    def encode_section(self) -> bytes:
        return _POSITION_FIX_STRUCT.pack(
            self.flags,
            self.latitude_deg or 0.0,
            self.longitude_deg or 0.0,
            self.altitude_msl_m or 0.0,
            self.hdop or 0.0,
            self.horizontal_accuracy_m or 0.0,
            self.satellites_used or 0,
            self.gga_fix_quality or 0,
            self.baked_heading_deg or 0.0,
        )


def decode_position_fix_section(payload: bytes) -> ReportedPositionFix:
    if len(payload) != POSITION_FIX_SECTION_BYTES:
        raise ValueError(f"position_fix section must be {POSITION_FIX_SECTION_BYTES} bytes, got {len(payload)}")
    flags, latitude, longitude, altitude, hdop, horizontal_accuracy, satellites, gga_quality, heading = (
        _POSITION_FIX_STRUCT.unpack(payload)
    )

    def flagged(flag: int, value):
        return value if flags & flag else None

    def flagged_finite(flag: int, value: float) -> float | None:
        # A non-finite float is absent, as the Rust decoder's JSON (null) says;
        # NaN in node metadata would also break strict JSON encoders downstream.
        return value if flags & flag and math.isfinite(value) else None

    return ReportedPositionFix(
        flags=flags,
        latitude_deg=flagged_finite(POSITION_FIX_HAS_FIX_FLAG, latitude),
        longitude_deg=flagged_finite(POSITION_FIX_HAS_FIX_FLAG, longitude),
        altitude_msl_m=flagged_finite(POSITION_FIX_HAS_ALTITUDE_FLAG, altitude),
        hdop=flagged_finite(POSITION_FIX_HAS_HDOP_FLAG, hdop),
        horizontal_accuracy_m=flagged_finite(POSITION_FIX_HAS_HORIZONTAL_ACCURACY_FLAG, horizontal_accuracy),
        satellites_used=flagged(POSITION_FIX_HAS_SATELLITES_USED_FLAG, satellites),
        gga_fix_quality=flagged(POSITION_FIX_HAS_GGA_FIX_QUALITY_FLAG, gga_quality),
        baked_heading_deg=flagged_finite(POSITION_FIX_HAS_BAKED_HEADING_FLAG, heading),
    )

