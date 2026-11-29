"""RIFF/WAVE and RF64 (EBU Tech 3306) header layout for multichannel PCM files.

The writer reserves a 28-byte ``JUNK`` chunk ahead of ``fmt``; while the file
is under 4 GiB it is a plain WAVE file, and once it grows past that the
``JUNK`` chunk is rewritten in place as ``ds64`` carrying the 64-bit sizes
(the RF64 rule), so the data offset never moves.
"""

from __future__ import annotations

import struct
import uuid
from dataclasses import dataclass
from typing import BinaryIO

from minimappr.recording_store.raw_store_config import RawSampleFormat

WAVE_FORMAT_PCM = 0x0001
WAVE_FORMAT_IEEE_FLOAT = 0x0003
WAVE_FORMAT_EXTENSIBLE = 0xFFFE
# KSDATAFORMAT_SUBTYPE_{PCM,IEEE_FLOAT}: the format tag as the GUID's first u32 field.
_SUBFORMAT_GUID_TAIL = uuid.UUID("00000000-0000-0010-8000-00aa00389b71").bytes_le[4:]
DS64_PAYLOAD_BYTES = 28  # riffSize u64, dataSize u64, sampleCount u64, tableLength u32
EXTENSIBLE_FMT_PAYLOAD_BYTES = 40
UINT32_SIZE_SENTINEL = 0xFFFFFFFF
# 'RIFF'+size+'WAVE' (12) + JUNK/ds64 (8+28) + fmt (8+40) + data header (8).
PCM_DATA_OFFSET_BYTES = 12 + 8 + DS64_PAYLOAD_BYTES + 8 + EXTENSIBLE_FMT_PAYLOAD_BYTES + 8
_RIFF_SIZE_EXCLUDED_BYTES = 8  # the 'RIFF' id and the size field itself


class Rf64FormatError(ValueError):
    """The file is not a WAVE/RF64 PCM file this module can describe."""


def _format_tag(sample_format: RawSampleFormat) -> int:
    return WAVE_FORMAT_PCM if sample_format is RawSampleFormat.PCM16 else WAVE_FORMAT_IEEE_FLOAT


def build_pcm_header(
    *,
    channel_count: int,
    sample_rate_hz: int,
    sample_format: RawSampleFormat,
    data_bytes: int,
    use_rf64: bool,
) -> bytes:
    """Complete header (``PCM_DATA_OFFSET_BYTES`` long) for ``data_bytes`` of audio."""
    bytes_per_sample = sample_format.bytes_per_sample
    block_align = channel_count * bytes_per_sample
    riff_size = PCM_DATA_OFFSET_BYTES - _RIFF_SIZE_EXCLUDED_BYTES + data_bytes
    sample_frame_count = data_bytes // block_align
    if use_rf64:
        head = b"RF64" + struct.pack("<I", UINT32_SIZE_SENTINEL) + b"WAVE"
        size_chunk = b"ds64" + struct.pack("<IQQQI", DS64_PAYLOAD_BYTES, riff_size, data_bytes, sample_frame_count, 0)
        data_size_field = UINT32_SIZE_SENTINEL
    else:
        if riff_size > UINT32_SIZE_SENTINEL:
            raise Rf64FormatError("a plain WAVE header cannot describe more than 4 GiB")
        head = b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
        size_chunk = b"JUNK" + struct.pack("<I", DS64_PAYLOAD_BYTES) + bytes(DS64_PAYLOAD_BYTES)
        data_size_field = data_bytes
    format_tag = _format_tag(sample_format)
    fmt_chunk = b"fmt " + struct.pack(
        "<IHHIIHHHHI",
        EXTENSIBLE_FMT_PAYLOAD_BYTES,
        WAVE_FORMAT_EXTENSIBLE,
        channel_count,
        sample_rate_hz,
        sample_rate_hz * block_align,
        block_align,
        bytes_per_sample * 8,
        22,  # cbSize of the extensible extension
        bytes_per_sample * 8,  # all bits valid
        0,  # no loudspeaker mask: these are microphone channels
    ) + struct.pack("<I", format_tag) + _SUBFORMAT_GUID_TAIL
    header = head + size_chunk + fmt_chunk + b"data" + struct.pack("<I", data_size_field)
    if len(header) != PCM_DATA_OFFSET_BYTES:
        raise Rf64FormatError(f"internal header length {len(header)} != {PCM_DATA_OFFSET_BYTES}")
    return header


def riff_size_for_data_bytes(data_bytes: int) -> int:
    return PCM_DATA_OFFSET_BYTES - _RIFF_SIZE_EXCLUDED_BYTES + data_bytes


@dataclass(frozen=True, slots=True)
class PcmFileLayout:
    container: str  # "RIFF" or "RF64"
    channel_count: int
    sample_rate_hz: int
    sample_format: RawSampleFormat
    data_offset_bytes: int
    declared_data_bytes: int

    @property
    def block_align_bytes(self) -> int:
        return self.channel_count * self.sample_format.bytes_per_sample


def _sample_format_from_tag(format_tag: int, bits_per_sample: int) -> RawSampleFormat:
    if format_tag == WAVE_FORMAT_PCM and bits_per_sample == 16:
        return RawSampleFormat.PCM16
    if format_tag == WAVE_FORMAT_IEEE_FLOAT and bits_per_sample == 32:
        return RawSampleFormat.FLOAT32
    raise Rf64FormatError(f"unsupported sample format tag={format_tag:#x} bits={bits_per_sample}")


def read_pcm_file_layout(file: BinaryIO) -> PcmFileLayout:
    """Walk the chunk list up to ``data``; RF64 sizes come from ``ds64``."""
    file.seek(0)
    head = file.read(12)
    if len(head) < 12 or head[8:12] != b"WAVE" or head[:4] not in (b"RIFF", b"RF64"):
        raise Rf64FormatError("not a RIFF/RF64 WAVE file")
    container = head[:4].decode("ascii")
    ds64_data_bytes: int | None = None
    fmt: tuple[int, int, int, int] | None = None  # tag, channels, rate, bits
    while True:
        chunk_header = file.read(8)
        if len(chunk_header) < 8:
            raise Rf64FormatError("no data chunk")
        chunk_id = chunk_header[:4]
        (chunk_size,) = struct.unpack("<I", chunk_header[4:])
        if chunk_id == b"data":
            if fmt is None:
                raise Rf64FormatError("data chunk before fmt chunk")
            data_bytes = chunk_size
            if container == "RF64" and chunk_size == UINT32_SIZE_SENTINEL:
                if ds64_data_bytes is None:
                    raise Rf64FormatError("RF64 file without ds64 chunk")
                data_bytes = ds64_data_bytes
            format_tag, channel_count, sample_rate_hz, bits_per_sample = fmt
            return PcmFileLayout(
                container=container,
                channel_count=channel_count,
                sample_rate_hz=sample_rate_hz,
                sample_format=_sample_format_from_tag(format_tag, bits_per_sample),
                data_offset_bytes=file.tell(),
                declared_data_bytes=data_bytes,
            )
        payload = file.read(chunk_size + (chunk_size & 1))
        if chunk_id == b"ds64":
            _riff_size, ds64_data_bytes = struct.unpack("<QQ", payload[:16])
        elif chunk_id == b"fmt ":
            format_tag, channel_count, sample_rate_hz, _byte_rate, _align, bits_per_sample = struct.unpack(
                "<HHIIHH", payload[:16]
            )
            if format_tag == WAVE_FORMAT_EXTENSIBLE:
                (format_tag,) = struct.unpack("<H", payload[24:26])
            fmt = (format_tag, channel_count, sample_rate_hz, bits_per_sample)
