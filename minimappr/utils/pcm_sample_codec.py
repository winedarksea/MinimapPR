"""Server-side PCM sample codec: ``f32le``, ``pcm16le`` and packed ``pcm24le``.

Python twin of ``minimappr-core/src/pcm_sample_codec.rs`` (use-case plan 4E:
the server stops re-quantising audio); both read
``tests/fixtures/pcm_sample_codec_cases.json`` and must produce identical bytes.

Integer full scale is ``2^(bits-1)``: encode ``floor(x * 2^(bits-1) + d + 0.5)``
clamped to ``[-2^(bits-1), 2^(bits-1) - 1]``, decode ``int / 2^(bits-1)`` (the
firmware wire decode). ``d`` is 0 for rounding and a ±1 LSB TPDF dither for
listening output. The dither is counter based (``lowbias32`` of
``seed + 2*index`` and ``seed + 2*index + 1``) so it vectorises and a writer
emitting frame by frame passes the running sample index instead of repeating
the sequence every frame. Arithmetic is float64 with ``floor(v + 0.5)``
tie-breaking (as Rust); non-finite input encodes as 0.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray


class PcmSampleEncoding(str, Enum):
    F32LE = "f32le"
    PCM16LE = "pcm16le"
    PCM24LE = "pcm24le"

    @property
    def bytes_per_sample(self) -> int:
        return _BYTES_PER_SAMPLE[self]


_BYTES_PER_SAMPLE = {
    PcmSampleEncoding.F32LE: 4,
    PcmSampleEncoding.PCM16LE: 2,
    PcmSampleEncoding.PCM24LE: 3,
}
_INTEGER_BITS = {PcmSampleEncoding.PCM16LE: 16, PcmSampleEncoding.PCM24LE: 24}
_UINT32_MASK = np.uint64(0xFFFFFFFF)
_TWO_POW_32 = 4_294_967_296.0


class PcmSampleCodecError(ValueError):
    """A payload cannot be decoded in the stated encoding."""


@dataclass(frozen=True, slots=True)
class TpdfDither:
    """±1 LSB triangular dither; ``first_sample_index`` = this call's offset in the stream."""

    seed: int
    first_sample_index: int = 0


# ``None`` = round to nearest (right for data from an integer source no wider
# than the target: there is nothing below one LSB to protect).
PcmQuantization = TpdfDither | None


def parse_pcm_sample_encoding(name: str) -> PcmSampleEncoding:
    try:
        return PcmSampleEncoding(name)
    except ValueError as exc:
        raise PcmSampleCodecError(f"unknown PCM sample encoding {name!r}") from exc


def _lowbias32(values: NDArray[np.uint64]) -> NDArray[np.uint64]:
    values = values ^ (values >> np.uint64(16))
    values = (values * np.uint64(0x7FEB352D)) & _UINT32_MASK
    values = values ^ (values >> np.uint64(15))
    values = (values * np.uint64(0x846CA68B)) & _UINT32_MASK
    return values ^ (values >> np.uint64(16))


def tpdf_dither_lsb(seed: int, first_sample_index: int, sample_count: int) -> NDArray[np.float64]:
    """Dither in LSB for ``sample_count`` consecutive samples (same values as Rust)."""
    indices = (np.arange(sample_count, dtype=np.uint64) + np.uint64(first_sample_index & 0xFFFFFFFF)) & _UINT32_MASK
    keys = (np.uint64(seed & 0xFFFFFFFF) + indices * np.uint64(2)) & _UINT32_MASK
    first_draw = _lowbias32(keys).astype(np.float64)
    second_draw = _lowbias32((keys + np.uint64(1)) & _UINT32_MASK).astype(np.float64)
    return (first_draw - second_draw) / _TWO_POW_32


def quantise_samples(samples: NDArray, bits: int, quantization: PcmQuantization = None) -> NDArray[np.int32]:
    """Float samples → integer levels at ``bits`` width (any array shape)."""
    values = np.asarray(samples, dtype=np.float32).astype(np.float64)
    finite = np.isfinite(values)
    values = np.where(finite, values, 0.0)
    full_scale = float(1 << (bits - 1))
    scaled = values * full_scale
    if quantization is not None:
        flat_dither = tpdf_dither_lsb(quantization.seed, quantization.first_sample_index, scaled.size)
        scaled = scaled + flat_dither.reshape(scaled.shape)
    levels = np.clip(np.floor(scaled + 0.5), -full_scale, full_scale - 1.0)
    return np.where(finite, levels, 0.0).astype(np.int32)


def encode_pcm_samples(
    samples: NDArray,
    encoding: PcmSampleEncoding,
    quantization: PcmQuantization = None,
) -> bytes:
    """Encode (already interleaved, row-major) float samples."""
    encoding = PcmSampleEncoding(encoding)
    flat = np.asarray(samples, dtype=np.float32).reshape(-1)
    if encoding is PcmSampleEncoding.F32LE:
        return flat.astype("<f4").tobytes()
    levels = quantise_samples(flat, _INTEGER_BITS[encoding], quantization)
    if encoding is PcmSampleEncoding.PCM16LE:
        return levels.astype("<i2").tobytes()
    # Packed 24-bit: the low three bytes of each little-endian int32.
    return levels.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


def decode_pcm_samples(raw: bytes, encoding: PcmSampleEncoding) -> NDArray[np.float32]:
    """Decode to float32 (``int / 2^(bits-1)`` for integer encodings)."""
    encoding = PcmSampleEncoding(encoding)
    width = encoding.bytes_per_sample
    if len(raw) % width != 0:
        raise PcmSampleCodecError(
            f"{encoding.value} payload of {len(raw)} bytes is not a whole number of samples"
        )
    if encoding is PcmSampleEncoding.F32LE:
        return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if encoding is PcmSampleEncoding.PCM16LE:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    levels = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
    levels = np.where(levels >= 1 << 23, levels - (1 << 24), levels)
    return levels.astype(np.float32) / np.float32(8_388_608.0)


def encode_interleaved_channels(
    channels_first: NDArray,
    encoding: PcmSampleEncoding,
    quantization: PcmQuantization = None,
) -> bytes:
    """Channel-first ``(channels, frames)`` → frame-major interleaved bytes."""
    array = np.asarray(channels_first, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("Expected a channels-first array")
    return encode_pcm_samples(np.ascontiguousarray(array.T), encoding, quantization)


def decode_interleaved_channels_b64(
    samples_b64: str, channel_count: int, encoding: PcmSampleEncoding
) -> NDArray[np.float32]:
    """Base64 interleaved payload → channel-first ``(channels, frames)`` float32."""
    try:
        raw = base64.b64decode(samples_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise PcmSampleCodecError("Invalid base64 audio payload") from exc
    if not raw:
        raise PcmSampleCodecError("Decoded PCM payload is empty")
    decoded = decode_pcm_samples(raw, encoding)
    if channel_count < 1 or decoded.size % channel_count != 0:
        raise PcmSampleCodecError("Decoded PCM sample count is not divisible by channels")
    return decoded.reshape(-1, channel_count).T


# Seed of the listening-output writers (WAV snippets, served/exported WAVs).
# A fixed seed keeps writer output deterministic; dither only has to be
# independent of the signal, not of other clips.
LISTENING_WRITER_TPDF_DITHER_SEED = 0x4C495354


def listening_pcm16le_bytes(
    channels_first: NDArray,
    seed: int = LISTENING_WRITER_TPDF_DITHER_SEED,
) -> bytes:
    """Listening output → interleaved pcm16le, rounded with TPDF dither.

    Accepts mono ``(frames,)`` or channel-first ``(channels, frames)``; replaces
    the writers' truncating ``(x * 32767).astype('<i2')``.
    """
    array = np.asarray(channels_first, dtype=np.float32)
    quantization = TpdfDither(seed=seed)
    if array.ndim == 1:
        return encode_pcm_samples(array, PcmSampleEncoding.PCM16LE, quantization)
    return encode_interleaved_channels(array, PcmSampleEncoding.PCM16LE, quantization)
