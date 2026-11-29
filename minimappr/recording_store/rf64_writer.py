"""Streaming multichannel PCM writer (WAVE, promoted to RF64 past 4 GiB).

Disk I/O only; runs on the raw store's writer thread, never on the ingest path.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import numpy as np

from minimappr.recording_store.raw_store_config import PCM16_FULL_SCALE, RawSampleFormat
from minimappr.recording_store.rf64_format import (
    PCM_DATA_OFFSET_BYTES,
    build_pcm_header,
    riff_size_for_data_bytes,
)

PCM16_MIN_CODE = -32768
PCM16_MAX_CODE = 32767

BinaryFileOpener = Callable[[Path, str], BinaryIO]


def encode_channels_first_samples(
    channels_first: np.ndarray, sample_format: RawSampleFormat
) -> tuple[bytes, int]:
    """Interleaved little-endian bytes plus the count of samples PCM16 could not hold exactly.

    Decoded capture audio is ``int16 / 32768`` and round-trips bit-exactly; any
    other value is rounded/clipped and counted so a lossy store is visible.
    """
    interleaved = np.ascontiguousarray(np.asarray(channels_first, dtype=np.float32).T)
    if sample_format is RawSampleFormat.FLOAT32:
        return interleaved.astype("<f4", copy=False).tobytes(), 0
    scaled = interleaved.astype(np.float64) * PCM16_FULL_SCALE
    codes = np.clip(np.rint(scaled), PCM16_MIN_CODE, PCM16_MAX_CODE)
    inexact_sample_count = int(np.count_nonzero(codes != scaled))
    return codes.astype("<i2").tobytes(), inexact_sample_count


class Rf64PcmFileWriter:
    """Appends sample frames; ``refresh_header`` makes the file readable at any point."""

    def __init__(
        self,
        path: Path,
        *,
        channel_count: int,
        sample_rate_hz: int,
        sample_format: RawSampleFormat,
        rf64_promotion_threshold_bytes: int,
        binary_file_opener: BinaryFileOpener = open,
    ) -> None:
        if channel_count <= 0 or sample_rate_hz <= 0:
            raise ValueError("channel_count and sample_rate_hz must be positive")
        self.path = Path(path)
        self.channel_count = channel_count
        self.sample_rate_hz = sample_rate_hz
        self.sample_format = sample_format
        self._rf64_promotion_threshold_bytes = rf64_promotion_threshold_bytes
        self._block_align_bytes = channel_count * sample_format.bytes_per_sample
        self.data_bytes = 0
        self.is_rf64 = False
        self.inexact_sample_count = 0
        self._file = binary_file_opener(self.path, "wb")
        self._file.write(self._header())

    @property
    def sample_frames_written(self) -> int:
        return self.data_bytes // self._block_align_bytes

    def write_channels_first(self, channels_first: np.ndarray) -> int:
        """Append ``(channel_count, n)`` samples; returns the first sample frame index written."""
        if channels_first.ndim != 2 or channels_first.shape[0] != self.channel_count:
            raise ValueError(f"expected ({self.channel_count}, n) samples, got {channels_first.shape}")
        first_sample_frame = self.sample_frames_written
        encoded, inexact_sample_count = encode_channels_first_samples(channels_first, self.sample_format)
        self._file.write(encoded)
        self.data_bytes += len(encoded)
        self.inexact_sample_count += inexact_sample_count
        return first_sample_frame

    def refresh_header(self) -> None:
        """Rewrite the size fields for the data written so far and flush to the OS."""
        self._file.flush()
        self._file.seek(0)
        self._file.write(self._header())
        self._file.seek(PCM_DATA_OFFSET_BYTES + self.data_bytes)
        self._file.flush()

    def close(self) -> None:
        try:
            self.refresh_header()
        finally:
            self._file.close()

    def abandon(self) -> None:
        """Close without further writes (after an I/O error the header may be stale)."""
        try:
            self._file.close()
        except OSError:
            pass

    def _header(self) -> bytes:
        if riff_size_for_data_bytes(self.data_bytes) > self._rf64_promotion_threshold_bytes:
            self.is_rf64 = True  # never demoted: the ds64 sizes stay authoritative
        return build_pcm_header(
            channel_count=self.channel_count,
            sample_rate_hz=self.sample_rate_hz,
            sample_format=self.sample_format,
            data_bytes=self.data_bytes,
            use_rf64=self.is_rf64,
        )
