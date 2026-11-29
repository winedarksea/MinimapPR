"""Module-local configuration for the raw recording store (writer, reader, gap fades).

Defaults are documented here; Settings wiring (if any) goes through the C1
``ObjectRecordingConfig`` contract by the integrating package.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# Decoded capture audio is ``int16 / 32768`` (utils/audio.decode_pcm16le_b64), so
# this scale makes PCM16 storage lossless for every frame the ingest path decodes.
PCM16_FULL_SCALE = 32768.0
NANOSECONDS_PER_SECOND = 1_000_000_000


class RawSampleFormat(str, Enum):
    """Sample format of a node's RF64 audio file."""

    # Native capture format (nodes send PCM16); exact for decoded frames.
    PCM16 = "pcm16"
    # Lossless for any float32 source (e.g. simulated or resampled audio).
    FLOAT32 = "float32"

    @property
    def bytes_per_sample(self) -> int:
        return 2 if self is RawSampleFormat.PCM16 else 4


@dataclass(frozen=True, slots=True)
class RawStoreWriterConfig:
    sample_format: RawSampleFormat = RawSampleFormat.PCM16
    # Producer queue bound in single-sensor frames. 8192 is ~10 s of a 4-node x
    # 4-channel site at 50 frames/s; past it frames are dropped and counted
    # instead of blocking the ingest path.
    max_queued_sensor_frames: int = 8192
    # Producer-side drops waiting for the writer thread to log them. Past this
    # bound a drop is still counted but its timing-log record is skipped (and
    # that is counted too).
    max_unlogged_dropout_records: int = 65536
    # Per node: incomplete multichannel frames held while their other channels
    # arrive. Channels of one frame arrive back to back, so a few suffice; the
    # oldest is written with its missing channels zeroed (and logged) beyond it.
    max_pending_partial_frames_per_node: int = 8
    # Header sizes and the timing log are flushed this often, so a crash leaves
    # a readable file covering all but the last interval.
    header_refresh_interval_seconds: float = 5.0
    # Writer thread wake-up when idle (bounds close/flush latency).
    queue_poll_interval_seconds: float = 0.25
    # A RIFF file is promoted to RF64 once its RIFF size would exceed this. The
    # WAV limit is 2**32 - 1; tests lower it to exercise RF64 without 4 GB files.
    rf64_promotion_threshold_bytes: int = 0xFFFFFFFF

    def __post_init__(self) -> None:
        if self.max_queued_sensor_frames <= 0:
            raise ValueError("max_queued_sensor_frames must be positive")
        if self.max_unlogged_dropout_records <= 0:
            raise ValueError("max_unlogged_dropout_records must be positive")
        if self.max_pending_partial_frames_per_node <= 0:
            raise ValueError("max_pending_partial_frames_per_node must be positive")
        if self.header_refresh_interval_seconds <= 0 or self.queue_poll_interval_seconds <= 0:
            raise ValueError("writer intervals must be positive")
        if not 0 < self.rf64_promotion_threshold_bytes <= 0xFFFFFFFF:
            raise ValueError("rf64_promotion_threshold_bytes must be in (0, 2**32 - 1]")


@dataclass(frozen=True, slots=True)
class ListenerTimelinePlacementConfig:
    # A frame whose packet time lands within this fraction of its own length of
    # the previous frame's end is placed contiguously (timestamp jitter), the
    # same rule ChunkedCaptureSessionBuffer applies; farther away it is placed
    # by its timestamp, leaving a gap or overwriting (later frame wins).
    snap_tolerance_frame_fraction: float = 0.5
    # Granularity of the block reader's out-of-order index (min placed start of every
    # frame from a chunk onward): memory is 8 B per chunk, and at most one chunk of
    # frames is read ahead (held in memory) beyond what the current block needs.
    reorder_index_chunk_frames: int = 64
    # Cap on frames read ahead and held while waiting for an earlier-stamped frame
    # further on in the file. Bounds memory when that frame is a far-past outlier,
    # which is then counted late (as without reordering) rather than buffered for.
    reorder_max_pending_frames: int = 512

    def __post_init__(self) -> None:
        if not 0.0 <= self.snap_tolerance_frame_fraction < 1.0:
            raise ValueError("snap_tolerance_frame_fraction must be in [0, 1)")
        if self.reorder_index_chunk_frames <= 0:
            raise ValueError("reorder_index_chunk_frames must be positive")
        if self.reorder_max_pending_frames <= 0:
            raise ValueError("reorder_max_pending_frames must be positive")


@dataclass(frozen=True, slots=True)
class GapCrossfadeConfig:
    # Raised-cosine fade length at each gap edge. 5 ms removes the click of a
    # hard cut to silence without audibly shortening the surrounding audio.
    fade_duration_ms: float = 5.0

    def __post_init__(self) -> None:
        if self.fade_duration_ms < 0:
            raise ValueError("fade_duration_ms must be >= 0")

    def fade_samples(self, sample_rate_hz: int) -> int:
        return int(round(self.fade_duration_ms * sample_rate_hz / 1000.0))
