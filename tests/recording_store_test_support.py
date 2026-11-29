"""Shared helpers for tests/test_recording_store_*.py."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from minimappr.recording_store.raw_store_writer import RawRecordingStoreWriter

SAMPLE_RATE_HZ = 48_000
FRAME_SAMPLES = 960
NANOSECONDS_PER_SECOND = 1_000_000_000
FRAME_DURATION_NS = FRAME_SAMPLES * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ


def pcm16_exact_frame(rng: np.random.Generator, channel_count: int, sample_count: int = FRAME_SAMPLES) -> np.ndarray:
    """Float32 ``(channels, n)`` holding decoded-capture values (``int16 / 32768``)."""
    codes = rng.integers(-32768, 32768, size=(channel_count, sample_count), dtype=np.int32)
    return (codes.astype(np.float32) / np.float32(32768.0)).astype(np.float32)


def sensor_ids_for_node(node_id: str, channel_count: int) -> list[str]:
    return [f"{node_id}:mic{channel_index}" for channel_index in range(channel_count)]


def append_node_frame(
    writer: RawRecordingStoreWriter,
    sensor_ids: Sequence[str],
    start_time_ns: int,
    channels_first: np.ndarray,
    *,
    time_quality: str | None = "gps_locked",
    sequence: int | None = None,
    start_sample_index: int | None = None,
    skip_channel_indices: Sequence[int] = (),
) -> None:
    """Append one node frame the way the capture buffer does: one mono call per sensor."""
    for channel_index, sensor_id in enumerate(sensor_ids):
        if channel_index in skip_channel_indices:
            continue
        accepted = writer.append_sensor_frame(
            sensor_id=sensor_id,
            sample_rate_hz=SAMPLE_RATE_HZ,
            start_time_ns=start_time_ns,
            samples=channels_first[channel_index],
            start_sample_index=start_sample_index,
            time_quality=time_quality,
            sequence=sequence,
        )
        assert accepted
