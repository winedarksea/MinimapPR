"""Pull the captured multichannel window for a session and describe its sources.

IAMF recording is the only raw-audio disk exception; the real-time ingest/DSP
path stays memory-only.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from minimappr.core.capture_session import CaptureSessionRecord
from minimappr.core.capture_write_through import CaptureRenderAudioSource
from minimappr.recording_render.render_types import RecordingSource


class RawStoreRenderNotWiredError(RuntimeError):
    """The session's audio is only complete in its raw store, which this render cannot read yet."""


async def extract_capture_audio(
    record: CaptureSessionRecord,
    multi_sensor_buffer: Optional[Any],  # minimappr.core.audio_buffer.MultiSensorBuffer
    start_ns: int,
    end_ns: int,
) -> tuple[NDArray[np.float32], int, dict]:
    """Return (channels, capture_rate_hz, sync_diagnostics) for [start_ns, end_ns].

    IAMF recording is the only raw-audio disk exception. The real-time Rust
    ingest/DSP path remains memory-only, so Rust journal extraction is not
    available here.

    A session whose ``render_audio_source`` is ``raw_store`` (the in-memory
    mirror is incomplete, or gone) fails loudly: reading the raw store is R13's
    wiring, and neither the truncated mirror nor the live rolling buffer may
    stand in for it. The session fails with its raw store kept for re-render.
    """
    if record.render_audio_source == CaptureRenderAudioSource.RAW_STORE.value:
        raise RawStoreRenderNotWiredError(
            f"session {record.session_id} must render from its raw store ({record.raw_store_path}); "
            "raw-store rendering is not wired yet, raw audio kept for re-render"
        )
    if record.capture_audio_buffer is not None:
        capture_buf = record.capture_audio_buffer
        sensor_ids = record.channel_sensor_ids
        return await asyncio.to_thread(
            capture_buf.extract_range, sensor_ids, start_ns, end_ns
        )
    if record.use_python_ingest and multi_sensor_buffer is not None:
        return await multi_sensor_buffer.extract_range(
            record.channel_sensor_ids, start_ns, end_ns
        )
    raise RuntimeError(
        "IAMF capture requires the dedicated recording buffer; Rust raw journal extraction is disabled"
    )


def _build_recording_source_inventory(
    stream_key: str,
    *,
    channel_count: int,
    sample_rate_hz: int,
    n_samples: int,
    start_ns: int,
    end_ns: int,
) -> list[RecordingSource]:
    """Describe timestamped sources available to the offline render.

    v1 renders the Ambisonic scene from the primary Sirith stream. The inventory
    keeps the interface explicit so cross-node object beamforming can add more
    entries without changing the IAMF export contract.
    """
    requested_duration_s = max((end_ns - start_ns) / 1_000_000_000.0, 1e-9)
    observed_duration_s = n_samples / max(sample_rate_hz, 1)
    return [
        RecordingSource(
            stream_key=stream_key,
            channel_count=channel_count,
            sample_rate_hz=sample_rate_hz,
            role="primary_scene_and_object_fallback",
            coverage_ratio=float(np.clip(observed_duration_s / requested_duration_s, 0.0, 1.0)),
        )
    ]
