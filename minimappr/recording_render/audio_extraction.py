"""Pull the captured multichannel window for a session and describe its sources.

Where the audio comes from is decided at stop (R10, ``record.render_audio_source``)
and is never substituted silently:

* ``capture_buffer``: the session's complete in-memory mirror (short sessions).
* ``raw_store``: the R6 per-node raw store (the mirror is incomplete or gone,
  and always for re-render), streamed into a scratch-dir memmap
  (``raw_store_audio_source``).

IAMF recording is the only raw-audio disk exception; the real-time ingest/DSP
path stays memory-only.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from minimappr.core.capture_session import CaptureSessionRecord
from minimappr.core.capture_write_through import CaptureRenderAudioSource
from minimappr.object_render.cross_node_alignment import NodeTimeQualitySummary
from minimappr.recording_render.node_render_audio import NodeRenderAudio
from minimappr.recording_render.raw_store_audio_source import (
    DEFAULT_RAW_STORE_AUDIO_READ_CONFIG,
    read_node_audio_from_raw_store,
    resolve_raw_store_node_id,
)
from minimappr.recording_render.sensor_identifiers import _node_id_from_sensor_id
from minimappr.recording_store.gap_crossfade import apply_gap_crossfades
from minimappr.recording_store.raw_store_config import GapCrossfadeConfig

RENDER_SCRATCH_DIRECTORY_NAME = "render_scratch"


async def load_session_listener_audio(
    record: CaptureSessionRecord,
    multi_sensor_buffer: Optional[Any],  # minimappr.core.audio_buffer.MultiSensorBuffer
    start_ns: int,
    end_ns: int,
    *,
    scratch_dir: Path,
    gap_crossfade_config: GapCrossfadeConfig = DEFAULT_RAW_STORE_AUDIO_READ_CONFIG.gap_crossfade,
) -> tuple[NodeRenderAudio, NodeTimeQualitySummary | None]:
    """The recording node's audio for [start_ns, end_ns] from the source chosen at stop."""
    if record.render_audio_source == CaptureRenderAudioSource.RAW_STORE.value:
        if record.raw_store_path is None:
            raise RuntimeError(f"session {record.session_id} must render from its raw store, but has none")
        node_id = resolve_raw_store_node_id(record.raw_store_path, record.stream_key)
        return await asyncio.to_thread(
            read_node_audio_from_raw_store,
            record.raw_store_path,
            node_id,
            start_time_ns=start_ns,
            end_time_ns=end_ns,
            scratch_dir=scratch_dir,
        )
    if record.capture_audio_buffer is None:
        raise RuntimeError(
            f"session {record.session_id} was set to render from its in-memory capture, but the capture buffer is gone"
        )
    channels, sample_rate_hz, sync_diag, coverage = await asyncio.to_thread(
        record.capture_audio_buffer.extract_range_with_coverage, record.channel_sensor_ids, start_ns, end_ns
    )
    # Lost packets are zeros at their timeline position (the mirror places frames by sample
    # index / time, never splicing). Report them as holes and fade their edges exactly like
    # the raw-store reader, so both sources hand the render the same audio and coverage.
    samples = apply_gap_crossfades(
        np.asarray(channels, dtype=np.float32), coverage, gap_crossfade_config.fade_samples(int(sample_rate_hz))
    )
    audio = NodeRenderAudio(
        node_id=_node_id_from_sensor_id(record.stream_key),
        samples=samples,
        coverage=coverage,
        sample_rate_hz=int(sample_rate_hz),
        start_time_ns=int(start_ns),
        channel_sensor_ids=tuple(record.channel_sensor_ids),
        audio_source=CaptureRenderAudioSource.CAPTURE_BUFFER.value,
        diagnostics={"capture_buffer": sync_diag},
    )
    return audio, None


async def extract_capture_audio(
    record: CaptureSessionRecord,
    multi_sensor_buffer: Optional[Any],  # minimappr.core.audio_buffer.MultiSensorBuffer
    start_ns: int,
    end_ns: int,
) -> tuple[NDArray[np.float32], int, dict]:
    """Return (channels, capture_rate_hz, sync_diagnostics) for [start_ns, end_ns].

    Raw-store sessions are read into ``<work_dir>/render_scratch``.
    """
    if record.render_audio_source == CaptureRenderAudioSource.RAW_STORE.value:
        audio, _ = await load_session_listener_audio(
            record, multi_sensor_buffer, start_ns, end_ns, scratch_dir=record.work_dir / RENDER_SCRATCH_DIRECTORY_NAME
        )
        coverage_ratio = 1.0 - audio.uncovered_sample_count / max(audio.sample_count, 1)
        diag = {
            "requested_start_ns": start_ns,
            "requested_end_ns": end_ns,
            "actual_audio_start_ns": start_ns,
            "actual_audio_end_ns": end_ns,
            "capture_rate_hz": audio.sample_rate_hz,
            "n_samples": audio.sample_count,
            "source": CaptureRenderAudioSource.RAW_STORE.value,
            "coverage_ratio": coverage_ratio,
            "coverage_warnings": [] if audio.uncovered_sample_count == 0 else [
                f"raw store has {audio.uncovered_sample_count} uncovered samples (zeros, gap-faded)"
            ],
            **audio.diagnostics,
        }
        return audio.samples, audio.sample_rate_hz, diag
    return await _extract_from_capture_buffer(record, multi_sensor_buffer, start_ns, end_ns)


async def _extract_from_capture_buffer(
    record: CaptureSessionRecord,
    multi_sensor_buffer: Optional[Any],
    start_ns: int,
    end_ns: int,
) -> tuple[NDArray[np.float32], int, dict]:
    if record.capture_audio_buffer is not None:
        # Same coverage-aware read as the IAMF listener path: lost packets are faded at their
        # edges instead of hard-cut, so the ambisonics bed does not click at gaps.
        audio, _ = await load_session_listener_audio(
            record, multi_sensor_buffer, start_ns, end_ns, scratch_dir=record.work_dir / RENDER_SCRATCH_DIRECTORY_NAME
        )
        return audio.samples, audio.sample_rate_hz, audio.diagnostics["capture_buffer"]
    if record.use_python_ingest and multi_sensor_buffer is not None:
        return await _extract_from_live_buffer(multi_sensor_buffer, record.channel_sensor_ids, start_ns, end_ns)
    raise RuntimeError(
        "IAMF capture requires the dedicated recording buffer or a raw store; Rust raw journal extraction is disabled"
    )


async def _extract_from_live_buffer(
    multi_sensor_buffer: Any,
    channel_sensor_ids: list[str],
    start_ns: int,
    end_ns: int,
    gap_crossfade_config: GapCrossfadeConfig = DEFAULT_RAW_STORE_AUDIO_READ_CONFIG.gap_crossfade,
) -> tuple[NDArray[np.float32], int, dict]:
    """The Python-ingest live buffer, gap-faded like the capture-buffer branch so
    the ambisonics bed does not hard-cut at lost packets either."""
    channels, sample_rate_hz, sync_diag, coverage = await multi_sensor_buffer.extract_range_with_coverage(
        channel_sensor_ids, start_ns, end_ns
    )
    coverage = np.atleast_2d(coverage)
    # A capsule with no audio anywhere in the window stays a zero channel (as before
    # the fades) and is reported; letting its all-False row into the joint mask would
    # silence the whole bed.
    present_rows = coverage.any(axis=1)
    sync_diag["absent_channel_sensor_ids"] = [
        sensor_id for sensor_id, present in zip(channel_sensor_ids, present_rows, strict=True) if not present
    ]
    if not present_rows.any():
        return np.asarray(channels, dtype=np.float32), sample_rate_hz, sync_diag
    # One mask for the present channels, as the capture buffer reports it: the bed
    # is faded wherever any present capsule is missing, so the B-format stays consistent.
    present_channels_covered = np.logical_and.reduce(coverage[present_rows], axis=0)
    samples = await asyncio.to_thread(
        apply_gap_crossfades,
        np.asarray(channels, dtype=np.float32),
        present_channels_covered,
        gap_crossfade_config.fade_samples(int(sample_rate_hz)),
    )
    return samples, sample_rate_hz, sync_diag
