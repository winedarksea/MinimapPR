"""Raw write-through for capture sessions: config, writer lifecycle, render-source choice.

A recording streams every mirrored frame to a ``RawRecordingStoreWriter``
(R6) at ``<object_recording_raw_root_dir>/<session_id>`` while a bounded
in-memory mirror keeps short sessions cheap to render. At stop the writer is
closed off the event loop, its state lands on the session record
(``render_status["raw"]`` / ``render_errors["raw"]``) and the render source is
chosen explicitly: the in-memory mirror when it holds the whole session, else
the raw store. When neither holds the whole session the post-processing fails
loudly instead of rendering a truncated capture; the raw store and the
session row stay for a later re-render.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from minimappr.core.object_recording_config import EXPORT_FORMAT_RAW, ObjectRecordingConfig
from minimappr.object_render.types import RenderStatus
from minimappr.recording_store import (
    RawRecordingStoreWriter,
    RawStoreWriterState,
    RawStoreWriteStatus,
    raw_store_session_directory,
)

if TYPE_CHECKING:
    from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer
    from minimappr.core.capture_session import CaptureSessionRecord

logger = logging.getLogger(__name__)

RECORDING_CAPTURE_KIND = "recording"


@dataclass(frozen=True, slots=True)
class CaptureWriteThroughConfig:
    # In-memory mirror bound. 300 s is the old hard session cap: 4 ch x 48 kHz
    # float32 is ~230 MB per node, the most a Pi-class host should pre-allocate.
    # Longer sessions render from the raw store (write-through must be on).
    in_memory_capture_bound_seconds: float = 300.0
    # Mirror headroom past the session's wall-clock cap. The auto-stop lands
    # up to a poll late and frames already in flight (ingest queue, packet
    # timestamps ahead of server time) still arrive; without headroom a
    # session stopped at its cap overflowed by ~0.4 s, was marked incomplete
    # and, with no raw store (calibration), lost its whole capture.
    in_memory_capture_headroom_seconds: float = 5.0
    # Wall-clock auto-stop check period; the stop lands at most this late.
    auto_stop_poll_interval_seconds: float = 0.5
    # Writer close (drain queue + finalize RF64 headers). A 10 s queue of
    # frames drains in well under a second; a slow/failing disk gets this long.
    raw_store_close_timeout_seconds: float = 120.0
    # Finished sessions are dropped from the manager's in-memory map after
    # this; routes fall back to the capture_sessions row.
    finished_session_memory_retention_seconds: float = 86_400.0

    def __post_init__(self) -> None:
        for name in (
            "in_memory_capture_bound_seconds",
            "in_memory_capture_headroom_seconds",
            "auto_stop_poll_interval_seconds",
            "raw_store_close_timeout_seconds",
            "finished_session_memory_retention_seconds",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


class CaptureRenderAudioSource(StrEnum):
    """Where the post-stop render reads the session audio from."""

    CAPTURE_BUFFER = "capture_buffer"
    RAW_STORE = "raw_store"


RawStoreWriterFactory = Callable[..., RawRecordingStoreWriter]


class CaptureWriteThroughStartError(RuntimeError):
    """The session cannot start without truncating (no usable raw store for a long session)."""


def raw_store_node_channel_map(
    *,
    stream_key: str,
    channel_sensor_ids: Sequence[str],
    node_channel_map: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    """Per-node sensors the raw store writes: the request's map, else the primary stream as one node."""
    if node_channel_map:
        return {node_id: list(sensor_ids) for node_id, sensor_ids in node_channel_map.items() if sensor_ids}
    return {stream_key: list(channel_sensor_ids)}


def write_through_applies(capture_kind: str, config: ObjectRecordingConfig | None) -> bool:
    # Calibration bundles have their own on-disk format and lifecycle.
    return config is not None and capture_kind == RECORDING_CAPTURE_KIND and config.raw_write_through_enabled


def check_session_fits_without_raw_store(
    *, max_duration_seconds: float, write_through_config: CaptureWriteThroughConfig, reason: str
) -> None:
    """Raise when the in-memory mirror alone would truncate a session of ``max_duration_seconds``."""
    bound_seconds = write_through_config.in_memory_capture_bound_seconds
    if max_duration_seconds > bound_seconds:
        raise CaptureWriteThroughStartError(
            f"session cap {max_duration_seconds:.1f} s exceeds the in-memory capture bound "
            f"{bound_seconds:.1f} s and there is no raw store ({reason}); lower max_duration_s or "
            "enable object_recording_raw_write_through_enabled"
        )


def start_session_raw_store(
    record: CaptureSessionRecord,
    *,
    config: ObjectRecordingConfig,
    node_channel_map: Mapping[str, Sequence[str]],
    writer_factory: RawStoreWriterFactory,
) -> RawRecordingStoreWriter:
    """Create + start the writer and point the record at it (raises on a bad map or start)."""
    # Absolute: retention and cleanup may run from another cwd (a relative path there
    # silently deletes nothing while the column is cleared).
    session_directory = raw_store_session_directory(config.raw_root_dir, record.session_id).resolve()
    writer = writer_factory(
        session_id=record.session_id,
        session_directory=session_directory,
        node_channel_map=node_channel_map,
    )
    writer.start()
    record.raw_store_writer = writer
    record.raw_store_path = session_directory
    record.render_status[EXPORT_FORMAT_RAW] = RenderStatus.RENDERING.value
    return writer


def mark_raw_store_unavailable(record: CaptureSessionRecord, error: str) -> None:
    record.render_status[EXPORT_FORMAT_RAW] = RenderStatus.FAILED.value
    record.render_errors[EXPORT_FORMAT_RAW] = error


def apply_raw_store_status(record: CaptureSessionRecord, status: RawStoreWriteStatus) -> None:
    """Writer outcome onto the C1 session columns; frame drops are reported, never hidden."""
    record.raw_store_status = status
    if status.state is RawStoreWriterState.FAILED:
        mark_raw_store_unavailable(record, status.error or "raw store writer failed")
        return
    record.render_status[EXPORT_FORMAT_RAW] = RenderStatus.COMPLETED.value
    dropped_by_node = {
        counters.node_id: sum(counters.sensor_frames_dropped.values())
        for counters in status.nodes
        if counters.sensor_frames_dropped
    }
    if any(dropped_by_node.values()):
        record.render_errors[EXPORT_FORMAT_RAW] = "raw store dropped sensor frames: " + ", ".join(
            f"{node_id}={count}" for node_id, count in sorted(dropped_by_node.items()) if count
        )


async def close_session_raw_store(record: CaptureSessionRecord, *, timeout_seconds: float) -> None:
    """Drain + finalize the writer in a worker thread and record its outcome."""
    writer = record.raw_store_writer
    if writer is None:
        return
    try:
        status = await asyncio.to_thread(writer.close, timeout_seconds)
    except Exception as exc:  # noqa: BLE001 - a close failure is recorded on the session, not raised past it
        mark_raw_store_unavailable(record, f"raw store close failed: {type(exc).__name__}: {exc}")
        logger.error("session %s: raw store close failed: %s", record.session_id, exc)
    else:
        apply_raw_store_status(record, status)
    finally:
        record.raw_store_writer = None


async def abandon_session_raw_store(record: CaptureSessionRecord, *, timeout_seconds: float) -> None:
    """Session failed to start: close the writer and remove the store (no row will own it)."""
    await close_session_raw_store(record, timeout_seconds=timeout_seconds)
    raw_store_path: Path | None = record.raw_store_path
    if raw_store_path is not None:
        await asyncio.to_thread(shutil.rmtree, raw_store_path, True)
        record.raw_store_path = None


def raw_store_holds_session(record: CaptureSessionRecord) -> bool:
    status = record.raw_store_status
    return record.raw_store_path is not None and status is not None and status.state is RawStoreWriterState.CLOSED


def choose_render_audio_source(
    record: CaptureSessionRecord, capture_buffer: ChunkedCaptureSessionBuffer | None
) -> CaptureRenderAudioSource:
    """In-memory mirror when complete, else the closed raw store; raise when neither holds the session."""
    if capture_buffer is not None:
        completeness = capture_buffer.in_memory_completeness(record.channel_sensor_ids)
        if completeness.complete:
            return CaptureRenderAudioSource.CAPTURE_BUFFER
        if raw_store_holds_session(record):
            return CaptureRenderAudioSource.RAW_STORE
        if completeness.extractable:
            logger.warning("session %s: %s; rendering what it holds", record.session_id, completeness.describe())
            return CaptureRenderAudioSource.CAPTURE_BUFFER
        raw_error = record.render_errors.get(EXPORT_FORMAT_RAW, "no raw store for this session")
        raise RuntimeError(f"{completeness.describe()} and the raw store is unusable ({raw_error})")
    if raw_store_holds_session(record):
        return CaptureRenderAudioSource.RAW_STORE
    raise RuntimeError("session has neither an in-memory capture nor a closed raw store to render from")
