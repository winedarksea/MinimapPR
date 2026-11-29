"""Capture Session Manager.

Coordinates the full recording lifecycle:
  PENDING → RECORDING → AWAITING_FINAL_TRACKS → PROCESSING → COMPLETED | FAILED

Responsibilities:
- Mirrors session audio from the live ``MultiSensorBuffer`` into a bounded
  per-session ``ChunkedCaptureSessionBuffer`` and, for recordings, writes every
  frame through to the raw store (``core/capture_write_through.py``).
- Spawns the ffmpeg video subprocess via VideoCapture.
- Auto-stops a session at its duration cap (``stop_reason=max_duration``);
  the render then runs as for an operator stop.
- On stop: enqueues background post-processing so the API returns immediately.
- On FAILED: sweeps large intermediates from the work directory. The raw store
  and the session row stay so the session can be re-rendered.

Capture needs the combined process role (the ingest buffer lives in this
process; probe E): under Rust ingest the sidecar republishes every decoded
frame into that buffer. The old Rust range-lease path was unreachable from the
routes and is refused explicitly.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import time
import uuid
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from minimappr.core.capture_write_through import (
    CaptureWriteThroughConfig,
    CaptureWriteThroughStartError,
    RawStoreWriterFactory,
    abandon_session_raw_store,
    check_session_fits_without_raw_store,
    choose_render_audio_source,
    close_session_raw_store,
    mark_raw_store_unavailable,
    raw_store_node_channel_map,
    start_session_raw_store,
    write_through_applies,
)
from minimappr.object_render.types import CaptureStopReason
from minimappr.recording_store import RawRecordingStoreWriter

if TYPE_CHECKING:
    from minimappr.core.audio_buffer import MultiSensorBuffer
    from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer
    from minimappr.core.object_recording_config import ObjectRecordingConfig
    from minimappr.recording_store import RawStoreWriteStatus

logger = logging.getLogger(__name__)

RANGE_LEASE_CAPTURE_UNSUPPORTED = (
    "Rust range-lease capture is not supported: recordings mirror the in-process ingest buffer, "
    "which needs the combined process role (sidecar_url must be None)"
)


class CaptureState(str, enum.Enum):
    PENDING = "pending"
    RECORDING = "recording"
    AWAITING_FINAL_TRACKS = "awaiting_final_tracks"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


TERMINAL_CAPTURE_STATES = frozenset({CaptureState.COMPLETED, CaptureState.FAILED})


@dataclass
class CaptureSessionRecord:
    session_id: str
    state: CaptureState
    stream_key: str
    range_lease_id: Optional[str]
    """Legacy column; always None (range-lease capture is refused)."""
    start_time_ns: Optional[int]
    end_time_ns: Optional[int]
    first_frame_pts_ns: Optional[int]
    work_dir: Path
    video_path: Optional[Path]
    ambix_path: Optional[Path]
    iamf_path: Optional[Path]
    youtube_path: Optional[Path]
    error: Optional[str]
    created_ns: int = field(default_factory=time.time_ns)
    use_python_ingest: bool = False
    channel_sensor_ids: list[str] = field(default_factory=list)
    capture_audio_buffer: Optional["ChunkedCaptureSessionBuffer"] = field(default=None, repr=False)
    include_iamf: bool = True
    """When False, skip IAMF encoding (ambisonics-only recording)."""
    include_video: bool = True
    """When False, no video was captured for this session."""
    object_path: Optional[Path] = None
    """Selected mono IAMF object slot rendered for review."""
    visual_path: Optional[Path] = None
    """Deterministic COP-like MP4 visual for the selected IAMF object slot."""
    positions_path: Optional[Path] = None
    """Per-temporal-unit azimuth/elevation/distance of the selected IAMF object slot."""
    capture_kind: str = "recording"
    """"recording" (IAMF studio render) or "calibration" (multi-node raw training capture)."""
    node_channel_map: dict[str, list[str]] = field(default_factory=dict)
    """Calibration only: node_id → ordered sensor ids captured for that node."""
    calibration_manifest_path: Optional[Path] = None
    """Calibration only: path to the manifest.json produced by CalibrationPipeline."""
    # --- object recording contract (C1); persisted by Storage.upsert_capture_session.
    # The record is the single source of truth: set these on the record and upsert
    # (a separate column UPDATE would be overwritten by the next upsert).
    raw_store_path: Optional[Path] = None
    """Root of this session's raw write-through store (<object_recording_raw_root_dir>/<session_id>)."""
    render_status: dict[str, str] = field(default_factory=dict)
    """Export format -> ``object_render.types.RenderStatus`` value ("raw" = write-through store state)."""
    manifest_path: Optional[Path] = None
    """Session manifest JSON (sources, covariance tiers, dropped nulls, artifacts)."""
    object_count: Optional[int] = None
    render_backend: Optional[str] = None
    """``object_render_backend`` value the session was rendered with."""
    render_errors: dict[str, str] = field(default_factory=dict)
    """Export format (or "pipeline") -> error text of a failed render step."""
    stop_reason: Optional[str] = None
    """``object_render.types.CaptureStopReason`` value."""
    # --- write-through runtime state (R10); not persisted yet.
    max_duration_seconds: Optional[float] = None
    """Effective cap the auto-stop enforces."""
    render_audio_source: Optional[str] = None
    """``CaptureRenderAudioSource`` value chosen at stop (capture_buffer | raw_store)."""
    raw_store_writer: Optional[RawRecordingStoreWriter] = field(default=None, repr=False)
    raw_store_status: Optional["RawStoreWriteStatus"] = field(default=None, repr=False)
    """Final writer status (per-node counters, drops) after close."""


@dataclass
class CaptureStartRequest:
    stream_key: str
    work_dir: Path
    """Directory where intermediate and final files will be written."""
    sidecar_url: Optional[str] = None
    """Must be None: range-lease capture against the Rust sidecar is refused."""
    multi_sensor_buffer: Optional["MultiSensorBuffer"] = None
    """Live multi-sensor buffer that mirrors session audio."""
    channel_sensor_ids: list[str] = field(default_factory=list)
    """Ordered sensor IDs for the 4-channel array."""
    max_duration_s: float = 300.0
    """Session cap (routes resolve it from object_recording_max_duration_seconds); auto-stop enforces it."""
    video_source: Optional[str] = None
    libcamera_mode: bool = False
    deployment_profile: str = "auto"
    record_video: bool = True
    """When False, skip ffmpeg video capture entirely (audio-only recording)."""
    include_iamf: bool = True
    """When False, skip IAMF encoding step in the post-processing pipeline."""
    capture_kind: str = "recording"
    """"recording" | "calibration". Calibration mirrors every node in node_channel_map."""
    node_channel_map: dict[str, list[str]] = field(default_factory=dict)
    """Calibration: node_id → ordered sensor ids (buffer mirrors the union). Recording: optional
    per-node raw-store layout; empty means the primary stream is one node."""


PostProcessCallback = Callable[[CaptureSessionRecord], Coroutine[Any, Any, None]]
SessionUpdateCallback = Callable[[CaptureSessionRecord], Coroutine[Any, Any, None]]
ObjectRecordingConfigProvider = Callable[[], "ObjectRecordingConfig"]


class CaptureSessionManager:
    """Manages a set of concurrent capture sessions."""

    def __init__(
        self,
        *,
        write_through_config: CaptureWriteThroughConfig | None = None,
        object_recording_config_provider: ObjectRecordingConfigProvider | None = None,
        raw_store_writer_factory: RawStoreWriterFactory = RawRecordingStoreWriter,
        monotonic_clock: Callable[[], float] = time.monotonic,
        wall_clock_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        self._sessions: dict[str, CaptureSessionRecord] = {}
        self._captures: dict[str, Any] = {}  # session_id → VideoCapture
        self._auto_stop_tasks: dict[str, asyncio.Task[None]] = {}
        self._post_process_tasks: set[asyncio.Task[None]] = set()
        self._post_process_callback: Optional[PostProcessCallback] = None
        self._session_update_callback: Optional[SessionUpdateCallback] = None
        self._python_buffers: dict[str, "MultiSensorBuffer"] = {}  # session_id → buffer
        self._final_track_settle_seconds = 0.0
        self._write_through_config = write_through_config or CaptureWriteThroughConfig()
        # None = no write-through (the in-memory bound then caps sessions).
        self._object_recording_config_provider = object_recording_config_provider
        self._raw_store_writer_factory = raw_store_writer_factory
        self._monotonic_clock = monotonic_clock
        self._wall_clock_ns = wall_clock_ns

    def set_post_process_callback(self, cb: PostProcessCallback) -> None:
        self._post_process_callback = cb

    def set_session_update_callback(self, cb: SessionUpdateCallback) -> None:
        self._session_update_callback = cb

    def set_object_recording_config_provider(self, provider: ObjectRecordingConfigProvider) -> None:
        """Read per session start (cap + write-through keys are PATCHable)."""
        self._object_recording_config_provider = provider

    def set_final_track_settle_seconds(self, seconds: float) -> None:
        """Delay rendering so classifier/tracker windows can publish final updates."""
        self._final_track_settle_seconds = max(0.0, float(seconds))

    async def start(self, request: CaptureStartRequest) -> CaptureSessionRecord:
        """Create a new session, start capture mirroring + raw write-through, and start video capture."""
        from minimappr.core.video_capture import VideoCapture, VideoCaptureConfig

        self._forget_expired_finished_sessions()
        session_id = str(uuid.uuid4())
        work_dir = request.work_dir / session_id
        work_dir.mkdir(parents=True, exist_ok=True)

        is_calibration = request.capture_kind == "calibration"
        channel_sensor_ids = list(request.channel_sensor_ids)
        mirrored_sensor_ids = list(channel_sensor_ids)
        if is_calibration:
            # Calibration captures raw multichannel audio from every node in
            # node_channel_map through a single session buffer; video and IAMF
            # rendering never apply.
            channel_sensor_ids = [
                sensor_id for sensor_ids in request.node_channel_map.values() for sensor_id in sensor_ids
            ]
            mirrored_sensor_ids = list(channel_sensor_ids)
            request.record_video = False
            request.include_iamf = False
        else:
            for sensor_ids in request.node_channel_map.values():
                mirrored_sensor_ids.extend(s for s in sensor_ids if s not in mirrored_sensor_ids)

        recording_config = self._current_object_recording_config()
        max_duration_seconds = float(request.max_duration_s)
        if recording_config is not None and not is_calibration:
            max_duration_seconds = min(max_duration_seconds, recording_config.max_duration_seconds)

        now_ns = self._wall_clock_ns()
        record = CaptureSessionRecord(
            session_id=session_id,
            state=CaptureState.PENDING,
            stream_key=request.stream_key,
            range_lease_id=None,
            start_time_ns=None,
            end_time_ns=None,
            first_frame_pts_ns=None,
            work_dir=work_dir,
            video_path=None,
            ambix_path=None,
            iamf_path=None,
            youtube_path=None,
            error=None,
            created_ns=now_ns,
            include_iamf=request.include_iamf,
            include_video=request.record_video,
            capture_kind=request.capture_kind,
            node_channel_map={k: list(v) for k, v in request.node_channel_map.items()},
            max_duration_seconds=max_duration_seconds,
        )
        self._sessions[session_id] = record

        if request.sidecar_url is not None:
            return self._fail_start(record, RANGE_LEASE_CAPTURE_UNSUPPORTED)
        if request.multi_sensor_buffer is None:
            return self._fail_start(record, "capture requires multi_sensor_buffer (combined process role)")

        try:
            self._start_raw_write_through(record, request, recording_config, channel_sensor_ids)
        except CaptureWriteThroughStartError as exc:
            await abandon_session_raw_store(record, timeout_seconds=self._close_timeout_seconds)
            return self._fail_start(record, str(exc))

        # Mirror frame-sized chunks into a bounded session-local buffer so the
        # live rolling buffer can continue pruning normally.
        in_memory_bound_seconds = min(
            max_duration_seconds, self._write_through_config.in_memory_capture_bound_seconds
        )
        record.capture_audio_buffer = await request.multi_sensor_buffer.start_capture(
            session_id,
            mirrored_sensor_ids,
            max_duration_seconds=in_memory_bound_seconds,
        )
        # No await between registration and attach: no frame can slip past the writer.
        if record.raw_store_writer is not None:
            record.capture_audio_buffer.attach_raw_store_writer(record.raw_store_writer)
        self._python_buffers[session_id] = request.multi_sensor_buffer
        record.start_time_ns = now_ns
        record.use_python_ingest = True
        record.channel_sensor_ids = channel_sensor_ids
        logger.info(
            "session %s started: stream=%s channels=%s cap=%.1fs raw_store=%s",
            session_id,
            record.stream_key,
            record.channel_sensor_ids,
            max_duration_seconds,
            record.raw_store_path,
        )

        if request.record_video:
            video_path = work_dir / "output_raw.mp4"
            cap = VideoCapture(
                VideoCaptureConfig(
                    output_path=video_path,
                    video_source=request.video_source,
                    libcamera_mode=request.libcamera_mode,
                )
            )
            try:
                await cap.start()
            except Exception as exc:
                self._python_buffers.pop(session_id, None)
                await request.multi_sensor_buffer.stop_capture(session_id)
                record.capture_audio_buffer = None
                await abandon_session_raw_store(record, timeout_seconds=self._close_timeout_seconds)
                return self._fail_start(record, f"video capture start failed: {exc}")
            record.video_path = video_path
            self._captures[session_id] = cap
        else:
            logger.info("session %s: video capture disabled (record_video=False)", session_id)

        record.state = CaptureState.RECORDING
        self._auto_stop_tasks[session_id] = asyncio.create_task(
            self._auto_stop_at_duration_cap(session_id, max_duration_seconds),
            name=f"capture_auto_stop_{session_id[:8]}",
        )
        return record

    async def stop(
        self,
        session_id: str,
        sidecar_url: str = "",
        *,
        stop_reason: CaptureStopReason = CaptureStopReason.OPERATOR,
    ) -> CaptureSessionRecord:
        """Stop recording and enqueue background post-processing.

        ``sidecar_url`` is accepted for route compatibility and unused (no range leases).
        """
        del sidecar_url
        record = self._sessions.get(session_id)
        if record is None:
            raise KeyError(f"session {session_id} not found")
        if record.state != CaptureState.RECORDING:
            raise ValueError(f"session {session_id} is not recording (state={record.state})")

        auto_stop_task = self._auto_stop_tasks.pop(session_id, None)
        if auto_stop_task is not None and auto_stop_task is not asyncio.current_task():
            auto_stop_task.cancel()

        cap = self._captures.pop(session_id, None)
        if cap is not None:
            try:
                result = await cap.stop()
                record.first_frame_pts_ns = result.first_frame_pts_ns
            except Exception as exc:
                logger.warning("session %s: video stop error: %s", session_id, exc)

        record.end_time_ns = self._wall_clock_ns()
        record.stop_reason = stop_reason.value
        record.state = (
            CaptureState.AWAITING_FINAL_TRACKS
            if self._final_track_settle_seconds > 0.0
            else CaptureState.PROCESSING
        )

        # Detach the mirror first: no frame reaches the writer after this, so
        # close() in post-processing sees a complete, quiescent queue.
        buf = self._python_buffers.pop(session_id, None)
        if buf is not None:
            await buf.stop_capture(session_id)

        post_process_task = asyncio.create_task(
            self._run_post_processing(session_id),
            name=f"capture_postprocess_{session_id[:8]}",
        )
        self._post_process_tasks.add(post_process_task)
        post_process_task.add_done_callback(self._post_process_tasks.discard)

        logger.info("session %s stopped (%s), queued for post-processing", session_id, stop_reason.value)
        return record

    def get(self, session_id: str) -> Optional[CaptureSessionRecord]:
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[CaptureSessionRecord]:
        self._forget_expired_finished_sessions()
        return list(self._sessions.values())

    # ── private ────────────────────────────────────────────────────────────────

    @property
    def _close_timeout_seconds(self) -> float:
        return self._write_through_config.raw_store_close_timeout_seconds

    def _current_object_recording_config(self) -> ObjectRecordingConfig | None:
        if self._object_recording_config_provider is None:
            return None
        return self._object_recording_config_provider()

    def _fail_start(self, record: CaptureSessionRecord, error: str) -> CaptureSessionRecord:
        record.state = CaptureState.FAILED
        record.error = error
        record.stop_reason = CaptureStopReason.ERROR.value
        logger.error("session %s: %s", record.session_id, error)
        return record

    def _start_raw_write_through(
        self,
        record: CaptureSessionRecord,
        request: CaptureStartRequest,
        recording_config: ObjectRecordingConfig | None,
        channel_sensor_ids: list[str],
    ) -> None:
        """Start the writer when write-through applies; raise when the session would truncate."""
        cap_seconds = record.max_duration_seconds or 0.0
        if not write_through_applies(record.capture_kind, recording_config):
            check_session_fits_without_raw_store(
                max_duration_seconds=cap_seconds,
                write_through_config=self._write_through_config,
                reason="raw write-through does not apply to this session",
            )
            return
        assert recording_config is not None  # write_through_applies checked it
        node_channel_map = raw_store_node_channel_map(
            stream_key=request.stream_key,
            channel_sensor_ids=channel_sensor_ids,
            node_channel_map=request.node_channel_map,
        )
        try:
            start_session_raw_store(
                record,
                config=recording_config,
                node_channel_map=node_channel_map,
                writer_factory=self._raw_store_writer_factory,
            )
        except Exception as exc:  # noqa: BLE001 - recorded on the session; long sessions refuse to start
            error = f"raw store start failed: {type(exc).__name__}: {exc}"
            mark_raw_store_unavailable(record, error)
            logger.error("session %s: %s", record.session_id, error)
            check_session_fits_without_raw_store(
                max_duration_seconds=cap_seconds, write_through_config=self._write_through_config, reason=error
            )

    async def _auto_stop_at_duration_cap(self, session_id: str, max_duration_seconds: float) -> None:
        started = self._monotonic_clock()
        poll_seconds = self._write_through_config.auto_stop_poll_interval_seconds
        while self._monotonic_clock() - started < max_duration_seconds:
            await asyncio.sleep(poll_seconds)
        record = self._sessions.get(session_id)
        if record is None or record.state != CaptureState.RECORDING:
            return
        logger.info("session %s reached its %.1f s cap: auto-stop", session_id, max_duration_seconds)
        await self.stop(session_id, stop_reason=CaptureStopReason.MAX_DURATION)

    async def _run_post_processing(self, session_id: str) -> None:
        record = self._sessions[session_id]
        try:
            await close_session_raw_store(record, timeout_seconds=self._close_timeout_seconds)
            record.render_audio_source = choose_render_audio_source(record, record.capture_audio_buffer).value
            if (
                record.state == CaptureState.AWAITING_FINAL_TRACKS
                and self._final_track_settle_seconds > 0.0
            ):
                logger.info(
                    "session %s awaiting final tracks for %.1fs",
                    session_id,
                    self._final_track_settle_seconds,
                )
                await asyncio.sleep(self._final_track_settle_seconds)
                record.state = CaptureState.PROCESSING
                if self._session_update_callback is not None:
                    await self._session_update_callback(record)
            if self._post_process_callback is not None:
                await self._post_process_callback(record)
            else:
                logger.warning(
                    "session %s: no post-process callback registered; "
                    "transitioning to COMPLETED without rendering",
                    session_id,
                )
            record.state = CaptureState.COMPLETED
        except Exception as exc:
            record.state = CaptureState.FAILED
            record.error = str(exc).strip() or exc.__class__.__name__
            record.render_errors["pipeline"] = record.error
            logger.error(
                "session %s post-processing failed (raw store kept for re-render: %s): %s",
                session_id,
                record.raw_store_path,
                record.error,
                exc_info=True,
            )
            await self._cleanup_on_failure(record)
        finally:
            self._python_buffers.pop(session_id, None)
            record.capture_audio_buffer = None
            if self._session_update_callback is not None:
                try:
                    await self._session_update_callback(record)
                except Exception as exc:
                    logger.warning("session %s final state persistence failed: %s", session_id, exc)

    async def _cleanup_on_failure(self, record: CaptureSessionRecord) -> None:
        """Remove large render intermediates; the raw store (outside work_dir) is kept."""
        patterns = ["bed_full.wav", "bed.wav", "object_*.wav", "ambix.wav", "recording_visual.mp4"]
        for pattern in patterns:
            for f in record.work_dir.glob(pattern):
                try:
                    f.unlink(missing_ok=True)
                    logger.info("cleanup: removed %s", f)
                except OSError as exc:
                    logger.warning("cleanup failed for %s: %s", f, exc)

    def _forget_expired_finished_sessions(self) -> None:
        """Bound the in-memory map: finished sessions past the memory retention live only in the DB."""
        retention_ns = int(self._write_through_config.finished_session_memory_retention_seconds * 1_000_000_000)
        cutoff_ns = self._wall_clock_ns() - retention_ns
        expired = [
            session_id
            for session_id, record in self._sessions.items()
            if record.state in TERMINAL_CAPTURE_STATES and (record.end_time_ns or record.created_ns) < cutoff_ns
        ]
        for session_id in expired:
            del self._sessions[session_id]
