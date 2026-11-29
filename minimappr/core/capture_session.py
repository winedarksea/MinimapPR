"""Capture Session Manager.

Coordinates the full recording lifecycle:
  PENDING → RECORDING → AWAITING_FINAL_TRACKS → PROCESSING → COMPLETED | FAILED

Responsibilities:
- Issues a StreamRangeLease to the Rust sidecar at session start.
- Spawns the ffmpeg video subprocess via VideoCapture.
- Sends periodic heartbeats to keep the Rust lease alive.
- On stop: enqueues background post-processing so the API returns immediately.
- On FAILED: actively sweeps the session working directory to remove large
  intermediate files to prevent disk exhaustion.

The `end_ns` hard cap is enforced by the Rust sidecar at lease creation time;
Python may not override it.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Coroutine, Optional

import httpx

if TYPE_CHECKING:
    from minimappr.core.audio_buffer import MultiSensorBuffer
    from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer
    from minimappr.recording_render.pipeline import IamfPipeline

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_S: float = 10.0
"""Send a heartbeat every 10 s.  Rust GCs leases after 30 s without one."""


class CaptureState(str, enum.Enum):
    PENDING = "pending"
    RECORDING = "recording"
    AWAITING_FINAL_TRACKS = "awaiting_final_tracks"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class CaptureSessionRecord:
    session_id: str
    state: CaptureState
    stream_key: str
    range_lease_id: Optional[str]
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
    """Export format -> ``object_render.types.RenderStatus`` value."""
    manifest_path: Optional[Path] = None
    """Session manifest JSON (sources, covariance tiers, dropped nulls, artifacts)."""
    object_count: Optional[int] = None
    render_backend: Optional[str] = None
    """``object_render_backend`` value the session was rendered with."""
    render_errors: dict[str, str] = field(default_factory=dict)
    """Export format (or "pipeline") -> error text of a failed render step."""
    stop_reason: Optional[str] = None
    """``object_render.types.CaptureStopReason`` value."""


@dataclass
class CaptureStartRequest:
    stream_key: str
    work_dir: Path
    """Directory where intermediate and final files will be written."""
    sidecar_url: Optional[str] = None
    """Base URL of the Rust ingest sidecar. None = Python ingest mode."""
    multi_sensor_buffer: Optional["MultiSensorBuffer"] = None
    """Live multi-sensor buffer that mirrors session audio when sidecar_url is None."""
    channel_sensor_ids: list[str] = field(default_factory=list)
    """Ordered sensor IDs for the 4-channel array (Python ingest mode)."""
    max_duration_s: float = 300.0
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
    """Calibration only: node_id → ordered sensor ids; the capture buffer mirrors the union."""


PostProcessCallback = Callable[
    [CaptureSessionRecord], Coroutine[Any, Any, None]
]
SessionUpdateCallback = Callable[
    [CaptureSessionRecord], Coroutine[Any, Any, None]
]


class CaptureSessionManager:
    """Manages a set of concurrent capture sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, CaptureSessionRecord] = {}
        self._captures: dict[str, Any] = {}  # session_id → VideoCapture
        self._heartbeat_tasks: dict[str, asyncio.Task[None]] = {}
        self._post_process_callback: Optional[PostProcessCallback] = None
        self._session_update_callback: Optional[SessionUpdateCallback] = None
        self._http: Optional[httpx.AsyncClient] = None
        self._python_buffers: dict[str, "MultiSensorBuffer"] = {}  # session_id → buffer
        self._final_track_settle_seconds = 0.0

    def set_post_process_callback(self, cb: PostProcessCallback) -> None:
        self._post_process_callback = cb

    def set_session_update_callback(self, cb: SessionUpdateCallback) -> None:
        self._session_update_callback = cb

    def set_final_track_settle_seconds(self, seconds: float) -> None:
        """Delay rendering so classifier/tracker windows can publish final updates."""
        self._final_track_settle_seconds = max(0.0, float(seconds))

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=10.0)
        return self._http

    async def start(self, request: CaptureStartRequest) -> CaptureSessionRecord:
        """Create a new session, start capture mirroring, and start video capture."""
        from minimappr.core.video_capture import VideoCapture, VideoCaptureConfig

        session_id = str(uuid.uuid4())
        work_dir = request.work_dir / session_id
        work_dir.mkdir(parents=True, exist_ok=True)

        is_calibration = request.capture_kind == "calibration"
        channel_sensor_ids = list(request.channel_sensor_ids)
        if is_calibration:
            # Calibration captures raw multichannel audio from every node in
            # node_channel_map through a single session buffer; video and IAMF
            # rendering never apply.
            channel_sensor_ids = [
                sensor_id
                for sensor_ids in request.node_channel_map.values()
                for sensor_id in sensor_ids
            ]
            request.record_video = False
            request.include_iamf = False

        now_ns = time.time_ns()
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
        )
        self._sessions[session_id] = record

        if request.sidecar_url is None:
            # Python ingest mode: mirror frame-sized chunks into a session-local
            # buffer so the live rolling buffer can continue pruning normally.
            if request.multi_sensor_buffer is None:
                record.state = CaptureState.FAILED
                record.error = "Python ingest mode requires multi_sensor_buffer"
                logger.error("session %s: %s", session_id, record.error)
                return record
            record.capture_audio_buffer = await request.multi_sensor_buffer.start_capture(
                session_id,
                channel_sensor_ids,
                max_duration_seconds=request.max_duration_s,
            )
            self._python_buffers[session_id] = request.multi_sensor_buffer
            record.start_time_ns = now_ns
            record.use_python_ingest = True
            record.channel_sensor_ids = channel_sensor_ids
            logger.info(
                "session %s started (python ingest): stream=%s channels=%s",
                session_id,
                record.stream_key,
                record.channel_sensor_ids,
            )
        else:
            # Rust sidecar mode: issue a StreamRangeLease.
            try:
                lease_resp = await self._create_range_lease(
                    request.sidecar_url,
                    request.stream_key,
                    now_ns,
                    max_duration_s=request.max_duration_s,
                )
                record.range_lease_id = lease_resp["lease_id"]
                record.start_time_ns = lease_resp["start_ns"]
            except Exception as exc:
                record.state = CaptureState.FAILED
                record.error = f"range lease creation failed: {exc}"
                logger.error("session %s: %s", session_id, record.error)
                return record

            # Begin heartbeat loop (Rust sidecar only).
            self._heartbeat_tasks[session_id] = asyncio.create_task(
                self._heartbeat_loop(session_id, request.sidecar_url),
                name=f"capture_heartbeat_{session_id[:8]}",
            )
            logger.info(
                "session %s started: lease=%s stream=%s",
                session_id,
                record.range_lease_id,
                record.stream_key,
            )

        # Start video capture (both modes), unless explicitly disabled.
        if request.record_video:
            video_path = work_dir / "output_raw.mp4"
            cap_cfg = VideoCaptureConfig(
                output_path=video_path,
                video_source=request.video_source,
                libcamera_mode=request.libcamera_mode,
            )
            cap = VideoCapture(cap_cfg)
            try:
                await cap.start()
            except Exception as exc:
                record.state = CaptureState.FAILED
                record.error = f"video capture start failed: {exc}"
                if request.sidecar_url is None and request.multi_sensor_buffer is not None:
                    self._python_buffers.pop(session_id, None)
                    await request.multi_sensor_buffer.stop_capture(session_id)
                    record.capture_audio_buffer = None
                sidecar = request.sidecar_url or ""
                await self._release_range_lease(sidecar, record)
                return record

            record.video_path = video_path
            self._captures[session_id] = cap
        else:
            logger.info("session %s: video capture disabled (record_video=False)", session_id)

        record.state = CaptureState.RECORDING

        return record

    async def stop(self, session_id: str, sidecar_url: str = "") -> CaptureSessionRecord:
        """Stop recording and enqueue background post-processing."""
        record = self._sessions.get(session_id)
        if record is None:
            raise KeyError(f"session {session_id} not found")
        if record.state != CaptureState.RECORDING:
            raise ValueError(f"session {session_id} is not recording (state={record.state})")

        # Cancel heartbeat task (Rust path only; Python mode never creates one).
        ht = self._heartbeat_tasks.pop(session_id, None)
        if ht is not None:
            ht.cancel()

        # Stop video capture.
        cap = self._captures.pop(session_id, None)
        if cap is not None:
            try:
                result = await cap.stop()
                record.first_frame_pts_ns = result.first_frame_pts_ns
            except Exception as exc:
                logger.warning("session %s: video stop error: %s", session_id, exc)

        record.end_time_ns = time.time_ns()
        record.state = (
            CaptureState.AWAITING_FINAL_TRACKS
            if self._final_track_settle_seconds > 0.0
            else CaptureState.PROCESSING
        )

        if record.use_python_ingest:
            buf = self._python_buffers.pop(session_id, None)
            if buf is not None:
                await buf.stop_capture(session_id)

        # Enqueue post-processing in the background.
        effective_sidecar_url = "" if record.use_python_ingest else sidecar_url
        asyncio.create_task(
            self._run_post_processing(session_id, effective_sidecar_url),
            name=f"capture_postprocess_{session_id[:8]}",
        )

        logger.info("session %s stopped, queued for post-processing", session_id)
        return record

    def get(self, session_id: str) -> Optional[CaptureSessionRecord]:
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[CaptureSessionRecord]:
        return list(self._sessions.values())

    # ── private ────────────────────────────────────────────────────────────────

    async def _heartbeat_loop(self, session_id: str, sidecar_url: str) -> None:
        record = self._sessions[session_id]
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL_S)
            if record.range_lease_id is None:
                break
            try:
                await self._client().post(
                    f"{sidecar_url}/api/v1/capture/range-lease"
                    f"/{record.range_lease_id}/heartbeat"
                )
            except Exception as exc:
                logger.warning(
                    "session %s: heartbeat failed: %s", session_id, exc
                )

    async def _run_post_processing(self, session_id: str, sidecar_url: str) -> None:
        record = self._sessions[session_id]
        try:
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
                record.state = CaptureState.COMPLETED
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
            logger.error(
                "session %s post-processing failed: %s",
                session_id,
                record.error,
                exc_info=True,
            )
            await self._cleanup_on_failure(record)
        finally:
            if record.use_python_ingest:
                self._python_buffers.pop(session_id, None)
                record.capture_audio_buffer = None
            else:
                await self._release_range_lease(sidecar_url, record)
            if self._session_update_callback is not None:
                try:
                    await self._session_update_callback(record)
                except Exception as exc:
                    logger.warning(
                        "session %s final state persistence failed: %s",
                        session_id,
                        exc,
                    )

    async def _cleanup_on_failure(self, record: CaptureSessionRecord) -> None:
        """Remove large intermediate files to prevent disk exhaustion."""
        import shutil

        patterns = ["bed_full.wav", "bed.wav", "object_*.wav", "ambix.wav", "recording_visual.mp4"]
        for pattern in patterns:
            for f in record.work_dir.glob(pattern):
                try:
                    f.unlink(missing_ok=True)
                    logger.info("cleanup: removed %s", f)
                except OSError as exc:
                    logger.warning("cleanup failed for %s: %s", f, exc)

    async def _create_range_lease(
        self,
        sidecar_url: str,
        stream_key: str,
        start_ns: int,
        max_duration_s: float,
    ) -> dict:
        requested_end_ns = start_ns + int(max_duration_s * 1_000_000_000)
        resp = await self._client().post(
            f"{sidecar_url}/api/v1/capture/range-lease",
            json={
                "owner": "python-capture-session",
                "stream_key": stream_key,
                "start_ns": start_ns,
                "requested_end_ns": requested_end_ns,
            },
        )
        resp.raise_for_status()
        return resp.json()

    async def _release_range_lease(
        self, sidecar_url: str, record: CaptureSessionRecord
    ) -> None:
        if record.range_lease_id is None:
            return
        try:
            await self._client().delete(
                f"{sidecar_url}/api/v1/capture/range-lease/{record.range_lease_id}"
            )
        except Exception as exc:
            logger.warning(
                "session %s: lease release failed (not critical): %s",
                record.session_id,
                exc,
            )
        finally:
            record.range_lease_id = None
