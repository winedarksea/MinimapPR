"""Capture session state, record and start request (shared by the manager, routes, rows and renders).

The record is the single source of truth for a session: C1 columns are set on
it and persisted by ``Storage.upsert_capture_session``.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from minimappr.core.audio_buffer import MultiSensorBuffer
    from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer
    from minimappr.recording_store import RawRecordingStoreWriter, RawStoreWriteStatus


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
    raw_store_writer: Optional["RawRecordingStoreWriter"] = field(default=None, repr=False)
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
