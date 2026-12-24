"""Frozen contracts between the offline extractor, the renderers and the session.

Spatial convention (one module owns the maths: ``spatial_audio/ambisonic_convention.py``,
R2): AmbiX, ACN channel order with SN3D normalisation; listener frame +X front,
+Y left, +Z up. Azimuth is measured from +X towards +Y (counter-clockwise seen
from above, so +90 deg is hard left), elevation from the XY plane towards +Z.
The node-local frame is the same right-handed convention attached to the tetra
body; site ENU positions are rotated into it with ``world_to_node_local``
(``core/cross_node_beamform.py``).

Time is always packet-derived audio time in integer nanoseconds (never server
receive time). Sample arrays are float32 in [-1, 1].

No silent fallbacks: every stem carries the covariance tier the extractor
actually used and every interferer it could not null, and the session manifest
reports both (``ExtractionReport``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from minimappr.core.object_recording_config import ObjectRecordingConfig


class RenderStatus(StrEnum):
    """Per-format state stored in ``capture_sessions.render_status_json``."""

    PENDING = "pending"
    RENDERING = "rendering"
    COMPLETED = "completed"
    FAILED = "failed"
    # Format not in ``object_recording_export_formats`` for this session.
    SKIPPED = "skipped"


class CaptureStopReason(StrEnum):
    """Why a recording stopped (``capture_sessions.stop_reason``)."""

    OPERATOR = "operator"
    MAX_DURATION = "max_duration"
    ERROR = "error"
    # Found stuck recording/rendering with no live capture manager (raw store orphan sweep).
    STALE = "stale"


class TrajectoryOrigin(StrEnum):
    # Offline ``localize_onset_clusters`` re-run over the retained recording (M7).
    OFFLINE_ONSET_LOCALIZER = "offline_onset_localizer"
    # Live tracker solves persisted by the trajectory recorder (M8, C2 tables).
    LIVE_TRACK = "live_track"


class CovarianceTier(StrEnum):
    """Which noise covariance the LCMV weights were built from (per stem)."""

    # Averaged over frames where the target is silent (the intended path).
    TARGET_SILENT_FRAMES = "target_silent_frames"
    # Same frames, leak-robust (higher) diagonal loading.
    TARGET_SILENT_FRAMES_LEAK_ROBUST = "target_silent_frames_leak_robust"
    # Too few target-silent frames: spatially white noise model (delay-and-sum-like
    # target response plus explicit nulls). Reported, never silent.
    SPATIALLY_WHITE = "spatially_white"


class DroppedNullReason(StrEnum):
    # More concurrently active interferers than ``object_extraction_max_nulls``.
    NULL_BUDGET_EXCEEDED = "null_budget_exceeded"
    # Interferer steering too close to the target (constraint matrix ill-conditioned).
    TOO_CLOSE_TO_TARGET = "too_close_to_target"


@dataclass(frozen=True, slots=True)
class SourceDirectionSample:
    """One direction of a source at ``time_ns`` in both frames.

    ``distance_observed`` is False when the distance is the configured nominal
    distance (a single tetra observes bearing only); renderers must not treat
    it as a measured range (ADM writes polar distance 1.0 regardless).
    """

    time_ns: int
    node_local_azimuth_deg: float
    node_local_elevation_deg: float
    node_local_distance_m: float
    listener_azimuth_deg: float
    listener_elevation_deg: float
    listener_distance_m: float
    distance_observed: bool


@dataclass(frozen=True, slots=True)
class ActivityInterval:
    """Half-open ``[start_ns, end_ns)`` span in which a source is active."""

    start_ns: int
    end_ns: int

    def __post_init__(self) -> None:
        if self.end_ns < self.start_ns:
            raise ValueError("ActivityInterval end_ns must be >= start_ns")

    def overlaps(self, start_ns: int, end_ns: int) -> bool:
        return self.start_ns < end_ns and start_ns < self.end_ns


@dataclass(frozen=True, slots=True)
class SourceTrajectory:
    source_id: str
    # Live track the source was linked to, None for offline-only sources.
    track_id: str | None
    # Node whose local frame ``SourceDirectionSample.node_local_*`` refers to.
    node_id: str
    origin: TrajectoryOrigin
    samples: tuple[SourceDirectionSample, ...]
    activity_intervals: tuple[ActivityInterval, ...]
    label: str | None = None
    label_category: str | None = None


@dataclass(frozen=True, slots=True)
class DroppedNull:
    interferer_source_id: str
    reason: DroppedNullReason
    # Angle between target and interferer steering directions when dropped.
    angular_separation_deg: float
    # Frames (of the target's active frames) during which this null was missing.
    affected_frame_count: int


@dataclass(frozen=True, slots=True, eq=False)
class ExtractedStem:
    """Mono estimate of one source, distortionless towards it.

    ``samples`` start at ``start_time_ns`` (capture-rate sample clock of the
    extracting node); silence outside activity intervals after fades.
    """

    source_id: str
    track_id: str | None
    node_id: str
    samples: NDArray[np.float32]
    sample_rate_hz: int
    start_time_ns: int
    covariance_tier: CovarianceTier
    nulled_source_ids: tuple[str, ...]
    dropped_nulls: tuple[DroppedNull, ...]
    # Human-readable notes on gain decisions (post-filter floor hits, clipping
    # guards); persisted verbatim into the manifest.
    gain_notes: tuple[str, ...] = ()
    # See ``StemExtractionSummary``.
    every_output_frame_nulled_source_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StemExtractionSummary:
    """Manifest row for one stem (no audio).

    ``nulled_source_ids`` lists sources nulled in at least one frame.
    ``every_output_frame_nulled_source_ids`` lists those whose null held in every
    frame that contributes to the stem's samples. Its default means "not shown to
    be nulled": an extractor that does not report it (the Rust sidecar) claims nothing.
    """

    source_id: str
    covariance_tier: CovarianceTier
    target_silent_frame_count: int
    target_active_frame_count: int
    diagonal_loading_trace_relative: float
    nulled_source_ids: tuple[str, ...]
    dropped_nulls: tuple[DroppedNull, ...]
    gain_notes: tuple[str, ...] = ()
    every_output_frame_nulled_source_ids: tuple[str, ...] = ()
    # Frames the every-frame check covered; 0 = the stem is silent, None = not reported.
    contributing_output_frame_count: int | None = None


@dataclass(frozen=True, slots=True)
class ExtractionReport:
    """What one node's extraction did; serialised into the session manifest."""

    node_id: str
    sample_rate_hz: int
    stft_size: int
    stft_hop: int
    stems: tuple[StemExtractionSummary, ...]
    # True when the residual bed was computed in the microphone domain
    # (x_res = x - sum d_k s_k) before A-to-B, so bed + objects reproduce x.
    residual_bed_mic_domain: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class ExtractionResult:
    stems: tuple[ExtractedStem, ...]
    # Microphone-domain residual, shape (channels, samples), same clock as stems.
    residual_microphone_signals: NDArray[np.float32]
    report: ExtractionReport


@dataclass(frozen=True, slots=True)
class RecordingRenderRequest:
    session_id: str
    # Listener node: its frame is the listener frame of every output.
    listener_node_id: str
    node_ids: tuple[str, ...]
    start_time_ns: int
    end_time_ns: int
    # Raw write-through store of the session (``recording_store``, R6).
    raw_store_path: Path
    work_dir: Path
    export_formats: tuple[str, ...]
    render_backend: str
    config: ObjectRecordingConfig
    # Set when re-rendering an already rendered session from stored raw audio.
    is_rerender: bool = False


@dataclass(frozen=True, slots=True)
class RenderedArtifact:
    export_format: str
    status: RenderStatus
    path: Path | None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class RecordingRenderResult:
    """One export failing leaves the others: each format has its own status."""

    session_id: str
    render_backend: str
    object_count: int
    artifacts: tuple[RenderedArtifact, ...]
    manifest_path: Path | None
    extraction_reports: tuple[ExtractionReport, ...] = ()
    trajectories: tuple[SourceTrajectory, ...] = ()
    errors: dict[str, str] = field(default_factory=dict)

    def render_status_by_format(self) -> dict[str, str]:
        return {artifact.export_format: artifact.status.value for artifact in self.artifacts}


class MultiSourceExtractor(Protocol):
    """R4 implements: LCMV per source over one node's capture (offline, off the event loop)."""

    def extract(
        self,
        *,
        node_id: str,
        microphone_signals: NDArray[np.float32],
        sample_rate_hz: int,
        start_time_ns: int,
        microphone_positions_node_local_m: NDArray[np.float64],
        trajectories: tuple[SourceTrajectory, ...],
    ) -> ExtractionResult: ...


class RecordingRenderer(Protocol):
    """R8/R13 implement (``object_render_backend`` selects): request -> artifacts."""

    render_backend: str

    def render(self, request: RecordingRenderRequest) -> RecordingRenderResult: ...
