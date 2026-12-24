"""Offline recording render orchestrator (``IamfPipeline``).

Executes the "studio render" background job for a completed capture session,
and re-renders a finished session from its raw store
(``POST /api/v1/recordings/{id}/rerender``, registered in ``runtime_bootstrap``):

  1. Audio      - the recording (listener) node's window from the source chosen
                  at stop: the in-memory mirror, or the R6 raw store streamed
                  into a scratch memmap (always the raw store for re-render).
                  Other raw-store nodes are loaded for the multi-node stems.
  2. Geometry   - registered capsule offsets + site pose per node.
  3. Sources    - listener-node trajectories from the ``SourceTrajectoryProvider``
                  (default: the trajectory policy, offline onset localizer first;
                  ``recording_trajectory_sources``). The provider used is recorded.
  4-6. Objects, exports, manifest - ``object_recording_session_render``: LCMV
                  stems + residual bed, nearest-node stems, ADM BWF / third-order
                  AmbiX / IAMF (+MP4) / stems / trajectories / raw reference,
                  each export isolated, then the R12 session manifest.
  7. Session    - per-format status/errors, manifest path and object count on
                  the record (the capture manager persists it), legacy
                  ``large_artifacts`` row.

Exports live in ``<work_dir>/object_exports`` (re-render: in its own
``rerender_*`` work dir), so the session's retention (work dir + raw store)
covers every file. Render scratch (memmaps) is removed when the render ends.
``include_iamf=False`` keeps the legacy first-order ambisonics-only output.

Raw real-time audio never lands on disk on the live path; only this recording
render writes capture audio.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import numpy as np
from numpy.typing import NDArray

from minimappr.config import OnsetSrpClusteringConfig, Settings
from minimappr.core.capture_session import CaptureSessionRecord
from minimappr.core.capture_write_through import CaptureRenderAudioSource
from minimappr.core.object_recording_config import EXPORT_FORMAT_RAW, ObjectRecordingConfig
from minimappr.object_render.types import RecordingRenderRequest, RecordingRenderResult, RenderStatus
from minimappr.recording_render.ambisonic_bed import _encode_ambisonic_bed
from minimappr.recording_render.ambix_review_mux import _ambix_aac_mux
from minimappr.recording_render.artifacts import (
    apply_render_result_to_session_record,
    promote_ambisonics_only_artifacts,
    register_session_artifact,
)
from minimappr.recording_render.audio_extraction import (
    RENDER_SCRATCH_DIRECTORY_NAME,
    extract_capture_audio,
    load_session_listener_audio,
)
from minimappr.recording_render.multi_node_object_render import RenderNodeInputs
from minimappr.recording_render.object_recording_exports import IAMF_MP4_EXTRA_KEY
from minimappr.recording_render.object_recording_session_render import (
    DEFAULT_OBJECT_RECORDING_RENDER_SETTINGS,
    ObjectRecordingRenderOutcome,
    ObjectRecordingRenderSettings,
    render_object_recording,
)
from minimappr.recording_render.raw_store_audio_source import (
    read_node_audio_from_raw_store,
    resolve_raw_store_node_id,
)
from minimappr.recording_render.recording_trajectory_sources import (
    RecordingTrajectorySourcePolicy,
    build_recording_trajectory_provider,
)
from minimappr.recording_render.render_types import OUTPUT_RATE_HZ
from minimappr.recording_render.sample_conform import _normalize_channels_for_encode, _resample
from minimappr.recording_render.session_manifest import SessionManifest, load_session_manifest
from minimappr.recording_render.session_render_inputs import (
    listener_trajectories,
    load_other_raw_store_nodes,
    render_node_inputs,
    site_points_for_tracks,
)
from minimappr.recording_render.sidecar_render_client import SidecarRenderClientMixin
from minimappr.recording_render.trajectories import SourceTrajectoryProvider
from minimappr.recording_render.wav_io import _write_wav

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("data/artifacts")
OBJECT_EXPORTS_DIRECTORY_NAME = "object_exports"


class ObjectRecordingNothingRenderedError(RuntimeError):
    """Every requested export failed: the session cannot be called completed."""


class IamfPipeline(SidecarRenderClientMixin):
    """Runs the full studio render for one capture session (and re-renders from raw audio)."""

    def __init__(
        self,
        sidecar_url: Optional[str],
        db_storage: "Any",  # minimappr.storage.db.Storage
        *,
        multi_sensor_buffer: Optional[Any] = None,  # minimappr.core.audio_buffer.MultiSensorBuffer
        executor: Optional[asyncio.AbstractEventLoop] = None,
        artifact_dir: Optional[Path] = None,
        iamf_ambi_profile: str = "parametric_v2",
        object_recording_config: ObjectRecordingConfig | None = None,
        object_recording_config_provider: Callable[[], ObjectRecordingConfig] | None = None,
        trajectory_provider: SourceTrajectoryProvider | None = None,
        trajectory_policy: RecordingTrajectorySourcePolicy | None = None,
        onset_clustering_config: OnsetSrpClusteringConfig | None = None,
        render_settings: ObjectRecordingRenderSettings = DEFAULT_OBJECT_RECORDING_RENDER_SETTINGS,
    ) -> None:
        del executor  # accepted for construction compatibility; renders use worker threads
        self._sidecar_url = sidecar_url
        self._db = db_storage
        self._multi_sensor_buffer = multi_sensor_buffer
        self._artifact_dir = artifact_dir or ARTIFACTS_DIR
        self._http = httpx.AsyncClient(timeout=60.0) if sidecar_url else None
        # Profile of the ambisonics-only path (include_iamf=False). The object
        # path always A-to-B's the residual linearly so bed + objects stay additive.
        self._iamf_ambi_profile = iamf_ambi_profile
        # Unwired callers (tests, CLI) get the documented Settings defaults.
        # A provider (``Settings.object_recording_config``) re-reads the live config per
        # render so PATCHed extraction/export keys apply without a restart; a fixed
        # config is for tests and the CLI. The trajectory source is bound once below.
        has_config = object_recording_config is not None or object_recording_config_provider is not None
        defaults = None if has_config and onset_clustering_config is not None else Settings()
        if object_recording_config_provider is not None:
            self._object_recording_config_provider = object_recording_config_provider
        else:
            fixed_config = object_recording_config or defaults.object_recording_config()
            self._object_recording_config_provider = lambda: fixed_config
        # None = the configured ``object_recording_trajectory_source``.
        self._trajectory_provider = trajectory_provider or build_recording_trajectory_provider(
            trajectory_policy or self._object_recording_config_provider().trajectory_source,
            storage=db_storage,
            base_onset_clustering_config=onset_clustering_config or defaults.onset_srp_clustering_config(),
        )
        self._render_settings = render_settings

    @property
    def render_backend(self) -> str:
        """``object_render_backend`` the extractor runs on (``rust_sidecar`` raises if the sidecar is absent)."""
        return self._object_recording_config_provider().render_backend

    async def run(self, record: CaptureSessionRecord) -> ObjectRecordingRenderOutcome | None:
        """Render a stopped session; returns the outcome (None for the ambisonics-only path)."""
        work_dir = record.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        if record.start_time_ns is None or record.end_time_ns is None:
            raise ValueError(f"session {record.session_id} has no start/end time")
        # Audio-only captures have no video first-frame timestamp; the session start is then the origin.
        start_ns = record.first_frame_pts_ns or record.start_time_ns
        end_ns = record.end_time_ns
        scratch_dir = work_dir / RENDER_SCRATCH_DIRECTORY_NAME
        try:
            return await self._render_session(record, start_ns, end_ns, scratch_dir)
        finally:
            await asyncio.to_thread(_remove_render_scratch, scratch_dir)

    # The render bodies are separate methods so their locals, which hold the scratch
    # memmaps open, are gone when the caller deletes the files (Windows refuses otherwise).
    async def _render_session(
        self, record: CaptureSessionRecord, start_ns: int, end_ns: int, scratch_dir: Path
    ) -> ObjectRecordingRenderOutcome | None:
        work_dir = record.work_dir
        if not record.include_iamf:
            await self._run_ambisonics_only(record, start_ns, end_ns)
            return None
        config = self._object_recording_config_provider()
        audio, time_quality = await load_session_listener_audio(
            record, self._multi_sensor_buffer, start_ns, end_ns, scratch_dir=scratch_dir
        )
        listener = await render_node_inputs(self._db, audio, time_quality)
        other_nodes: list[RenderNodeInputs] = []
        if record.render_audio_source == CaptureRenderAudioSource.RAW_STORE.value and record.raw_store_path:
            other_nodes = await load_other_raw_store_nodes(
                self._db, record.raw_store_path, listener_raw_node_id=audio.node_id, node_ids=None,
                start_time_ns=start_ns, end_time_ns=end_ns, scratch_dir=scratch_dir,
            )
        request = RecordingRenderRequest(
            session_id=record.session_id,
            listener_node_id=listener.node_id,
            node_ids=(audio.node_id, *(node.audio.node_id for node in other_nodes)),
            start_time_ns=start_ns,
            end_time_ns=end_ns,
            raw_store_path=record.raw_store_path,
            work_dir=work_dir,
            export_formats=config.export_formats,
            render_backend=config.render_backend,
            config=config,
        )
        outcome = await self._render(request, listener, other_nodes, work_dir / OBJECT_EXPORTS_DIRECTORY_NAME)
        apply_render_result_to_session_record(record, outcome.result)
        _apply_legacy_artifact_paths(record, outcome)
        await register_session_artifact(self._db, record, {})
        _raise_if_nothing_rendered(outcome.result, config.export_formats)
        logger.info("[%s] object render complete (%d objects)", record.session_id[:8], outcome.result.object_count)
        return outcome

    async def rerender(self, request: RecordingRenderRequest) -> RecordingRenderResult:
        """Re-render handler (R12 seam): every node's audio from the session's raw store."""
        if request.raw_store_path is None:
            raise ValueError(f"session {request.session_id} has no raw store to re-render from")
        scratch_dir = request.work_dir / RENDER_SCRATCH_DIRECTORY_NAME
        try:
            return await self._rerender_from_raw_store(request, scratch_dir)
        finally:
            await asyncio.to_thread(_remove_render_scratch, scratch_dir)

    async def _rerender_from_raw_store(self, request: RecordingRenderRequest, scratch_dir: Path) -> RecordingRenderResult:
        listener_raw_node_id = resolve_raw_store_node_id(request.raw_store_path, request.listener_node_id)
        audio, time_quality = await asyncio.to_thread(
            read_node_audio_from_raw_store, request.raw_store_path, listener_raw_node_id,
            start_time_ns=request.start_time_ns, end_time_ns=request.end_time_ns, scratch_dir=scratch_dir,
        )
        listener = await render_node_inputs(self._db, audio, time_quality)
        other_nodes = await load_other_raw_store_nodes(
            self._db, request.raw_store_path, listener_raw_node_id=listener_raw_node_id,
            node_ids=tuple(request.node_ids), start_time_ns=request.start_time_ns,
            end_time_ns=request.end_time_ns, scratch_dir=scratch_dir,
        )
        previous_manifest, previous_dir = await self._previous_manifest(request.session_id)
        outcome = await self._render(
            request, listener, other_nodes, request.work_dir / OBJECT_EXPORTS_DIRECTORY_NAME,
            previous_manifest=previous_manifest, previous_manifest_dir=previous_dir,
        )
        return outcome.result

    def render(self, request: RecordingRenderRequest) -> RecordingRenderResult:
        """C1 ``RecordingRenderer`` (blocking): for callers without an event loop, e.g. a CLI.

        Runs its own loop, so the storage passed at construction must not be bound to
        another loop (use None or a storage opened by that caller's loop).
        """
        return asyncio.run(self.rerender(request))

    async def _render(self, request, listener, other_nodes, exports_dir, **previous) -> ObjectRecordingRenderOutcome:
        trajectory_result = await listener_trajectories(
            self._trajectory_provider, listener, start_time_ns=request.start_time_ns,
            end_time_ns=request.end_time_ns, config=request.config,
        )
        for note in trajectory_result.notes:
            logger.info("[%s] trajectories: %s", request.session_id[:8], note)
        site_points_by_track_id = await site_points_for_tracks(
            self._db, trajectory_result.trajectories,
            start_time_ns=request.start_time_ns, end_time_ns=request.end_time_ns,
        )
        return await render_object_recording(
            request, listener=listener, other_nodes=other_nodes, trajectory_result=trajectory_result,
            exports_dir=exports_dir, scratch_dir=request.work_dir / RENDER_SCRATCH_DIRECTORY_NAME,
            settings=self._render_settings, sidecar_url=self._sidecar_url,
            site_points_by_track_id=site_points_by_track_id, **previous,
        )

    async def _previous_manifest(self, session_id: str) -> tuple[SessionManifest | None, Path | None]:
        row = await self._db.get_capture_session(session_id) if self._db is not None else None
        manifest_path = Path(row["manifest_path"]) if row and row.get("manifest_path") else None
        if manifest_path is None or not manifest_path.is_file():
            return None, None
        try:
            return await asyncio.to_thread(load_session_manifest, manifest_path), manifest_path.parent
        except (OSError, ValueError) as exc:
            logger.warning("session %s: previous manifest unreadable (%s); formats not re-rendered are dropped", session_id, exc)
            return None, None

    async def _run_ambisonics_only(self, record: CaptureSessionRecord, start_ns: int, end_ns: int) -> None:
        """IAMF disabled: write the first-order AmbiX bed (+ optional AAC review MP4) only."""
        raw_channels, capture_rate_hz, sync_diag = await self._extract_audio(record, start_ns, end_ns)
        bed_full = await self._encode_ambisonic_bed(raw_channels, capture_rate_hz, record.work_dir)
        work_dir = record.work_dir
        loop = asyncio.get_running_loop()
        logger.info("[%s] IAMF disabled; writing ambisonics-only output", record.session_id[:8])
        if capture_rate_hz != OUTPUT_RATE_HZ:
            bed_full = await loop.run_in_executor(None, _resample, bed_full, capture_rate_hz, OUTPUT_RATE_HZ)
        bed_full = _normalize_channels_for_encode(bed_full)
        ambix_path = work_dir / "ambix.wav"
        await asyncio.to_thread(_write_wav, ambix_path, bed_full, OUTPUT_RATE_HZ)
        if record.video_path and record.video_path.exists():
            youtube_path = work_dir / "youtube_export.mp4"
            await _ambix_aac_mux(record.video_path, ambix_path, youtube_path, offset_s=0.0)
            record.youtube_path = youtube_path
        promote_ambisonics_only_artifacts(record, self._artifact_dir, ambix_path)
        await register_session_artifact(self._db, record, sync_diag)

    async def _extract_audio(
        self, record: CaptureSessionRecord, start_ns: int, end_ns: int
    ) -> tuple[NDArray[np.float32], int, dict]:
        return await extract_capture_audio(record, self._multi_sensor_buffer, start_ns, end_ns)

    async def _encode_ambisonic_bed(
        self, raw_channels: NDArray[np.float32], capture_rate_hz: int, work_dir: Path
    ) -> NDArray[np.float32]:
        """Ambisonics-only bed: Rust sidecar profile render when configured, else Python."""
        if self._http is not None:
            try:
                return await self._encode_ambisonic_bed_rust(raw_channels, capture_rate_hz, work_dir)
            except (httpx.HTTPError, KeyError, ValueError, OSError) as exc:
                logger.warning(
                    "ambisonics rust render failed; using the Python encoder: %s", str(exc) or exc.__class__.__name__
                )
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, _encode_ambisonic_bed, raw_channels, capture_rate_hz, self._iamf_ambi_profile
        )


def _apply_legacy_artifact_paths(record: CaptureSessionRecord, outcome: ObjectRecordingRenderOutcome) -> None:
    """Legacy columns (UI ready flags, ``large_artifacts``) point at the object exports."""
    completed = {
        artifact.export_format: artifact.path
        for artifact in outcome.result.artifacts
        if artifact.status is RenderStatus.COMPLETED
    }
    record.iamf_path = completed.get("iamf")
    record.ambix_path = completed.get("ambix")
    record.youtube_path = outcome.exports.extra_paths.get(IAMF_MP4_EXTRA_KEY)
    record.object_path = None
    record.positions_path = None


def _raise_if_nothing_rendered(result: RecordingRenderResult, export_formats: tuple[str, ...]) -> None:
    rendered = [a for a in result.artifacts if a.export_format in export_formats and a.export_format != EXPORT_FORMAT_RAW]
    if rendered and all(a.status is RenderStatus.FAILED for a in rendered):
        raise ObjectRecordingNothingRenderedError(
            "every export failed: " + "; ".join(f"{a.export_format}: {a.error}" for a in rendered)
        )


def _remove_render_scratch(scratch_dir: Path) -> None:
    """Delete the GB-sized scratch memmaps; say so when some are still there."""
    shutil.rmtree(scratch_dir, ignore_errors=True)
    if scratch_dir.exists():
        logger.warning("render scratch %s could not be fully removed", scratch_dir)
