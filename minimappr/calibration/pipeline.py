"""Calibration capture post-processing pipeline.

Runs after a `capture_kind == "calibration"` session stops:

  1. Extract  — per node in node_channel_map, render that node's sensor
                channels from the session capture buffer and write a
                multichannel PCM16 WAV (channel i == channel_sensor_ids[i])
                plus its per-frame packet timing table
                (calibration/frame_timing.py).
  2. Manifest — node geometry (geo + local ENU + sensor offsets + orientation,
                position_source / position_std_m as the live solve used them),
                what the node reported about itself and the filters already in
                its audio (calibration/node_report_record.py), site
                origin/coordinate mode, environment snapshot, per-node sync
                diagnostics.
  3. Detections — system outputs recorded live during the window (reference
                only; never replayed as inputs).
  4. Register — promote the work dir to data/artifacts/{session_id}_calibration
                and insert a large_artifacts row.

Raw-audio disk contract (see minimappr/recording_render/audio_extraction.py): the raw
real-time audio path must never land on disk. Like the IAMF record path,
this explicit-capture post-process is the sanctioned exception — audio is
written only for the operator-initiated calibration window.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
import wave
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Optional

import numpy as np

from minimappr.calibration.environment_record import (
    node_environment_manifest_fields,
    site_environment_manifest_fields,
)
from minimappr.calibration.frame_timing import frame_timing_bundle_path, frame_timing_table_from_capture
from minimappr.calibration.node_placement_record import calibration_node_placement_record
from minimappr.calibration.node_audio_loss_record import (
    NodeWithoutAudioReason,
    audio_losses_manifest_fields,
    node_without_audio_manifest_entry,
    node_without_audio_reason,
)
from minimappr.calibration.node_report_record import node_report_manifest_fields
from minimappr.core.capture_completeness import CaptureAudioLosses, NoCapturedAudioError
from minimappr.core.capture_session import CaptureSessionRecord
from minimappr.core.captured_node_report import CapturedNodeReport
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.reported_position_fix import ReportedPositionFixPolicy
from minimappr.recording_store.raw_store_layout import SessionDirectoryLayout, node_audio_relative_path

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
BUNDLE_KIND = "minimappr_calibration_bundle"


def write_multichannel_wav(path: Path, channels_first: np.ndarray, sample_rate_hz: int) -> None:
    """Write a channels-first float32 array as multichannel PCM16 WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    interleaved = np.clip(channels_first.T, -1.0, 1.0)
    pcm = (interleaved * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(int(channels_first.shape[0]))
        w.setsampwidth(2)
        w.setframerate(int(sample_rate_hz))
        w.writeframes(pcm.tobytes())


class CalibrationPipeline:
    """Post-processes one calibration capture session into an artifact directory."""

    def __init__(
        self,
        *,
        storage: Any,
        coordinate_frame: LocalCoordinateFrame,
        environment_provider: Any,
        artifact_dir: Path,
        settings: Any = None,
    ) -> None:
        self._storage = storage
        self._coordinate_frame = coordinate_frame
        self._environment_provider = environment_provider
        self._artifact_dir = Path(artifact_dir)
        self._position_fix_policy = (
            ReportedPositionFixPolicy() if settings is None else ReportedPositionFixPolicy.from_settings(settings)
        )
        self._operator_cluster_id_lookup: Callable[[str], Awaitable[str | None]] | None = None

    def set_operator_cluster_id_lookup(self, lookup: Callable[[str], Awaitable[str | None]]) -> None:
        """``node_id`` -> the operator-defined cluster holding it (clusters live only in the runtime registry)."""
        self._operator_cluster_id_lookup = lookup

    async def run(self, record: CaptureSessionRecord) -> None:
        if record.capture_audio_buffer is None:
            raise RuntimeError("calibration session has no capture audio buffer")
        start_ns = record.start_time_ns
        end_ns = record.end_time_ns
        if start_ns is None or end_ns is None:
            raise RuntimeError("calibration session is missing its time window")

        # Same directory layout as raw recording stores (recording_store/raw_store_layout.py).
        work_layout = SessionDirectoryLayout(record.work_dir)
        # The same placement inputs the sidecar geometry push reads, so the
        # bundle records the geometry the live solve used.
        estimator_states_by_node_id = await self._storage.list_node_position_estimator_states()
        node_manifests: list[dict[str, Any]] = []
        nodes_without_audio: list[dict[str, Any]] = []
        for node_id, sensor_ids in record.node_channel_map.items():
            if not sensor_ids:
                continue
            # One node's reset or over-long stream must not cost the other nodes' audio.
            losses = record.capture_audio_buffer.audio_losses(sensor_ids)
            try:
                channels, sample_rate_hz, sync_diag, _coverage = await asyncio.to_thread(
                    record.capture_audio_buffer.extract_held_range,
                    list(sensor_ids),
                    start_ns,
                    end_ns,
                )
                # Every channel of a node arrives in the same frames, so the first
                # sensor's packet timing is the node's.
                frame_timing_table = frame_timing_table_from_capture(
                    node_id,
                    sample_rate_hz,
                    record.capture_audio_buffer.frame_timings_in_range(sensor_ids[0], start_ns, end_ns),
                    total_samples=int(channels.shape[1]),
                )
                holds_audio = any(ratio > 0.0 for ratio in sync_diag["channel_coverage_ratios"])
                reason = None if holds_audio else node_without_audio_reason(losses, holds_samples=True)
            except NoCapturedAudioError:
                reason = node_without_audio_reason(losses, holds_samples=False)
            except (RuntimeError, ValueError):
                logger.exception("calibration session %s: node %s could not be extracted", record.session_id, node_id)
                reason = NodeWithoutAudioReason.EXTRACTION_FAILED
            if reason is not None:
                logger.warning("calibration session %s: node %s has no audio: %s", record.session_id, node_id, reason)
                nodes_without_audio.append(node_without_audio_manifest_entry(node_id, reason, losses))
                continue

            wav_path = work_layout.node_audio_path(node_id)
            await asyncio.to_thread(write_multichannel_wav, wav_path, channels, sample_rate_hz)
            frame_timing_path = work_layout.node_frame_timing_table_path(node_id)
            frame_timing_path.parent.mkdir(parents=True, exist_ok=True)
            frame_timing_path.write_text(json.dumps(frame_timing_table.to_json_payload()))
            node_manifests.append(
                await self._build_node_manifest(
                    node_id=node_id,
                    sensor_ids=list(sensor_ids),
                    sample_rate_hz=sample_rate_hz,
                    sync_diag=sync_diag,
                    estimator_state_row=estimator_states_by_node_id.get(node_id),
                    report=record.capture_audio_buffer.node_report(node_id),
                    losses=losses,
                )
            )

        if not node_manifests:
            reasons = {entry["node_id"]: entry["reason"].value for entry in nodes_without_audio}
            raise RuntimeError(f"calibration session captured no audio from any node: {reasons}")

        manifest = self._build_manifest(record, node_manifests, nodes_without_audio, start_ns=start_ns, end_ns=end_ns)
        work_layout.manifest_path.write_text(json.dumps(manifest, indent=2))

        detections = await self._storage.list_detections(
            limit=10_000, since_ns=start_ns, until_ns=end_ns
        )
        work_layout.detections_path.write_text(
            json.dumps({"schema_version": SCHEMA_VERSION, "detections": detections}, indent=2)
        )

        final_dir = self._artifact_dir / f"{record.session_id}_calibration"
        await asyncio.to_thread(self._promote_work_dir, record.work_dir, final_dir)
        record.work_dir = final_dir
        record.calibration_manifest_path = SessionDirectoryLayout(final_dir).manifest_path

        await self._storage.insert_large_artifact(
            artifact_type="calibration",
            path=str(record.calibration_manifest_path),
            retention_tier="permanent",
            source_detection_id=None,
            source_track_id=None,
            created_ns=time.time_ns(),
            expires_ns=None,
            metadata={
                "session_id": record.session_id,
                "manifest_path": str(record.calibration_manifest_path),
                "node_ids": [node["node_id"] for node in node_manifests],
            },
        )
        logger.info(
            "calibration session %s: %d node(s) captured → %s",
            record.session_id,
            len(node_manifests),
            final_dir,
        )

    # ── helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _promote_work_dir(work_dir: Path, final_dir: Path) -> None:
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.move(str(work_dir), str(final_dir))

    async def _build_node_manifest(
        self,
        *,
        node_id: str,
        sensor_ids: list[str],
        sample_rate_hz: int,
        sync_diag: dict,
        estimator_state_row: Optional[dict],
        report: CapturedNodeReport | None,
        losses: CaptureAudioLosses,
    ) -> dict[str, Any]:
        node_row: Optional[dict] = await self._storage.get_node_by_id(node_id)
        placement = calibration_node_placement_record(
            node_row,
            estimator_state_row,
            self._coordinate_frame,
            position_fix_section=None if report is None else report.position_fix_section,
            gps_uere_m=self._position_fix_policy.gps_uere_m,
        )
        operator_cluster_id = (
            await self._operator_cluster_id_lookup(node_id) if self._operator_cluster_id_lookup is not None else None
        )
        raw_orientation = node_row.get("orientation") if node_row is not None else None
        return {
            "node_id": node_id,
            "node_type": node_row.get("node_type") if node_row is not None else None,
            "audio_file": node_audio_relative_path(node_id),
            "frame_timing_file": frame_timing_bundle_path(node_id),
            "sample_rate_hz": int(sample_rate_hz),
            "audio_start_time_ns": int(sync_diag.get("requested_start_ns") or 0),
            "channel_sensor_ids": sensor_ids,
            **placement.manifest_fields(),
            "sensor_offsets_m": (node_row.get("sensor_offsets_m") or []) if node_row is not None else [],
            "orientation": raw_orientation if isinstance(raw_orientation, dict) else {},
            **node_report_manifest_fields(
                node_row,
                report,
                operator_cluster_id=operator_cluster_id,
                position_fix_policy=self._position_fix_policy,
            ),
            **node_environment_manifest_fields(node_id, node_row, self._environment_provider),
            "audio_losses": audio_losses_manifest_fields(losses),
            "sync_diag": sync_diag,
        }

    def _build_manifest(
        self,
        record: CaptureSessionRecord,
        node_manifests: list[dict[str, Any]],
        nodes_without_audio: list[dict[str, Any]],
        *,
        start_ns: int,
        end_ns: int,
    ) -> dict[str, Any]:
        origin = self._coordinate_frame.origin
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": BUNDLE_KIND,
            "session_id": record.session_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "time_window": {"start_ns": int(start_ns), "end_ns": int(end_ns)},
            "site": {
                "origin": {"lat": origin.lat, "lon": origin.lon, "alt_m": origin.alt_m},
                "coordinate_mode": self._coordinate_frame.mode,
            },
            "environment": site_environment_manifest_fields(self._environment_provider),
            "nodes": node_manifests,
            "nodes_without_audio": nodes_without_audio,
            # RESERVED for a future ground-truth reference recording: audio from
            # a node flagged as reference (placed at the source, excluded from
            # localization) or an operator-uploaded omni WAV, used as a
            # timing/label oracle during replay and for beamforming tuning.
            "reference_audio": None,
        }
