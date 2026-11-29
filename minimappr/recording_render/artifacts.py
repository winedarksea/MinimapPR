"""Promote finished render outputs into the artifact dir and register them in the DB.

Final names are ``<session_id>_<suffix>``; the record's path fields are updated
to the promoted locations so ``register_session_artifact`` stores final paths.

Object recording (R12): per-object stem files, manifest entries for artifacts
and objects (size + sha256 streamed, never read whole), and applying a
``RecordingRenderResult`` to the session row (per-format status, errors,
manifest path) so one failed export never hides the others.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from minimappr.core.capture_session import CaptureSessionRecord
from minimappr.object_render.types import (
    ExtractedStem,
    RecordingRenderResult,
    RenderedArtifact,
    SourceTrajectory,
    StemExtractionSummary,
)
from minimappr.recording_render.session_manifest import (
    ManifestActivityInterval,
    ManifestArtifactEntry,
    ManifestDroppedNull,
    ManifestObjectEntry,
    manifest_relative_path,
)
from minimappr.recording_render.wav_io import _write_wav_mono

# Read size for hashing artifacts (multi-GB files must not be loaded whole).
ARTIFACT_HASH_READ_CHUNK_BYTES = 1 << 20
# Error key for failures not tied to one export format (C1 ``render_errors_json``).
PIPELINE_RENDER_ERROR_KEY = "pipeline"

logger = logging.getLogger(__name__)


def promote_ambisonics_only_artifacts(
    record: CaptureSessionRecord,
    artifacts_dir: Path,
    ambix_path: Path,
) -> None:
    """Move the AmbiX WAV (and review MP4, when muxed) of an IAMF-disabled render."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    final_ambix = artifacts_dir / f"{record.session_id}_ambix.wav"
    ambix_path.replace(final_ambix)
    record.ambix_path = final_ambix
    if record.youtube_path and record.youtube_path.exists():
        final_mp4 = artifacts_dir / f"{record.session_id}_youtube.mp4"
        record.youtube_path.replace(final_mp4)
        record.youtube_path = final_mp4


def promote_full_render_artifacts(
    record: CaptureSessionRecord,
    artifacts_dir: Path,
    *,
    iamf_path: Path,
    ambix_path: Path,
    object_path: Path | None,
    positions_path: Path,
) -> None:
    """Move IAMF, AmbiX, object slot, visual, positions and MP4 outputs."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    final_iamf = artifacts_dir / f"{record.session_id}_audio.iamf"
    iamf_path.replace(final_iamf)
    record.iamf_path = final_iamf

    final_ambix = artifacts_dir / f"{record.session_id}_ambix.wav"
    if ambix_path.exists():
        ambix_path.replace(final_ambix)
        record.ambix_path = final_ambix

    if object_path is not None and object_path.exists():
        final_object = artifacts_dir / f"{record.session_id}_object.wav"
        object_path.replace(final_object)
        record.object_path = final_object

    if record.visual_path and record.visual_path.exists():
        final_visual = artifacts_dir / f"{record.session_id}_visual.mp4"
        record.visual_path.replace(final_visual)
        record.visual_path = final_visual

    if positions_path.exists():
        final_positions = artifacts_dir / f"{record.session_id}_object_positions.json"
        positions_path.replace(final_positions)
        record.positions_path = final_positions

    if record.youtube_path and record.youtube_path.exists():
        final_mp4 = artifacts_dir / f"{record.session_id}_youtube.mp4"
        record.youtube_path.replace(final_mp4)
        record.youtube_path = final_mp4


async def register_session_artifact(
    db_storage: Any,  # minimappr.storage.db.Storage
    record: CaptureSessionRecord,
    sync_diag: dict,
) -> None:
    """Insert the ``large_artifacts`` row; failures are logged, not raised."""
    del sync_diag  # accepted for the registration contract; not persisted today
    if db_storage is None:
        return
    try:
        await db_storage.insert_large_artifact_for_session(
            session_id=record.session_id,
            artifact_type="iamf_video",
            ambix_path=str(record.ambix_path) if record.ambix_path else None,
            iamf_path=str(record.iamf_path) if record.iamf_path else None,
            object_path=str(record.object_path) if record.object_path else None,
            visual_path=str(record.visual_path) if record.visual_path else None,
            youtube_path=str(record.youtube_path) if record.youtube_path else None,
            positions_path=str(record.positions_path) if record.positions_path else None,
            created_ns=time.time_ns(),
        )
    except Exception as exc:
        logger.error("artifact registration failed: %s", exc)


# ── Object recording (R12) ─────────────────────────────────────────────────────

def stem_file_name(source_id: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in source_id)
    return f"{safe}.stem.wav"


def write_object_stem_wav(stem: ExtractedStem, stems_dir: Path) -> Path:
    """Mono PCM16 WAV of one extracted source at its capture rate."""
    path = Path(stems_dir) / stem_file_name(stem.source_id)
    _write_wav_mono(path, np.asarray(stem.samples, dtype=np.float32), stem.sample_rate_hz)
    return path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(ARTIFACT_HASH_READ_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_artifact_entry(rendered: RenderedArtifact, manifest_dir: Path) -> ManifestArtifactEntry:
    """Manifest row for one export; files get size + sha256, directories total size only."""
    path = rendered.path
    if path is None:
        return ManifestArtifactEntry(
            export_format=rendered.export_format, status=rendered.status.value, path=None, error=rendered.error
        )
    size_bytes: int | None = None
    sha256: str | None = None
    if path.is_file():
        size_bytes = path.stat().st_size
        sha256 = file_sha256(path)
    elif path.is_dir():
        size_bytes = sum(member.stat().st_size for member in path.rglob("*") if member.is_file())
    return ManifestArtifactEntry(
        export_format=rendered.export_format,
        status=rendered.status.value,
        path=manifest_relative_path(manifest_dir, path),
        size_bytes=size_bytes,
        sha256=sha256,
        error=rendered.error,
    )


def manifest_object_entry(
    trajectory: SourceTrajectory,
    *,
    manifest_dir: Path,
    stem_summary: StemExtractionSummary | None,
    stem_file: Path | None,
    trajectory_file: Path | None,
) -> ManifestObjectEntry:
    """Manifest row for one source; ``stem_summary`` None = no stem extracted (reported as such)."""
    provenance_counts = dict(Counter(trajectory.origin.value for _ in trajectory.samples))
    return ManifestObjectEntry(
        source_id=trajectory.source_id,
        track_id=trajectory.track_id,
        node_id=trajectory.node_id,
        trajectory_origin=trajectory.origin.value,
        stem_file=None if stem_file is None else manifest_relative_path(manifest_dir, stem_file),
        trajectory_file=None if trajectory_file is None else manifest_relative_path(manifest_dir, trajectory_file),
        activity_intervals=tuple(
            ManifestActivityInterval(start_ns=interval.start_ns, end_ns=interval.end_ns)
            for interval in trajectory.activity_intervals
        ),
        covariance_tier=None if stem_summary is None else stem_summary.covariance_tier.value,
        nulled_source_ids=() if stem_summary is None else stem_summary.nulled_source_ids,
        dropped_nulls=()
        if stem_summary is None
        else tuple(
            ManifestDroppedNull(
                interferer_source_id=dropped.interferer_source_id,
                reason=dropped.reason.value,
                angular_separation_deg=float(dropped.angular_separation_deg),
                affected_frame_count=int(dropped.affected_frame_count),
            )
            for dropped in stem_summary.dropped_nulls
        ),
        provenance_counts=provenance_counts,
        distance_observed=bool(trajectory.samples) and all(s.distance_observed for s in trajectory.samples),
        label=trajectory.label,
        label_category=trajectory.label_category,
        gain_notes=() if stem_summary is None else stem_summary.gain_notes,
    )


def apply_render_result_to_session_record(record: CaptureSessionRecord, result: RecordingRenderResult) -> None:
    """Copy per-format status/errors, manifest path, object count and backend onto the record.

    Formats the result does not mention keep their previous status (a partial
    re-render only replaces the formats it re-ran).
    """
    record.render_status = {**record.render_status, **result.render_status_by_format()}
    errors = dict(record.render_errors)
    for artifact in result.artifacts:
        if artifact.error:
            errors[artifact.export_format] = artifact.error
        else:
            errors.pop(artifact.export_format, None)
    errors.pop(PIPELINE_RENDER_ERROR_KEY, None)
    errors.update(result.errors)
    record.render_errors = errors
    if result.manifest_path is not None:
        record.manifest_path = result.manifest_path
    record.object_count = result.object_count
    record.render_backend = result.render_backend


def mark_render_formats(
    record: CaptureSessionRecord,
    export_formats: tuple[str, ...],
    status: str,
    *,
    error: str | None = None,
) -> None:
    """Set several formats to one status (e.g. pending on re-render, failed on a pipeline crash)."""
    record.render_status = {**record.render_status, **{name: status for name in export_formats}}
    if error is not None:
        record.render_errors = {**record.render_errors, PIPELINE_RENDER_ERROR_KEY: error}


async def persist_render_result(db_storage: Any, record: CaptureSessionRecord, result: RecordingRenderResult) -> None:
    """Apply the result to the record and upsert it (the record is the single source of truth)."""
    apply_render_result_to_session_record(record, result)
    await db_storage.upsert_capture_session(record)
