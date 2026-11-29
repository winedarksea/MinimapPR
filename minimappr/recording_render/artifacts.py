"""Promote finished render outputs into the artifact dir and register them in the DB.

Final names are ``<session_id>_<suffix>``; the record's path fields are updated
to the promoted locations so ``register_session_artifact`` stores final paths.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from minimappr.core.capture_session import CaptureSessionRecord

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
