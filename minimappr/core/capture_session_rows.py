"""``capture_sessions`` row <-> ``CaptureSessionRecord`` and on-disk session files.

Shared by the recording routes (DB fallback for sessions no longer in memory),
the delete route and recording retention, so all three agree on which paths a
session owns.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from minimappr.core.capture_session import CaptureSessionRecord, CaptureState

# Single-file artifacts a session row may point at (outside or inside work_dir).
CAPTURE_SESSION_ARTIFACT_PATH_COLUMNS: tuple[str, ...] = (
    "ambix_path",
    "iamf_path",
    "object_path",
    "visual_path",
    "youtube_path",
    "manifest_path",
)


def _optional_path(row: dict, key: str) -> Path | None:
    value = row.get(key)
    return Path(value) if value else None


def _json_string_mapping(raw: object) -> dict[str, str]:
    if not raw:
        return {}
    decoded = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(decoded, dict):
        raise ValueError(f"expected a JSON object, got {type(decoded).__name__}")
    return {str(key): str(value) for key, value in decoded.items()}


def capture_session_record_from_row(row: dict) -> CaptureSessionRecord:
    return CaptureSessionRecord(
        session_id=row["session_id"],
        state=CaptureState(row["state"]),
        stream_key=row["stream_key"],
        range_lease_id=row.get("range_lease_id"),
        start_time_ns=row.get("start_time_ns"),
        end_time_ns=row.get("end_time_ns"),
        first_frame_pts_ns=row.get("first_frame_pts_ns"),
        work_dir=Path(row["work_dir"]),
        video_path=_optional_path(row, "video_path"),
        ambix_path=_optional_path(row, "ambix_path"),
        iamf_path=_optional_path(row, "iamf_path"),
        object_path=_optional_path(row, "object_path"),
        visual_path=_optional_path(row, "visual_path"),
        youtube_path=_optional_path(row, "youtube_path"),
        error=row.get("error"),
        created_ns=row.get("created_ns", 0),
        capture_kind=row.get("capture_kind") or "recording",
        calibration_manifest_path=_optional_path(row, "calibration_manifest_path"),
        raw_store_path=_optional_path(row, "raw_store_path"),
        render_status=_json_string_mapping(row.get("render_status_json")),
        manifest_path=_optional_path(row, "manifest_path"),
        object_count=row.get("object_count"),
        render_backend=row.get("render_backend"),
        render_errors=_json_string_mapping(row.get("render_errors_json")),
        stop_reason=row.get("stop_reason"),
        render_audio_source=row.get("render_audio_source"),
    )


def _ignore_already_gone(function, path, exc_info) -> None:
    """``rmtree`` error handler: a concurrent delete is fine, anything else raises."""
    error = exc_info[1]
    if isinstance(error, FileNotFoundError):
        return
    raise error


def _remove_tree(path: Path) -> None:
    # No ignore_errors: callers delete the row only after its files are gone, so
    # a failure must raise to keep the row (and the path) for a later retry.
    # ``onerror``, not ``onexc``: the latter needs Python 3.12 and we support 3.11.
    shutil.rmtree(path, onerror=_ignore_already_gone)


def delete_capture_session_rendered_files(row: dict) -> None:
    """Remove the session work dir and every artifact path the row names.

    Raises ``OSError`` when something could not be removed.
    """
    work_dir = _optional_path(row, "work_dir")
    if work_dir is not None and work_dir.exists():
        _remove_tree(work_dir)
    for column in CAPTURE_SESSION_ARTIFACT_PATH_COLUMNS:
        artifact_path = _optional_path(row, column)
        if artifact_path is not None and artifact_path.exists():
            artifact_path.unlink(missing_ok=True)


def delete_capture_session_raw_store(row: dict) -> bool:
    """Remove the raw write-through store; True when something was deleted.

    Raises ``OSError`` when the store exists but could not be removed.
    """
    raw_store_path = _optional_path(row, "raw_store_path")
    if raw_store_path is None or not raw_store_path.exists():
        return False
    _remove_tree(raw_store_path)
    return True
