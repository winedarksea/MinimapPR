"""What ``cleanup full`` may remove from the capture work folder.

A capture can be an outdoor run that cannot be repeated, so unlike the other
file stores the folder is not wiped: an entry goes only when it is not a running
capture and the retention period that applies to it has passed. A folder no
session row names could be a calibration capture, so it needs both periods to
have passed, and calibration retention 0 (keep forever) keeps it. The retention
policy file has no exceptions for captures, so none are read here.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from minimappr.config import Settings
from minimappr.core.capture_session_types import TERMINAL_CAPTURE_STATES
from minimappr.recording_objects_retention import CALIBRATION_CAPTURE_KIND, RECORDING_CAPTURE_KIND

NANOSECONDS_PER_SECOND = 1_000_000_000


def remove_expired_capture_entries(
    *, settings: Settings, capture_root_dir: Path, now_ns: int, dry_run: bool
) -> dict[str, Any]:
    """Call before the database is deleted: its rows say what each folder is."""
    summary: dict[str, Any] = {"path": str(capture_root_dir), "removed": [], "kept": 0, "errors": []}
    if not capture_root_dir.is_dir():
        return summary
    capture_root = capture_root_dir.resolve()
    try:
        rows = _capture_session_rows(settings.db_path)
    except sqlite3.Error as exc:
        # Without the rows a running capture looks like any other folder.
        summary["errors"].append(f"nothing removed, capture sessions unreadable: {exc}")
        return summary
    config = settings.object_recording_config()
    retention_seconds_by_kind = {
        RECORDING_CAPTURE_KIND: config.rendered_retention_seconds,
        CALIBRATION_CAPTURE_KIND: (config.calibration_bundle_retention_seconds or None),
    }

    def is_older_than(entry: Path, ended_ns: int, retention_seconds: float | None) -> bool:
        if retention_seconds is None:
            return False
        try:
            last_used_ns = max(ended_ns, _newest_modification_ns(entry))
        except FileNotFoundError:
            return False  # Something is removing files in it right now: in use.
        return now_ns - last_used_ns > retention_seconds * NANOSECONDS_PER_SECOND

    session_dirs: set[Path] = set()
    kept_session_dirs: set[Path] = set()
    candidates: list[Path] = []
    for row in rows:
        session_dir = Path(row["work_dir"]).resolve()
        if session_dir == capture_root or not session_dir.is_relative_to(capture_root) or not session_dir.exists():
            continue
        session_dirs.add(session_dir)
        is_finished = row["state"] in TERMINAL_CAPTURE_STATES
        if is_finished and is_older_than(
            session_dir, row["end_time_ns"] or row["created_ns"], retention_seconds_by_kind.get(row["capture_kind"])
        ):
            candidates.append(session_dir)
        else:
            kept_session_dirs.add(session_dir)

    recording_seconds = retention_seconds_by_kind[RECORDING_CAPTURE_KIND]
    calibration_seconds = retention_seconds_by_kind[CALIBRATION_CAPTURE_KIND]
    unowned_seconds = None if calibration_seconds is None else max(recording_seconds, calibration_seconds)
    for entry in capture_root.iterdir():
        if entry.is_symlink() or any(session_dir.is_relative_to(entry) for session_dir in session_dirs):
            continue
        if is_older_than(entry, 0, unowned_seconds):
            candidates.append(entry)
        else:
            summary["kept"] += 1

    summary["kept"] += len(kept_session_dirs)
    for entry in sorted(candidates):
        # A client may place one session's folder inside another's.
        if any(kept.is_relative_to(entry) for kept in kept_session_dirs) or not entry.exists():
            continue
        try:
            if not dry_run:
                shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
        except OSError as exc:
            summary["errors"].append(f"{entry}: {exc}")
            continue
        summary["removed"].append(str(entry))
    return summary


def _capture_session_rows(db_path: Path) -> list[sqlite3.Row]:
    if not db_path.is_file():
        return []
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        connection.row_factory = sqlite3.Row
        return connection.execute(
            "SELECT work_dir, state, capture_kind, created_ns, end_time_ns FROM capture_sessions"
        ).fetchall()
    finally:
        connection.close()


def _newest_modification_ns(entry: Path) -> int:
    """Without following links, so nothing outside the entry counts."""
    newest_ns = entry.lstat().st_mtime_ns
    for directory, directory_names, file_names in os.walk(entry):
        for name in (*directory_names, *file_names):
            newest_ns = max(newest_ns, os.lstat(os.path.join(directory, name)).st_mtime_ns)
    return newest_ns
