"""``cleanup full`` and the capture work folder: only finished captures past
their retention go, and nothing outside the folder."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

import pytest

from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.storage.db import Storage

DAY_SECONDS = 86_400
CAPTURE_ROOT = Path("data/captures")


def _age(entry: Path, days: float) -> None:
    modified = time.time() - days * DAY_SECONDS
    for path in [*entry.rglob("*"), entry]:
        os.utime(path, (modified, modified), follow_symlinks=False)


def _make_capture_dir(name: str, *, days_old: float) -> Path:
    directory = CAPTURE_ROOT / name
    directory.mkdir(parents=True)
    (directory / "audio.wav").write_bytes(b"audio")
    _age(directory, days_old)
    return directory


async def _settings_with_sessions(sessions: list[tuple[str, str, str, float]], **overrides) -> Settings:
    """``sessions``: (name, capture kind, state, days since it ended)."""
    settings = Settings(db_path=Path("data/test.db"), **overrides)
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    storage = Storage(settings.db_path)
    await storage.initialize()
    await storage.close()
    with sqlite3.connect(settings.db_path) as database:
        for name, capture_kind, state, days_old in sessions:
            directory = _make_capture_dir(name, days_old=days_old)
            ended_ns = time.time_ns() - int(days_old * DAY_SECONDS * 1e9)
            database.execute(
                "INSERT INTO capture_sessions (session_id, state, stream_key, work_dir, created_ns, end_time_ns,"
                " capture_kind) VALUES (?, ?, 's', ?, ?, ?, ?)",
                (name, state, str(directory.resolve()), ended_ns, ended_ns, capture_kind),
            )
    return settings


def _remaining() -> set[str]:
    return {entry.name for entry in CAPTURE_ROOT.iterdir()}


SESSIONS = [
    ("old-recording", "recording", "completed", 200),
    ("new-recording", "recording", "completed", 1),
    ("running-recording", "recording", "recording", 200),
    ("processing-recording", "recording", "processing", 200),
    ("old-calibration", "calibration", "failed", 200),
]


@pytest.mark.asyncio
async def test_by_default_only_expired_finished_recordings_go(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    settings = await _settings_with_sessions(SESSIONS)
    _make_capture_dir("unowned", days_old=200)

    summary = await CleanupService(settings=settings).run_full_cleanup()

    assert _remaining() == {name for name, *_ in SESSIONS if name != "old-recording"} | {"unowned"}
    assert [Path(path).name for path in summary["captures_dir"]["removed"]] == ["old-recording"]


@pytest.mark.asyncio
async def test_a_calibration_retention_period_lets_expired_calibration_and_unowned_folders_go(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = await _settings_with_sessions(SESSIONS, calibration_bundle_retention_days=30.0)
    _make_capture_dir("old-unowned", days_old=200)
    _make_capture_dir("unowned-past-calibration-period-only", days_old=60)

    await CleanupService(settings=settings).run_full_cleanup()

    assert _remaining() == {
        "new-recording", "running-recording", "processing-recording", "unowned-past-calibration-period-only"
    }


@pytest.mark.asyncio
async def test_a_dry_run_and_links_leave_everything_in_place(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    settings = await _settings_with_sessions(SESSIONS, calibration_bundle_retention_days=30.0)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.wav").write_bytes(b"audio")
    _age(outside, 400)
    (CAPTURE_ROOT / "link").symlink_to(outside, target_is_directory=True)

    before = _remaining()
    summary = await CleanupService(settings=settings).run_full_cleanup(dry_run=True)
    assert _remaining() == before
    assert summary["captures_dir"]["removed"]

    await CleanupService(settings=settings).run_full_cleanup()
    assert (outside / "keep.wav").exists() and "link" in _remaining()


@pytest.mark.asyncio
async def test_unreadable_session_rows_remove_no_capture(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    settings = await _settings_with_sessions(SESSIONS, calibration_bundle_retention_days=30.0)
    settings.db_path.write_bytes(b"not a database" * 100)
    for suffix in ("-wal", "-shm"):
        settings.db_path.with_name(settings.db_path.name + suffix).unlink(missing_ok=True)

    summary = await CleanupService(settings=settings).run_full_cleanup()

    assert _remaining() == {name for name, *_ in SESSIONS}
    assert summary["captures_dir"]["errors"]


@pytest.mark.asyncio
async def test_a_file_vanishing_during_the_scan_keeps_that_capture_and_finishes_the_cleanup(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = await _settings_with_sessions([*SESSIONS, ("busy-recording", "recording", "completed", 200)])
    real_lstat = os.lstat

    def lstat_with_a_vanished_file(path, *args, **kwargs):
        if "busy-recording" in str(path) and str(path).endswith("audio.wav"):
            raise FileNotFoundError(path)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr("minimappr.capture_dir_retention.os.lstat", lstat_with_a_vanished_file)
    await CleanupService(settings=settings).run_full_cleanup()

    assert "busy-recording" in _remaining() and "old-recording" not in _remaining()
