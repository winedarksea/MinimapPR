"""S4 speech-audio orphan sweep: unreferenced files deleted, rows with missing files cleared."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core.speech_audio_orphan_sweep import SpeechAudioOrphanSweepConfig, run_speech_audio_orphan_sweep
from minimappr.recording_objects_retention import run_recording_objects_retention
from minimappr.storage.db import Storage
from tests.speech_transcript_helpers import make_transcript_record

SECOND_NS = 1_000_000_000
NOW_NS = 2_000_000 * SECOND_NS
GRACE_SECONDS = 300.0
OLD_NS = NOW_NS - int(2 * GRACE_SECONDS) * SECOND_NS
FRESH_NS = NOW_NS - 10 * SECOND_NS


def _write_audio(path: Path, *, mtime_ns: int) -> Path:
    path.write_bytes(b"RIFF")
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def _settings(audio_dir: Path, *, retention_enabled: bool) -> Settings:
    return Settings(
        speech_audio_dir=audio_dir,
        speech_audio_retention_enabled=retention_enabled,
        speech_audio_retention_seconds=10 * 86_400.0,
    )


async def _sweep_scenario(tmp_path: Path, *, retention_enabled: bool, dry_run: bool):
    audio_dir = tmp_path / "speech"
    audio_dir.mkdir()
    referenced = _write_audio(audio_dir / "txt-referenced.wav", mtime_ns=OLD_NS)
    orphan_old = _write_audio(audio_dir / "txt-orphan-old.wav", mtime_ns=OLD_NS)
    orphan_fresh = _write_audio(audio_dir / "txt-orphan-fresh.wav", mtime_ns=FRESH_NS)
    foreign_suffix = _write_audio(audio_dir / "notes.txt", mtime_ns=OLD_NS)
    foreign_name = _write_audio(audio_dir / "field_recording.wav", mtime_ns=OLD_NS)
    outside_target = _write_audio(tmp_path / "outside.wav", mtime_ns=OLD_NS)
    (audio_dir / "txt-link.wav").symlink_to(outside_target)

    storage = Storage(tmp_path / "db.sqlite")
    await storage.initialize()
    try:
        for record in (
            make_transcript_record("has-file", utterance_start_ns=OLD_NS, created_ns=OLD_NS, audio_path=str(referenced)),
            make_transcript_record("missing-old", utterance_start_ns=OLD_NS, created_ns=OLD_NS,
                                   audio_path=str(audio_dir / "gone_old.wav")),
            make_transcript_record("missing-fresh", utterance_start_ns=FRESH_NS, created_ns=FRESH_NS,
                                   audio_path=str(audio_dir / "gone_fresh.wav")),
            make_transcript_record("text-only", utterance_start_ns=OLD_NS, created_ns=OLD_NS),
        ):
            await storage.insert_transcript_record(record)
        result = await run_speech_audio_orphan_sweep(
            settings=_settings(audio_dir, retention_enabled=retention_enabled),
            storage=storage,
            now_ns=NOW_NS,
            dry_run=dry_run,
            config=SpeechAudioOrphanSweepConfig(orphan_grace_seconds=GRACE_SECONDS),
        )
        rows = {row_id: await storage.get_transcript(row_id) for row_id in ("has-file", "missing-old", "missing-fresh")}
    finally:
        await storage.close()
    files = {
        "referenced": referenced, "orphan_old": orphan_old, "orphan_fresh": orphan_fresh,
        "foreign_suffix": foreign_suffix, "foreign_name": foreign_name, "outside_target": outside_target, "link": audio_dir / "txt-link.wav",
    }
    return result, rows, files


def test_sweep_with_retention_on_honours_grace_period(tmp_path: Path) -> None:
    result, rows, files = asyncio.run(_sweep_scenario(tmp_path, retention_enabled=True, dry_run=False))

    assert not files["orphan_old"].exists()
    assert files["orphan_fresh"].exists(), "younger than grace: its row may be about to land"
    assert files["referenced"].exists() and rows["has-file"]["audio_path"] == str(files["referenced"])
    assert files["foreign_suffix"].exists() and files["link"].is_symlink() and files["outside_target"].exists()
    assert files["foreign_name"].exists(), "not txt-*.wav: not the pipeline's file to delete"
    assert rows["missing-old"]["audio_path"] is None and rows["missing-old"]["text"]
    assert rows["missing-fresh"]["audio_path"] is not None
    assert result.as_summary() == {
        "audio_dir_present": True,
        "grace_seconds_applied": GRACE_SECONDS,
        "orphan_files_found": 1,
        "orphan_files_deleted": 1,
        "orphan_file_delete_errors": 0,
        "dangling_rows_found": 1,
        "dangling_rows_cleared": 1,
    }


def test_sweep_with_retention_off_applies_no_grace(tmp_path: Path) -> None:
    result, rows, files = asyncio.run(_sweep_scenario(tmp_path, retention_enabled=False, dry_run=False))

    assert not files["orphan_old"].exists() and not files["orphan_fresh"].exists()
    assert files["referenced"].exists(), "referenced audio is the retention pass's job, not the sweep's"
    assert files["foreign_name"].exists() and files["foreign_suffix"].exists()
    assert rows["missing-old"]["audio_path"] is None and rows["missing-fresh"]["audio_path"] is None
    assert result.grace_seconds_applied == 0.0
    assert (result.orphan_files_deleted, result.dangling_rows_cleared) == (2, 2)


def test_dry_run_counts_without_touching_anything(tmp_path: Path) -> None:
    result, rows, files = asyncio.run(_sweep_scenario(tmp_path, retention_enabled=True, dry_run=True))

    assert files["orphan_old"].exists() and rows["missing-old"]["audio_path"] is not None
    assert (result.orphan_files_found, result.orphan_files_deleted) == (1, 0)
    assert (result.dangling_rows_found, result.dangling_rows_cleared) == (1, 0)


def test_missing_audio_dir_is_reported_not_an_error(tmp_path: Path) -> None:
    async def _run():
        storage = Storage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            return await run_speech_audio_orphan_sweep(
                settings=_settings(tmp_path / "never_created", retention_enabled=True),
                storage=storage, now_ns=NOW_NS, dry_run=False,
            )
        finally:
            await storage.close()

    result = asyncio.run(_run())
    assert result.audio_dir_present is False and result.orphan_files_found == 0


@pytest.mark.parametrize("retention_enabled", [False, True])
def test_housekeeping_retention_pass_runs_the_sweep(tmp_path: Path, retention_enabled: bool) -> None:
    audio_dir = tmp_path / "speech"
    audio_dir.mkdir()
    orphan = _write_audio(audio_dir / "txt-orphan.wav", mtime_ns=OLD_NS)

    async def _run():
        storage = Storage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            return await run_recording_objects_retention(
                settings=_settings(audio_dir, retention_enabled=retention_enabled),
                storage=storage, now_ns=NOW_NS, dry_run=False,
            )
        finally:
            await storage.close()

    summary = asyncio.run(_run())
    assert not orphan.exists()
    assert summary["speech_audio_orphan_sweep"]["orphan_files_deleted"] == 1
