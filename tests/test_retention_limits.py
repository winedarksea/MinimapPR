"""A retention time that SQLite cannot hold is refused; one already stored stops nothing."""

from __future__ import annotations

import time
from dataclasses import fields
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.core.retention_limits import (
    LONGEST_RETENTION_SECONDS,
    longest_retention,
)
from minimappr.main import app
from minimappr.settings_store import CONFIG_PATCH_ALLOWLIST, save_overrides
from minimappr.storage.db import Storage

FAR_TOO_MANY_SECONDS = 99_999_999 * 86_400
PATCHABLE_RETENTION_KEYS = sorted(key for key in CONFIG_PATCH_ALLOWLIST if longest_retention(key) is not None)


@pytest.fixture
def server_environment(monkeypatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_FUSION_WORKER_COUNT", "1")
    monkeypatch.setenv("MINIMAPPR_CONFIG_PATH", str(tmp_path / "config.yml"))
    return tmp_path


def test_the_longest_retention_fits_the_database() -> None:
    heard_in_the_year_2100_ns = 4_102_444_800 * 10**9
    assert heard_in_the_year_2100_ns + LONGEST_RETENTION_SECONDS * 10**9 < 2**63
    assert {"retention_yamnet_audio_seconds", "transcript_retention_seconds", "object_recording_raw_retention_days"} <= set(
        PATCHABLE_RETENTION_KEYS
    )
    assert longest_retention("retention_policy_rows_per_cycle") is None


def test_every_retention_setting_refuses_more_than_a_hundred_years(server_environment: Path) -> None:
    with TestClient(app) as client:
        for key in PATCHABLE_RETENTION_KEYS:
            limit = longest_retention(key)
            for refused in (limit + 1, FAR_TOO_MANY_SECONDS):
                answer = client.patch("/api/v1/config", json={key: refused})
                assert answer.status_code == 422, (key, answer.text)
                assert f"{key}: must be at most {limit}" in answer.text
                assert "100 years" in answer.text


def test_the_longest_detection_history_does_not_stop_the_next_start(server_environment: Path) -> None:
    """It used to pass the long tier, which Settings refuses at startup."""
    with TestClient(app) as client:
        answer = client.patch("/api/v1/config", json={"retention_detection_metadata_seconds": LONGEST_RETENTION_SECONDS})
        assert answer.status_code == 200, answer.text
    restarted = Settings.from_env()
    assert restarted.retention_detection_metadata_seconds == LONGEST_RETENTION_SECONDS
    assert restarted.retention_long_seconds == LONGEST_RETENTION_SECONDS


async def test_values_stored_above_the_limit_stop_neither_the_start_nor_the_cleanup(server_environment: Path) -> None:
    save_overrides(
        server_environment / "config.yml",
        {key: FAR_TOO_MANY_SECONDS for key in PATCHABLE_RETENTION_KEYS},
    )
    settings = Settings.from_env()
    for key in PATCHABLE_RETENTION_KEYS:
        assert getattr(settings, key) == longest_retention(key), key
    storage = Storage(settings.db_path)
    await storage.initialize()
    try:
        summary = await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(
            now_ns=time.time_ns(), force_sqlite_maintenance=True
        )
    finally:
        await storage.close()
    assert "error" not in str(summary).replace("_errors", "")


@pytest.mark.parametrize("failing_call", ["cleanup_policy_managed_files", "cleanup_retention", "delete_transcripts_older_than"])
async def test_one_failing_cleanup_step_is_logged_and_the_others_run(
    server_environment: Path, monkeypatch, caplog, failing_call: str
) -> None:
    settings = Settings.from_env()
    storage = Storage(settings.db_path)
    await storage.initialize()

    async def fail(*args, **kwargs):
        raise OverflowError("Python int too large to convert to SQLite INTEGER")

    monkeypatch.setattr(storage, failing_call, fail)
    try:
        summary = await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(
            now_ns=time.time_ns(), force_sqlite_maintenance=True
        )
    finally:
        await storage.close()
    sections = ["partial_cleanup", "retention_cleanup", "transcripts_deleted", "recording_objects", "sqlite_maintenance"]
    failed = [name for name in sections if isinstance(summary[name], dict) and "error" in summary[name]]
    assert len(failed) == 1 and "OverflowError" in summary[failed[0]]["error"]
    assert summary["sqlite_maintenance"] is not None
    assert "Cleanup step failed" in caplog.text


@pytest.mark.parametrize("key", sorted(field.name for field in fields(Settings) if longest_retention(field.name)))
def test_a_retention_time_that_is_no_number_is_refused_at_start(key: str) -> None:
    with pytest.raises(ValueError, match=f"{key} must be a number"):
        Settings(**{key: float("nan")})


def test_a_transcript_time_that_is_no_number_does_not_start_the_server(server_environment: Path, monkeypatch) -> None:
    monkeypatch.setenv("MINIMAPPR_TRANSCRIPT_RETENTION_SECONDS", "nan")
    with pytest.raises(ValueError, match="transcript_retention_seconds"):
        Settings.from_env()


def test_the_config_answer_shows_the_long_tier_in_force(server_environment: Path) -> None:
    """The detection time can be raised above the long tier, which then follows it."""
    longer_seconds = 100_000_000
    with TestClient(app) as client:
        assert client.get("/api/v1/config").json()["retention"]["long_seconds"] == 63_072_000
        answer = client.patch("/api/v1/config", json={"retention_detection_metadata_seconds": longer_seconds})
        assert answer.status_code == 200, answer.text
        assert client.get("/api/v1/config").json()["retention"]["long_seconds"] == longer_seconds
