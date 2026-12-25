"""Housekeeping and ordinary drops stay short in the log."""

from __future__ import annotations

import logging

import pytest

from minimappr.api.stream_consumer import IngestStreamConsumer, StreamConsumerConfig
from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.core.housekeeping_log_line import describe_removed_data
from minimappr.core.pipeline_drop_summary import PipelineDropSummary
from tests.hot_path_release_gate import APP_STREAM_RECONNECT_LOG_MARKERS


@pytest.mark.asyncio
async def test_a_real_idle_cycle_logs_nothing_and_removed_rows_are_named(temp_storage, tmp_path) -> None:
    settings = Settings(
        db_path=temp_storage.db_path,
        snippet_dir=tmp_path / "snippets",
        large_artifact_dir=tmp_path / "artifacts",
        speech_audio_dir=tmp_path / "speech",
        object_recording_raw_root_dir=tmp_path / "raw",
        effector_snapshot_dir=tmp_path / "effectors",
    )
    summary = await CleanupService(settings=settings, storage=temp_storage).run_housekeeping_cycle()
    assert describe_removed_data(summary) is None

    summary["partial_cleanup"].update(snippet_files_deleted=3, file_delete_errors=1)
    summary["retention_cleanup"].update(track_updates=40)
    summary["transcripts_deleted"] = 2
    summary["snippet_orphan_sweep"].update(orphan_files_found=9, orphan_files_deleted=5)
    summary["effector_snapshots"].update(rows_deleted=1)
    assert describe_removed_data(summary) == (
        "snippet_files=3 track_updates=40 transcripts=2 snippet_orphan_files=5"
        " effector_snapshot_rows=1 delete_errors=1"
    )


def test_repeating_delete_errors_alone_do_not_log_a_line() -> None:
    assert describe_removed_data({"partial_cleanup": {"file_delete_errors": 4}}) is None


def test_ordinary_drops_are_counted_per_interval(caplog) -> None:
    now_seconds = [0.0]
    summary = PipelineDropSummary(300.0, clock=lambda: now_seconds[0])
    with caplog.at_level(logging.INFO, logger="minimappr.core.pipeline_drop_summary"):
        assert summary.count("localization", "low_energy") is True
        assert not any(summary.count("localization", "low_energy") for _ in range(9))
        summary.count("rules", "below_display_threshold")
        now_seconds[0] = 299.0
        summary.log_if_due()
        assert not caplog.records
        now_seconds[0] = 301.0
        summary.log_if_due()
        now_seconds[0] = 900.0
        summary.log_if_due()  # nothing dropped since: no line
    assert [record.message for record in caplog.records] == [
        "Pipeline drops in the last 301 s: localization low_energy=10, rules below_display_threshold=1"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("connection_error", [ConnectionError("lagged"), None])
async def test_the_release_gate_still_finds_the_stream_reconnect_messages(monkeypatch, caplog, connection_error) -> None:
    consumer = IngestStreamConsumer(
        config=StreamConsumerConfig(sidecar_base_url="http://127.0.0.1:1"), ingest_transport=None, coordinate_frame=None
    )

    async def connect_once() -> None:
        if connection_error is not None:
            raise connection_error

    async def stop_instead_of_waiting(_delay: float) -> None:
        consumer._running = False

    monkeypatch.setattr(consumer, "_connect_and_consume", connect_once)
    monkeypatch.setattr("minimappr.api.stream_consumer.asyncio.sleep", stop_instead_of_waiting)
    consumer._running = True
    with caplog.at_level(logging.INFO):
        await consumer._run_loop()
    expected_marker = APP_STREAM_RECONNECT_LOG_MARKERS[0 if connection_error is not None else 1]
    assert sum(expected_marker in record.message for record in caplog.records) == 1
