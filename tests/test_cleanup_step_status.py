"""A failing cleanup step is reported until it works again, and stops no other."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.models import NodeSpec, NodeType
from minimappr.storage.db import Storage

NOW_NS = time.time_ns()
ONE_MINUTE_NS = 60 * 10**9


@pytest.fixture
async def storage(tmp_path: Path):
    storage = Storage(tmp_path / "test.db")
    await storage.initialize()
    yield storage
    await storage.close()


@pytest.fixture
def service(storage: Storage, tmp_path: Path) -> CleanupService:
    settings = Settings(
        db_path=storage.db_path,
        snippet_dir=tmp_path / "snippets",
        speech_audio_dir=tmp_path / "speech",
        large_artifact_dir=tmp_path / "artifacts",
        effector_snapshot_dir=tmp_path / "stills",
        evidence_clip_dir=tmp_path / "evidence",
        object_recording_raw_root_dir=tmp_path / "raw",
        retention_policy_path=tmp_path / "policy.json",
    )
    return CleanupService(settings=settings, storage=storage)


async def test_a_failed_step_keeps_the_cycle_from_counting_as_completed(service, storage, monkeypatch) -> None:
    async def fail(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "delete_transcripts_older_than", fail)
        await service.run_housekeeping_cycle(now_ns=NOW_NS)
    status = service.housekeeping_status()
    assert status["last_cycle_completed_ns"] is None and status["last_cycle_finished_ns"] is not None
    transcripts = status["steps"]["transcript retention"]
    assert transcripts["is_failing"] and transcripts["last_error"] == "OSError: disk full"
    assert transcripts["last_error_ns"] >= NOW_NS and transcripts["last_success_ns"] is None
    row_retention = status["steps"]["row retention"]
    assert not row_retention["is_failing"] and row_retention["last_error"] is None and row_retention["last_success_ns"]

    await service.run_housekeeping_cycle(now_ns=NOW_NS + ONE_MINUTE_NS)
    status = service.housekeeping_status()
    transcripts = status["steps"]["transcript retention"]
    assert not transcripts["is_failing"] and transcripts["last_success_ns"] and transcripts["last_error"]
    assert status["last_cycle_completed_ns"] is not None


@pytest.mark.parametrize("step, target", [
    ("snippet orphan sweep", "minimappr.cleanup_service.run_snippet_orphan_sweep"),
    ("evidence clip orphan sweep", "minimappr.cleanup_service.run_evidence_orphan_sweep"),
])
async def test_a_failed_sweep_stays_reported_while_it_is_not_due(service, monkeypatch, step: str, target: str) -> None:
    async def fail(**kwargs):
        raise OSError("not mounted")

    with monkeypatch.context() as patch:
        patch.setattr(target, fail)
        await service.run_housekeeping_cycle(now_ns=NOW_NS)
    await service.run_housekeeping_cycle(now_ns=NOW_NS + ONE_MINUTE_NS)
    status = service.housekeeping_status()
    assert status["steps"][step]["is_failing"] and status["last_cycle_completed_ns"] is None
    await service.run_housekeeping_cycle(now_ns=NOW_NS + 7 * 86_400 * 10**9)
    status = service.housekeeping_status()
    assert not status["steps"][step]["is_failing"] and status["last_cycle_completed_ns"] is not None


async def test_one_failing_table_does_not_stop_the_tables_after_it(service, storage) -> None:
    node = NodeSpec(id="node", node_type=NodeType.POINT, position_m=(0.0, 0.0, 0.0), sensor_offsets_m=[(0.0, 0.0, 0.0)])
    await storage.upsert_node(node, last_seen_ns=1)
    async with storage.begin_batch():
        db = storage._require_db()
        await db.execute("INSERT INTO environment (id, node_id, timestamp_ns, metadata_json) VALUES ('old', 'node', 1, '{}')")
        await db.execute("ALTER TABLE bit_reports RENAME TO bit_reports_elsewhere")
    summary = await service.run_housekeeping_cycle(now_ns=NOW_NS)
    assert summary["retention_cleanup"]["environment"] == 1
    assert "no such table" in summary["retention_cleanup"]["failed_tables"]["bit_reports"]
    row_retention = service.housekeeping_status()["steps"]["row retention"]
    assert row_retention["is_failing"] and "bit_reports" in row_retention["last_error"]


async def test_a_broken_policy_is_named_in_the_status(service) -> None:
    service.settings.retention_policy_path.write_text("{", encoding="utf-8")
    await service.run_housekeeping_cycle(now_ns=NOW_NS)
    status = service.housekeeping_status()
    policy = status["steps"]["retention policy file"]
    assert policy["is_failing"] and str(service.settings.retention_policy_path) in policy["last_error"]
    assert status["last_cycle_completed_ns"] is None
    service.settings.retention_policy_path.write_text('{"rules": []}', encoding="utf-8")
    await service.run_housekeeping_cycle(now_ns=NOW_NS + ONE_MINUTE_NS)
    assert not any(step["is_failing"] for step in service.housekeeping_status()["steps"].values())
