"""Housekeeping must not keep ingest waiting, and must still decide correctly.

The timing gate is ``scripts/bench/housekeeping_stall_bench.py`` (60,000 rows).
Here: the properties that make it pass (nothing slow on the event loop or under
the write guard, no table scans) and the correctness that paging and unlocked
decisions put at risk.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import sys
import threading
from pathlib import Path

import pytest

from minimappr.classifiers.embedding_codec import QuantizedEmbedding
from minimappr.cleanup_policy import CleanupPolicy
from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.core.snippet_orphan_sweep import SnippetOrphanSweepConfig, run_snippet_orphan_sweep
from minimappr.storage import policy_retention_pass, retention_cleanup_store
from minimappr.storage.db import Storage
from minimappr.storage.housekeeping_indexes import HOUSEKEEPING_INDEXES
from minimappr.storage.retention_batching import SCAN_START, PolicyScanProgress
from tests.test_storage_file_ownership import NANOSECONDS_PER_SECOND, NOW_NS, _insert_detection_with_snippet

BENCH_PATH = Path(__file__).parents[1] / "scripts" / "bench" / "housekeeping_stall_bench.py"
RECENT_NS = NOW_NS - NANOSECONDS_PER_SECOND


@pytest.fixture
async def storage(tmp_path: Path):
    instance = Storage(tmp_path / "housekeeping.db")
    await instance.initialize()
    try:
        yield instance
    finally:
        await instance.close()


def _settings(storage: Storage, tmp_path: Path, **overrides) -> Settings:
    return Settings(
        db_path=storage.db_path,
        snippet_dir=tmp_path / "snippets",
        large_artifact_dir=tmp_path / "artifacts",
        retention_policy_path=tmp_path / "policy.json",
        effector_snapshot_dir=tmp_path / "effector",
        object_recording_raw_root_dir=tmp_path / "raw",
        speech_audio_dir=tmp_path / "speech",
        # Rows outlive their audio, so only the policy pass is at work.
        retention_detection_metadata_seconds=10**10,
        retention_long_seconds=10**10,
        **overrides,
    )


def _one_minute_policy() -> CleanupPolicy:
    return CleanupPolicy.from_dict(
        {"defaults": {"snippet_max_age_seconds": 60, "artifact_max_age_seconds": 60}},
        default_snippet_max_age_seconds=60,
        default_artifact_max_age_seconds=60,
    )


async def _execute(storage: Storage, sql: str, params: tuple = ()) -> None:
    await storage._require_db().execute(sql, params)
    await storage._require_db().commit()


async def _policy_page(storage: Storage, progress: PolicyScanProgress, **kwargs) -> dict[str, int]:
    return await storage.cleanup_policy_managed_files(
        now_ns=NOW_NS, policy=_one_minute_policy(), progress=progress, **kwargs
    )


# ── nothing slow on the loop or under the guard ─────────────────────────────


@pytest.mark.asyncio
async def test_policy_is_evaluated_off_the_loop_and_without_the_write_guard(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    await _insert_detection_with_snippet(storage, tmp_path, "det-a", timestamp_ns=1)
    seen: list[tuple[bool, bool]] = []
    resolve = CleanupPolicy.resolve_for_context

    def recording_resolve(self, context):
        seen.append((threading.current_thread() is threading.main_thread(), storage._write_lock.locked()))
        return resolve(self, context)

    monkeypatch.setattr(CleanupPolicy, "resolve_for_context", recording_resolve)
    await CleanupService(settings=_settings(storage, tmp_path), storage=storage).run_housekeeping_cycle(now_ns=NOW_NS)
    assert seen and all(entry == (False, False) for entry in seen)


@pytest.mark.asyncio
async def test_an_idle_cycle_never_opens_a_write_transaction(storage: Storage, tmp_path: Path, monkeypatch) -> None:
    await _insert_detection_with_snippet(storage, tmp_path, "det-a", timestamp_ns=RECENT_NS)
    service = CleanupService(settings=_settings(storage, tmp_path), storage=storage)
    await service.run_housekeeping_cycle(now_ns=NOW_NS)  # runs the hourly SQLite maintenance

    def refuse(*_args, **_kwargs):
        raise AssertionError("idle housekeeping opened a write transaction")

    monkeypatch.setattr(storage, "begin_batch", refuse)
    changes_before = storage._require_db().total_changes
    summary = await service.run_housekeeping_cycle(now_ns=NOW_NS + 1)
    assert "error" not in summary["recording_objects"] and "error" not in summary["effector_snapshots"]
    assert storage._require_db().total_changes == changes_before


@pytest.mark.asyncio
async def test_row_deletes_release_the_guard_between_batches(storage: Storage) -> None:
    db = storage._require_db()
    await db.executemany(
        "INSERT INTO pings (id, timestamp_ns, ping_type, retention_tier, metadata_json)"
        " VALUES (?, 1, 'a', 'short', '{}')",
        [(f"ping-{index}",) for index in range(250)],
    )
    await db.commit()
    begin_batch, batches = storage.begin_batch, []

    def counting_begin_batch(**kwargs):
        batches.append(1)
        return begin_batch(**kwargs)

    storage.begin_batch = counting_begin_batch
    summary = await storage.cleanup_retention(
        now_ns=NOW_NS, tier_ttls_seconds={}, operational_ttls_seconds={"pings": 1}
    )
    assert summary["pings"] == 250
    assert len(batches) == 3


@pytest.mark.asyncio
async def test_the_log_is_written_back_off_the_shared_connection_without_the_guard(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    await _insert_detection_with_snippet(storage, tmp_path, "det-a", timestamp_ns=1)
    checkpoint, seen = policy_retention_pass.checkpoint_wal_passively, []

    def recording_checkpoint(db_path: Path) -> None:
        seen.append((threading.current_thread() is threading.main_thread(), storage._write_lock.locked()))
        checkpoint(db_path)

    monkeypatch.setattr(policy_retention_pass, "checkpoint_wal_passively", recording_checkpoint)
    await storage.cleanup_policy_managed_files(now_ns=NOW_NS, policy=_one_minute_policy())
    assert seen == [(False, False)]
    with sqlite3.connect(storage.db_path) as connection:
        _busy, log_pages, written_back = connection.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
    assert log_pages == written_back


@pytest.mark.asyncio
async def test_indexes_migrate_onto_an_existing_database_and_are_used(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    first = Storage(db_path)
    await first.initialize()
    await first.close()
    with sqlite3.connect(db_path) as connection:
        for name, _table, _columns in HOUSEKEEPING_INDEXES:
            connection.execute(f"DROP INDEX {name}")

    reopened = Storage(db_path)
    await reopened.initialize()

    async def plan(sql: str, params: tuple) -> str:
        rows = await reopened._require_db().execute_fetchall(f"EXPLAIN QUERY PLAN {sql}", params)
        return " | ".join(str(row[-1]) for row in rows)

    try:
        reference_lookup = await plan("SELECT 1 FROM detections WHERE snippet_path IN (?, ?)", ("a", "b"))
        assert "idx_detections_snippet_path" in reference_lookup
        page = await plan(policy_retention_pass._SNIPPETS.page_sql(), (*SCAN_START, 100))
        assert "idx_detections_snippet_path" in page and "SCAN d" not in page and "TEMP B-TREE" not in page
        for table in (policy_retention_pass._SNIPPETS, policy_retention_pass._ARTIFACTS):
            release = await plan(table.release_sql(1), (None,) * len(table.decision_inputs))
            assert "SCAN d " not in f"{release} " and "SCAN la" not in release
        for table, where_sql in (
            ("observations", "retention_tier = 'short' AND created_ns <= 1"),
            *((table, sql.replace("?", "1")) for _key, table, sql in retention_cleanup_store._OPERATIONAL_TTL_PREDICATES),
        ):
            assert "SEARCH" in await plan(f"SELECT 1 FROM {table} WHERE {where_sql} LIMIT 1", ())
    finally:
        await reopened.close()


# ── paging ──────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_pages_cover_every_row_then_start_over(storage: Storage, tmp_path: Path) -> None:
    files = [
        await _insert_detection_with_snippet(storage, tmp_path, f"det-{index:02d}", timestamp_ns=1)
        for index in range(25)
    ]
    progress = PolicyScanProgress(rows_per_call=10)
    cleared = [(await _policy_page(storage, progress))["snippet_records_cleared"] for _ in range(3)]
    assert cleared == [10, 10, 5]
    assert not any(path.exists() for path in files)
    assert progress.snippet_position == SCAN_START and progress.snippet_passes_completed == 1


@pytest.mark.asyncio
async def test_callers_without_progress_get_a_full_pass(storage: Storage, tmp_path: Path) -> None:
    for index in range(120):  # more than one internal batch
        await _insert_detection_with_snippet(storage, tmp_path, f"det-{index:03d}", timestamp_ns=1)
    policy = _one_minute_policy()
    dry = await storage.cleanup_policy_managed_files(now_ns=NOW_NS, policy=policy, dry_run=True)
    assert dry["snippet_records_cleared"] == dry["snippet_files_deleted"] == 120
    summary = await storage.cleanup_policy_managed_files(now_ns=NOW_NS, policy=policy)
    assert summary == dry


@pytest.mark.asyncio
async def test_a_dry_run_does_not_move_the_position(storage: Storage, tmp_path: Path) -> None:
    for index in range(4):
        await _insert_detection_with_snippet(storage, tmp_path, f"det-{index}", timestamp_ns=1)
    service = CleanupService(
        settings=_settings(storage, tmp_path, retention_policy_rows_per_cycle=2), storage=storage
    )
    dry = await service.run_housekeeping_cycle(now_ns=NOW_NS, dry_run=True)
    assert dry["partial_cleanup"]["snippet_records_cleared"] == 4
    assert service._policy_scan_progress == PolicyScanProgress(rows_per_call=2)

    progress = PolicyScanProgress(rows_per_call=2)
    await _policy_page(storage, progress, dry_run=True)
    assert progress == PolicyScanProgress(rows_per_call=2)


@pytest.mark.asyncio
async def test_rows_added_removed_or_changed_between_pages_are_not_skipped(storage: Storage, tmp_path: Path) -> None:
    async def insert(name: str, timestamp_ns: int) -> Path:
        return await _insert_detection_with_snippet(storage, tmp_path, name, timestamp_ns=timestamp_ns)

    behind = await insert("det-b", RECENT_NS)
    await insert("det-c", RECENT_NS)
    ahead = [await insert(name, 1) for name in ("det-f", "det-g", "det-h")]
    progress = PolicyScanProgress(rows_per_call=2)
    await _policy_page(storage, progress)  # judged det-b and det-c

    # Everything at or before the position vanishes, ages or is inserted there.
    await _execute(storage, "DELETE FROM detections WHERE id = 'det-c'")
    await _execute(storage, "UPDATE detections SET timestamp_ns = 1 WHERE id = 'det-b'")
    inserted_behind = await insert("det-a", 1)

    await _policy_page(storage, progress)
    await _policy_page(storage, progress)
    assert not any(path.exists() for path in ahead)
    await _policy_page(storage, progress)
    assert not behind.exists() and not inserted_behind.exists()


@pytest.mark.asyncio
async def test_rows_sharing_one_path_across_a_page_boundary_are_all_released(storage: Storage, tmp_path: Path) -> None:
    snippet = await _insert_detection_with_snippet(storage, tmp_path, "det-a", timestamp_ns=1)
    for name in ("det-b", "det-c"):
        await _insert_detection_with_snippet(storage, tmp_path, name, timestamp_ns=1)
        await _execute(storage, "UPDATE detections SET snippet_path = ? WHERE id = ?", (str(snippet), name))
    progress = PolicyScanProgress(rows_per_call=1)
    for expected_file_left in (True, True, False):
        assert (await _policy_page(storage, progress))["snippet_records_cleared"] == 1
        assert snippet.exists() is expected_file_left


# ── decisions made without the lock ─────────────────────────────────────────

_INSERT_ALERT = (
    "INSERT INTO alerts (id, timestamp_ns, detection_id, destination, priority, status, updated_ns, payload_json)"
    " VALUES ('alr', 1, 'det-changed', 'ws', 'info', 'new', 1, '{}')"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "concurrent_change",
    [
        "UPDATE detections SET label = 'coyote' WHERE id = 'det-changed'",
        "UPDATE detections SET label_confidence = 0.99 WHERE id = 'det-changed'",
        "UPDATE detections SET review_state = 'confirmed' WHERE id = 'det-changed'",
        "UPDATE detections SET retention_tier = 'permanent' WHERE id = 'det-changed'",
        "UPDATE detections SET timestamp_ns = 2 WHERE id = 'det-changed'",
        """UPDATE detections SET feature_summary_json = '{"winner_member": "x"}' WHERE id = 'det-changed'""",
        _INSERT_ALERT,
    ],
)
async def test_a_row_changed_after_the_decision_keeps_its_audio(
    storage: Storage, tmp_path: Path, monkeypatch, concurrent_change: str
) -> None:
    changed = await _insert_detection_with_snippet(storage, tmp_path, "det-changed", timestamp_ns=1)
    unchanged = await _insert_detection_with_snippet(storage, tmp_path, "det-same", timestamp_ns=1)
    embedding = QuantizedEmbedding(model="m", prep_version="1", dim=2, scale=1.0, codes=b"\x01\x02")
    for detection_id in ("det-changed", "det-same"):
        await storage.upsert_detection_embedding(
            detection_id=detection_id, embedding=embedding, modality=None, created_ns=1
        )
    release = storage._release_rows_if_unchanged

    async def change_then_release(table, expired):
        if expired and table is policy_retention_pass._SNIPPETS:
            # A second connection, like the API process.
            with sqlite3.connect(storage.db_path) as other_process:
                other_process.execute(concurrent_change)
        return await release(table, expired)

    monkeypatch.setattr(storage, "_release_rows_if_unchanged", change_then_release)
    summary = await storage.cleanup_policy_managed_files(now_ns=NOW_NS, policy=_one_minute_policy())
    assert summary["snippet_records_cleared"] == summary["snippet_files_deleted"] == 1
    assert changed.exists() and not unchanged.exists()
    assert (await storage.get_detection("det-changed"))["snippet_path"] == str(changed)
    assert await storage.get_detection_embedding("det-changed") is not None
    assert await storage.get_detection_embedding("det-same") is None


@pytest.mark.asyncio
async def test_an_artifact_whose_detection_was_relabelled_is_kept(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    await _insert_detection_with_snippet(storage, tmp_path, "det-a", timestamp_ns=RECENT_NS)
    paths = {}
    for source in ("det-a", None):
        paths[source] = tmp_path / f"{source}.bin"
        paths[source].write_bytes(b"x")
        await storage.insert_large_artifact(
            artifact_type="clip", path=str(paths[source]), retention_tier="experiment", source_detection_id=source,
            source_track_id=None, created_ns=1, expires_ns=None,
        )
    release = storage._release_rows_if_unchanged

    async def relabel_then_release(table, expired):
        if table is policy_retention_pass._ARTIFACTS:
            await _execute(storage, "UPDATE detections SET label = 'coyote' WHERE id = 'det-a'")
        return await release(table, expired)

    monkeypatch.setattr(storage, "_release_rows_if_unchanged", relabel_then_release)
    summary = await storage.cleanup_policy_managed_files(now_ns=NOW_NS, policy=_one_minute_policy())
    assert summary["artifact_rows_deleted"] == 1
    assert paths["det-a"].exists() and not paths[None].exists()


@pytest.mark.asyncio
async def test_an_edited_policy_file_applies_without_a_restart(storage: Storage, tmp_path: Path) -> None:
    # The live server's rule: above the built-in alert rule (priority 10000).
    keep_coyotes = {
        "version": 1,
        "rules": [
            {"id": "keep-coyote", "priority": 20000, "match": {"label": "coyote"},
             "actions": {"snippet_max_age_seconds": 180 * 86400}}
        ],
    }
    old_ns = NOW_NS - 100 * 86400 * NANOSECONDS_PER_SECOND
    coyote = await _insert_detection_with_snippet(storage, tmp_path, "det-coyote", timestamp_ns=old_ns, label="coyote")
    other = await _insert_detection_with_snippet(storage, tmp_path, "det-other", timestamp_ns=old_ns)
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(keep_coyotes))
    service = CleanupService(settings=_settings(storage, tmp_path), storage=storage)
    await service.run_housekeeping_cycle(now_ns=NOW_NS)
    assert coyote.exists() and not other.exists()

    policy_path.unlink()
    await service.run_housekeeping_cycle(now_ns=NOW_NS)
    assert not coyote.exists()


# ── orphan sweep ────────────────────────────────────────────────────────────


def _old_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    old = NOW_NS / NANOSECONDS_PER_SECOND - 2 * SnippetOrphanSweepConfig().orphan_grace_seconds
    os.utime(path, (old, old))
    return path


@pytest.mark.asyncio
async def test_orphan_sweep_runs_hourly(storage: Storage, tmp_path: Path) -> None:
    service = CleanupService(settings=_settings(storage, tmp_path), storage=storage)
    (tmp_path / "snippets").mkdir()
    ran = []
    for elapsed_seconds in (0, 17, 3599, 3600):
        summary = await service.run_housekeeping_cycle(now_ns=NOW_NS + elapsed_seconds * NANOSECONDS_PER_SECOND)
        ran.append(summary["snippet_orphan_sweep"] is not None)
    assert ran == [True, False, False, True]


@pytest.mark.asyncio
async def test_orphan_sweep_deletes_nothing_when_the_reference_list_is_cut_short(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    orphan = _old_file(tmp_path / "snippets" / "det-orphan.wav")
    pages = storage.iter_detection_snippet_path_pages

    async def failing_pages():
        async for page in pages():
            yield page
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(storage, "iter_detection_snippet_path_pages", failing_pages)
    summary = await CleanupService(
        settings=_settings(storage, tmp_path), storage=storage
    ).run_housekeeping_cycle(now_ns=NOW_NS)
    assert "OperationalError" in summary["snippet_orphan_sweep"]["error"]
    assert orphan.exists()


@pytest.mark.asyncio
async def test_orphan_sweep_spares_a_file_whose_row_lands_while_it_runs(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    late = _old_file(tmp_path / "snippets" / "det-late.wav")
    orphan = _old_file(tmp_path / "snippets" / "det-orphan.wav")
    pages = storage.iter_detection_snippet_path_pages

    async def pages_then_insert():
        async for page in pages():
            yield page
        await _insert_detection_with_snippet(storage, tmp_path, "det-late", timestamp_ns=1)
        _old_file(late)  # so that only the last lookup can save it

    monkeypatch.setattr(storage, "iter_detection_snippet_path_pages", pages_then_insert)
    result = await run_snippet_orphan_sweep(
        settings=_settings(storage, tmp_path), storage=storage, now_ns=NOW_NS, dry_run=False
    )
    assert result.orphan_files_deleted == 1
    assert late.exists() and not orphan.exists()


@pytest.mark.asyncio
async def test_reference_pages_list_every_path_once_the_page_limit_is_exceeded(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    paths = {
        str(await _insert_detection_with_snippet(storage, tmp_path, f"det-{index}", timestamp_ns=1))
        for index in range(7)
    }
    monkeypatch.setattr(
        retention_cleanup_store, "RETENTION_BATCHES", type(retention_cleanup_store.RETENTION_BATCHES)(
            snippet_paths_per_page=3
        )
    )
    pages = [page async for page in storage.iter_detection_snippet_path_pages()]
    assert [len(page) for page in pages] == [3, 3, 1]
    assert {path for page in pages for path in page} == paths


# ── diagnostics ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_housekeeping_status_reports_the_cycle_time(storage: Storage, tmp_path: Path) -> None:
    service = CleanupService(settings=_settings(storage, tmp_path), storage=storage)
    assert service.housekeeping_status()["last_cycle_seconds"] is None
    await service.run_housekeeping_cycle(now_ns=NOW_NS)
    status = service.housekeeping_status()
    assert status["last_cycle_seconds"] > 0.0 and status["last_cycle_completed_ns"] is not None
    assert status["full_policy_passes_completed"] == 1


# ── the bench itself, small ─────────────────────────────────────────────────


@pytest.fixture
def bench():
    spec = importlib.util.spec_from_file_location("housekeeping_stall_bench", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def _small_bench_config(bench, **overrides):
    return bench.BenchConfig(rows=3000, aged_out_rows=60, orphan_files=20, quiet_seconds=0.2, **overrides)


@pytest.mark.parametrize("second_writer", [False, True])
def test_simulated_node_loses_nothing_on_a_small_database(bench, tmp_path: Path, second_writer: bool) -> None:
    result = bench.run_bench(_small_bench_config(bench, second_writer=second_writer), tmp_path)
    assert result.frames_sent > 0 and result.frames_lost == result.frames_not_stored == 0
    assert result.expired_files_left == 0
    assert result.kept_files > 2000 and result.kept_files_lost == result.kept_rows_lost == 0
    assert (result.second_writer_commits > 0) is second_writer


def test_the_bench_notices_audio_deleted_too_early(bench, tmp_path: Path, monkeypatch) -> None:
    # A policy that ignores alerts and labels: everything old goes.
    monkeypatch.setattr(
        CleanupService, "load_policy", lambda self, policy_path=None: _one_minute_policy()
    )
    result = bench.run_bench(_small_bench_config(bench), tmp_path)
    assert result.kept_files_lost > 0 and result.kept_rows_lost > 0
    assert any("kept audio lost" in failure for failure in result.failures)
