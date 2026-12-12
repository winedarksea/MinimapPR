"""Files owned by storage rows: nothing orphaned, nothing over-deleted.

Covers the storage-hygiene batch: literal LIKE matching for session artifacts,
FK indexes on columns referencing detections, files unlinked after the write
guard is released, training-example files deleted with their detection, the
reporting-window dedupe unlinking what it deletes, the snippet orphan sweep,
assembly discarding a snippet whose row never landed, per-tier row TTLs, and
the ground-truth PATCH keeping ``source_node_id``.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from minimappr.cleanup_policy import CleanupPolicy
from minimappr.cleanup_service import CleanupService, retention_tier_row_ttls_seconds
from minimappr.config import Settings
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.core.snippet_orphan_sweep import SnippetOrphanSweepConfig, run_snippet_orphan_sweep
from minimappr.models import DetectionEvent
from minimappr.storage import retention_cleanup_store
from minimappr.storage.detection_foreign_key_indexes import DETECTION_FOREIGN_KEY_INDEXES
from minimappr.storage.db import Storage
from minimappr.storage.like_pattern import escape_like_literal
from tests.test_detection_embeddings import _assemble_once

NANOSECONDS_PER_SECOND = 1_000_000_000
NOW_NS = 2_000_000_000 * NANOSECONDS_PER_SECOND


def _detection(detection_id: str, *, timestamp_ns: int, **overrides) -> DetectionEvent:
    return DetectionEvent(
        id=detection_id,
        timestamp_ns=timestamp_ns,
        position_m=(0.0, 0.0, 0.0),
        confidence=0.7,
        gdop=1.5,
        label=overrides.pop("label", "house sparrow"),
        label_category="wildlife",
        label_confidence=0.8,
        reference_sensor="node-a:ch0",
        **overrides,
    )


async def _insert_detection_with_snippet(
    storage: Storage, tmp_path: Path, detection_id: str, *, timestamp_ns: int, tier: str = "short", **overrides
) -> Path:
    snippet = tmp_path / "snippets" / f"{detection_id}.wav"
    snippet.parent.mkdir(parents=True, exist_ok=True)
    snippet.write_bytes(b"wav")
    await storage.insert_detection(
        detection=_detection(detection_id, timestamp_ns=timestamp_ns, snippet_path=str(snippet), **overrides),
        snippet_path=str(snippet),
        snippet_expires_ns=None,
        retention_tier=tier,
    )
    return snippet


@pytest.fixture
async def storage(tmp_path: Path):
    instance = Storage(tmp_path / "ownership.db")
    await instance.initialize()
    try:
        yield instance
    finally:
        await instance.close()


# ── 1. literal LIKE ──────────────────────────────────────────────────────────


def test_escape_like_literal_escapes_wildcards_and_the_escape_character() -> None:
    assert escape_like_literal("a%b_c\\d") == "a\\%b\\_c\\\\d"


@pytest.mark.asyncio
async def test_session_artifact_delete_matches_the_session_id_literally(storage: Storage) -> None:
    for session_id in ("abc", "a_c", "100%"):
        await storage.insert_large_artifact_for_session(
            session_id=session_id, artifact_type="iamf", iamf_path=f"/tmp/{session_id}.iamf", created_ns=1
        )

    async def remaining_sessions() -> set[str]:
        rows = await (await storage._require_db().execute("SELECT metadata_json FROM large_artifacts")).fetchall()
        return {row[0] for row in rows}

    await storage.delete_large_artifacts_for_session("%")
    assert len(await remaining_sessions()) == 3
    await storage.delete_large_artifacts_for_session("a_c")
    remaining = await remaining_sessions()
    assert len(remaining) == 2 and not any('"a_c"' in metadata for metadata in remaining)
    await storage.delete_large_artifacts_for_session("100%")
    assert len(await remaining_sessions()) == 1


# ── 2. FK indexes ────────────────────────────────────────────────────────────


async def _index_names(storage: Storage) -> set[str]:
    rows = await (
        await storage._require_db().execute("SELECT name FROM sqlite_master WHERE type = 'index'")
    ).fetchall()
    return {row[0] for row in rows}


@pytest.mark.asyncio
async def test_detection_foreign_key_indexes_exist_and_migrate_onto_an_existing_db(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    first = Storage(db_path)
    await first.initialize()
    expected = {name for name, _table, _column in DETECTION_FOREIGN_KEY_INDEXES}
    assert expected <= await _index_names(first)
    await first.close()

    # Simulate a DB created before the indexes existed.
    with sqlite3.connect(db_path) as connection:
        for name in expected:
            connection.execute(f"DROP INDEX {name}")

    reopened = Storage(db_path)
    await reopened.initialize()
    try:
        assert expected <= await _index_names(reopened)
        plan = await (
            await reopened._require_db().execute(
                "EXPLAIN QUERY PLAN SELECT 1 FROM alerts WHERE detection_id = ?", ("det-x",)
            )
        ).fetchall()
        assert any("idx_alerts_detection_id" in str(row[-1]) for row in plan)
    finally:
        await reopened.close()


# ── 4 + 5. unlink outside the guard; training files go with the detection ───


@pytest.mark.asyncio
async def test_retention_unlinks_after_releasing_the_write_guard(storage: Storage, tmp_path: Path, monkeypatch) -> None:
    await _insert_detection_with_snippet(storage, tmp_path, "det-old", timestamp_ns=NOW_NS - 100 * NANOSECONDS_PER_SECOND)
    lock_held_during_unlink: list[bool] = []
    real_unlink = retention_cleanup_store.unlink_file_paths

    def recording_unlink(paths, **kwargs):
        lock_held_during_unlink.append(storage._write_lock.locked())
        return real_unlink(paths, **kwargs)

    monkeypatch.setattr(retention_cleanup_store, "unlink_file_paths", recording_unlink)
    await storage.cleanup_retention(now_ns=NOW_NS, tier_ttls_seconds={"short": 1})
    await storage.cleanup_expired_snippets(NOW_NS)
    await storage.cleanup_policy_managed_files(
        now_ns=NOW_NS, policy=CleanupPolicy.from_file(
            tmp_path / "missing.json", default_snippet_max_age_seconds=1, default_artifact_max_age_seconds=1
        )
    )
    assert lock_held_during_unlink and not any(lock_held_during_unlink)


@pytest.mark.asyncio
async def test_aged_out_detection_takes_its_training_example_files(storage: Storage, tmp_path: Path) -> None:
    snippet = await _insert_detection_with_snippet(
        storage, tmp_path, "det-promoted", timestamp_ns=NOW_NS - 100 * NANOSECONDS_PER_SECOND
    )
    training_dir = tmp_path / "training"
    training_dir.mkdir()
    example_files = {name: training_dir / f"det-promoted.{name}" for name in ("wav", "json", "npy")}
    for path in example_files.values():
        path.write_bytes(b"x")
    await storage.upsert_training_example(
        detection_id="det-promoted",
        label="house sparrow",
        label_category="wildlife",
        example_kind="positive",
        audio_path=str(example_files["wav"]),
        manifest_path=str(example_files["json"]),
        embedding_path=str(example_files["npy"]),
        created_ns=1,
        updated_ns=1,
    )

    summary = await storage.cleanup_retention(now_ns=NOW_NS, tier_ttls_seconds={"short": 1})

    assert summary["detections"] == 1 and summary["file_delete_errors"] == 0
    assert await storage.get_training_example("det-promoted") is None
    assert not snippet.exists()
    assert not any(path.exists() for path in example_files.values())


@pytest.mark.asyncio
async def test_unlink_failure_is_counted_not_raised(storage: Storage, tmp_path: Path) -> None:
    # A non-empty directory at the snippet path makes unlink fail.
    blocked = tmp_path / "snippets" / "det-blocked.wav"
    blocked.mkdir(parents=True)
    (blocked / "child").write_bytes(b"x")
    await storage.insert_detection(
        detection=_detection("det-blocked", timestamp_ns=NOW_NS - 100 * NANOSECONDS_PER_SECOND),
        snippet_path=str(blocked),
        snippet_expires_ns=None,
        retention_tier="short",
    )
    summary = await storage.cleanup_retention(now_ns=NOW_NS, tier_ttls_seconds={"short": 1})
    assert summary["detections"] == 1
    assert summary["file_delete_errors"] == 1


# ── 6. reporting-window dedupe, orphan sweep, assembly write order ───────────


@pytest.mark.asyncio
async def test_reporting_window_dedupe_unlinks_the_deleted_rows_snippets(tmp_path: Path) -> None:
    db_path = tmp_path / "dedupe.db"
    first = Storage(db_path)
    await first.initialize()
    window = {"report_window_start_ns": 1_000, "report_window_end_ns": 2_000}
    kept = await _insert_detection_with_snippet(first, tmp_path, "det-newer", timestamp_ns=1_500, **window)
    await first.close()
    # A duplicate canonical row, as written before the unique index existed.
    older_snippet = tmp_path / "snippets" / "det-older.wav"
    older_snippet.write_bytes(b"wav")
    with sqlite3.connect(db_path) as connection:
        connection.execute("DROP INDEX uq_detections_reporting_window_canonical")
        connection.execute("CREATE TEMP TABLE duplicate AS SELECT * FROM detections WHERE id = 'det-newer'")
        connection.execute(
            "UPDATE duplicate SET id = 'det-older', timestamp_ns = 1200, snippet_path = ?, event_id = 'evt-older'",
            (str(older_snippet),),
        )
        connection.execute("INSERT INTO detections SELECT * FROM duplicate")

    reopened = Storage(db_path)
    await reopened.initialize()
    try:
        assert await reopened.get_detection("det-older") is None
        assert await reopened.get_detection("det-newer") is not None
        assert not older_snippet.exists()
        assert kept.exists()
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_snippet_orphan_sweep_deletes_only_old_unreferenced_assembler_files(
    storage: Storage, tmp_path: Path
) -> None:
    referenced = await _insert_detection_with_snippet(storage, tmp_path, "det-kept", timestamp_ns=1)
    snippet_dir = referenced.parent
    old_orphan = snippet_dir / "det-orphan.wav"
    young_orphan = snippet_dir / "det-young.wav"
    foreign_file = snippet_dir / "notes.wav"
    for path in (old_orphan, young_orphan, foreign_file):
        path.write_bytes(b"x")
    grace = SnippetOrphanSweepConfig().orphan_grace_seconds
    old_mtime_s = NOW_NS / NANOSECONDS_PER_SECOND - 2 * grace
    for path in (referenced, old_orphan, foreign_file):
        os.utime(path, (old_mtime_s, old_mtime_s))
    os.utime(young_orphan, (NOW_NS / NANOSECONDS_PER_SECOND, NOW_NS / NANOSECONDS_PER_SECOND))
    settings = Settings(db_path=storage.db_path, snippet_dir=snippet_dir)

    dry = await run_snippet_orphan_sweep(settings=settings, storage=storage, now_ns=NOW_NS, dry_run=True)
    assert dry.orphan_files_found == 1 and dry.orphan_files_deleted == 0 and old_orphan.exists()

    result = await run_snippet_orphan_sweep(settings=settings, storage=storage, now_ns=NOW_NS, dry_run=False)
    assert result.orphan_files_found == 1 and result.orphan_files_deleted == 1
    assert not old_orphan.exists()
    assert referenced.exists() and young_orphan.exists() and foreign_file.exists()


@pytest.mark.asyncio
async def test_housekeeping_runs_the_snippet_orphan_sweep(storage: Storage, tmp_path: Path) -> None:
    settings = Settings(
        db_path=storage.db_path,
        snippet_dir=tmp_path / "snippets",
        large_artifact_dir=tmp_path / "artifacts",
        retention_policy_path=tmp_path / "missing-policy.json",
    )
    summary = await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(now_ns=NOW_NS)
    assert summary["snippet_orphan_sweep"]["snippet_dir_present"] is False


@pytest.mark.asyncio
async def test_assembly_discards_the_snippet_when_the_row_insert_fails(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    async def failing_insert(**_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(storage, "insert_detection", failing_insert)
    with pytest.raises(sqlite3.OperationalError):
        await _assemble_once(tmp_path, storage, monkeypatch, snippet_retention_seconds=3600.0)
    assert list((tmp_path / "snippets").glob("*.wav")) == []


@pytest.mark.asyncio
async def test_assembly_discards_the_snippet_when_the_updated_row_vanished(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    first = await _assemble_once(tmp_path, storage, monkeypatch, snippet_retention_seconds=3600.0)
    existing = await storage.get_detection(first.detection.id)
    assert Path(existing["snippet_path"]).exists()
    await storage._require_db().execute("DELETE FROM detections WHERE id = ?", (first.detection.id,))
    await storage._require_db().commit()

    upgraded = await _assemble_once(
        tmp_path, storage, monkeypatch, snippet_retention_seconds=3600.0, existing_detection=existing
    )
    assert not Path(upgraded.detection.snippet_path).exists()


@pytest.mark.asyncio
async def test_assembly_keeps_the_existing_rows_snippet_when_an_update_fails(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    first = await _assemble_once(tmp_path, storage, monkeypatch, snippet_retention_seconds=3600.0)
    existing = await storage.get_detection(first.detection.id)

    async def failing_update(**_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(storage, "update_detection", failing_update)
    with pytest.raises(sqlite3.OperationalError):
        await _assemble_once(
            tmp_path, storage, monkeypatch, snippet_retention_seconds=3600.0, existing_detection=existing
        )
    # The row still points at this path; deleting it would leave the row dangling.
    assert Path(existing["snippet_path"]).exists()


# ── 8. per-tier row TTLs ─────────────────────────────────────────────────────


def test_each_retention_tier_maps_to_its_own_setting() -> None:
    settings = Settings(
        retention_ephemeral_seconds=11,
        retention_detection_metadata_seconds=22,
        retention_long_seconds=33,
        retention_experiment_seconds=44,
    )
    assert retention_tier_row_ttls_seconds(settings) == {"ephemeral": 11, "short": 22, "long": 33, "experiment": 44}


def test_long_tier_may_not_expire_before_short_tier_rows() -> None:
    with pytest.raises(ValueError, match="retention_long_seconds"):
        Settings(retention_long_seconds=10, retention_detection_metadata_seconds=20)
    assert Settings(retention_long_seconds=-1).retention_long_seconds == -1


@pytest.mark.asyncio
async def test_housekeeping_expires_ephemeral_rows_on_their_own_ttl(storage: Storage, tmp_path: Path) -> None:
    age_ns = 1_000 * NANOSECONDS_PER_SECOND
    await _insert_detection_with_snippet(storage, tmp_path, "det-ephemeral", timestamp_ns=NOW_NS - age_ns, tier="ephemeral")
    await _insert_detection_with_snippet(storage, tmp_path, "det-short", timestamp_ns=NOW_NS - age_ns, tier="short")
    settings = Settings(
        db_path=storage.db_path,
        snippet_dir=tmp_path / "snippets",
        large_artifact_dir=tmp_path / "artifacts",
        retention_policy_path=tmp_path / "missing-policy.json",
        retention_ephemeral_seconds=900,
    )
    await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(now_ns=NOW_NS)
    assert await storage.get_detection("det-ephemeral") is None
    assert await storage.get_detection("det-short") is not None


# ── 10. ground-truth PATCH ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ground_truth_update_persists_source_node_id(storage: Storage, tmp_path: Path) -> None:
    await storage.upsert_capture_session(
        CaptureSessionRecord(
            session_id="cal-1",
            state=CaptureState.COMPLETED,
            stream_key="calibration",
            range_lease_id=None,
            start_time_ns=1,
            end_time_ns=2,
            first_frame_pts_ns=None,
            work_dir=tmp_path / "cal-1",
            video_path=None,
            ambix_path=None,
            iamf_path=None,
            youtube_path=None,
            error=None,
            capture_kind="calibration",
        )
    )
    event = await storage.insert_calibration_ground_truth(
        session_id="cal-1", label="clap", label_category="test", lat=1.0, lon=2.0, alt_m=0.0,
        start_ns=1, end_ns=2, source_node_id="node-a",
    )
    updated = await storage.update_calibration_ground_truth(event["id"], {"source_node_id": "node-b"})
    assert updated["source_node_id"] == "node-b"


# ── review follow-ups: deferred-unlink race, dry run, scan robustness ───────


async def _expire_snippet_with_concurrent_upgrade(storage: Storage, tmp_path: Path, monkeypatch, upgrade) -> Path:
    """Expire det-up's snippet; ``upgrade`` runs between the commit and the unlink."""
    snippet = await _insert_detection_with_snippet(storage, tmp_path, "det-up", timestamp_ns=1)
    await storage._require_db().execute("UPDATE detections SET snippet_expires_ns = 1 WHERE id = 'det-up'")
    await storage._require_db().commit()
    real_unlink_released = storage._unlink_released_paths

    async def upgrade_then_unlink(paths, **kwargs):
        await upgrade(snippet)
        return await real_unlink_released(paths, **kwargs)

    monkeypatch.setattr(storage, "_unlink_released_paths", upgrade_then_unlink)
    assert await storage.cleanup_expired_snippets(NOW_NS) == 1
    return snippet


@pytest.mark.asyncio
async def test_deferred_unlink_spares_a_snippet_a_row_references_again(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    async def upgrade_rewrites_file_and_row(snippet: Path) -> None:
        snippet.write_bytes(b"new audio")
        # Back-date it so only the row-reference check can protect it.
        os.utime(snippet, (1.0, 1.0))
        await storage._require_db().execute(
            "UPDATE detections SET snippet_path = ? WHERE id = 'det-up'", (str(snippet),)
        )
        await storage._require_db().commit()

    snippet = await _expire_snippet_with_concurrent_upgrade(storage, tmp_path, monkeypatch, upgrade_rewrites_file_and_row)
    assert snippet.read_bytes() == b"new audio"


@pytest.mark.asyncio
async def test_deferred_unlink_spares_a_snippet_rewritten_before_its_row_lands(
    storage: Storage, tmp_path: Path, monkeypatch
) -> None:
    old_mtime_s = NOW_NS / NANOSECONDS_PER_SECOND - 10_000_000

    async def upgrade_rewrites_file_only(snippet: Path) -> None:
        # Assembly writes the WAV before its batch takes the guard.
        snippet.write_bytes(b"new audio")

    snippet = tmp_path / "snippets" / "det-up.wav"
    snippet.parent.mkdir(parents=True, exist_ok=True)
    snippet.write_bytes(b"old")
    os.utime(snippet, (old_mtime_s, old_mtime_s))
    snippet = await _expire_snippet_with_concurrent_upgrade(storage, tmp_path, monkeypatch, upgrade_rewrites_file_only)
    assert snippet.read_bytes() == b"new audio"


@pytest.mark.asyncio
async def test_retention_dry_run_counts_without_deleting(storage: Storage, tmp_path: Path) -> None:
    snippet = await _insert_detection_with_snippet(storage, tmp_path, "det-old", timestamp_ns=1)
    summary = await storage.cleanup_retention(now_ns=NOW_NS, tier_ttls_seconds={"short": 1}, dry_run=True)
    assert summary["detections"] == 1
    assert await storage.get_detection("det-old") is not None and snippet.exists()

    settings = Settings(
        db_path=storage.db_path,
        snippet_dir=tmp_path / "snippets",
        large_artifact_dir=tmp_path / "artifacts",
        retention_policy_path=tmp_path / "missing-policy.json",
        retention_detection_metadata_seconds=1,
        retention_long_seconds=1,
    )
    housekeeping = await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(
        now_ns=NOW_NS, dry_run=True
    )
    assert housekeeping["retention_cleanup"]["detections"] == 1
    assert await storage.get_detection("det-old") is not None and snippet.exists()


def test_snippet_scan_skips_a_file_removed_mid_scan(tmp_path: Path, monkeypatch) -> None:
    from minimappr.core import snippet_orphan_sweep

    snippet_dir = tmp_path / "snippets"
    snippet_dir.mkdir()
    survivor = snippet_dir / "det-survivor.wav"
    survivor.write_bytes(b"x")
    real_scandir = os.scandir

    class _VanishedEntry:
        name = "det-vanished.wav"
        path = str(snippet_dir / "det-vanished.wav")

        def is_symlink(self) -> bool:
            return False

        def is_file(self, follow_symlinks: bool = True) -> bool:
            return True

        def stat(self, follow_symlinks: bool = True):
            raise FileNotFoundError(self.path)

    class _ScanWithVanishedEntry:
        def __init__(self, path):
            self._inner = real_scandir(path)

        def __enter__(self):
            return [_VanishedEntry(), *self._inner]

        def __exit__(self, *exc_info):
            self._inner.close()

    monkeypatch.setattr(snippet_orphan_sweep.os, "scandir", _ScanWithVanishedEntry)
    candidates = snippet_orphan_sweep._scan_candidate_snippets(snippet_dir, SnippetOrphanSweepConfig())
    assert list(candidates) == [str(survivor.resolve())]
