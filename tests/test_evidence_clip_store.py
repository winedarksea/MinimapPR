"""Evidence clips: quotas, files that match their rows, cleanup, migration and playback."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from minimappr.api import alert_audio_routes
from minimappr.api.alert_audio_routes import AUDIO_SOURCE_HEADER, alert_audio_router
from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.core import evidence_clip_store
from minimappr.core.evidence_clip_config import (
    ALERT_EVIDENCE_CATEGORY,
    NANOSECONDS_PER_SECOND,
    EvidenceCategoryPolicy,
    EvidenceClipConfig,
)
from minimappr.core.evidence_clip_store import EvidenceClipRequest, EvidenceClipStore
from minimappr.core.heard_call_evidence import HeldClipAudio
from minimappr.models import DetectionEvent
from minimappr.storage.db import Storage
from minimappr.storage.evidence_clip_queries import EVIDENCE_PENDING, PENDING_GIVE_UP_NS
from minimappr.utils.audio import write_wav_mono

SAMPLE_RATE_HZ = 16_000
CANDIDATE = "coyote_candidate"
EVENT_NS = 1_760_000_000 * NANOSECONDS_PER_SECOND
RETENTION_SECONDS = 3_600


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "evidence.db",
        snippet_dir=tmp_path / "snippets",
        speech_audio_dir=tmp_path / "speech",
        large_artifact_dir=tmp_path / "artifacts",
        training_dataset_dir=tmp_path / "training",
        ingest_spool_dir=tmp_path / "spool",
        effector_snapshot_dir=tmp_path / "effector_snapshots",
        retention_policy_path=tmp_path / "retention.json",
        alert_evidence_retention_seconds=RETENTION_SECONDS,
    )


@pytest.fixture
async def storage(settings: Settings):
    storage = Storage(settings.db_path)
    await storage.initialize()
    yield storage
    await storage.close()


@pytest.fixture
def store(settings: Settings, storage: Storage) -> EvidenceClipStore:
    return EvidenceClipStore(storage=storage, config_provider=settings.evidence_clip_config)


def request(score: float = 0.8, *, category: str = ALERT_EVIDENCE_CATEGORY, **fields) -> EvidenceClipRequest:
    samples = np.full(SAMPLE_RATE_HZ // 10, 0.1, dtype=np.float32)
    return EvidenceClipRequest(
        **{
            "category": category,
            "score": score,
            "event_time_ns": EVENT_NS,
            "label": "coyote",
            "audio": HeldClipAudio(samples, SAMPLE_RATE_HZ),
            **fields,
        }
    )


async def raise_alert(storage: Storage, *, detection_id: str | None = None, status: str | None = EVIDENCE_PENDING) -> str:
    return await storage.insert_alert(
        timestamp_ns=time.time_ns(),
        rule_id="coyote_alert",
        detection_id=detection_id,
        track_id=None,
        destination="cop",
        priority="normal",
        status="sent",
        payload={},
        evidence_status=status,
    )


async def save(store: EvidenceClipStore, *requests: EvidenceClipRequest) -> None:
    for item in requests:
        assert store.submit(item) is None
    await store.join()


async def stored(storage: Storage, column: str = "file_name") -> list:
    rows = await storage.fetch_between_batches(f"SELECT {column} FROM evidence_clips ORDER BY {column}")
    return [row[0] for row in rows]


def files(settings: Settings) -> list[str]:
    return sorted(path.name for path in settings.evidence_clip_dir.glob("*"))


async def execute(storage: Storage, sql: str, *params) -> None:
    async with storage.begin_batch():
        await storage._require_db().execute(sql, params)


async def store_detection(storage: Storage, detection_id: str, snippet_path: Path | None) -> None:
    await storage.insert_detection(
        detection=DetectionEvent(
            id=detection_id, timestamp_ns=EVENT_NS, position_m=(1.0, 2.0, 0.0), confidence=0.8, gdop=1.0,
            label="coyote", label_confidence=0.9, reference_sensor="node:0",
        ),
        snippet_path=str(snippet_path) if snippet_path else None,
        snippet_expires_ns=None,
        retention_tier="short",
    )


# --- quotas -------------------------------------------------------------------------------------


def candidate_store(settings: Settings, storage: Storage, *, max_clips: int) -> EvidenceClipStore:
    policy = EvidenceCategoryPolicy(CANDIDATE, max_clips, max_age_seconds=86_400.0, period_start_hour=12)
    config = EvidenceClipConfig(settings.evidence_clip_dir, 32, 10**9, 0, {CANDIDATE: policy})
    return EvidenceClipStore(storage=storage, config_provider=lambda: config)


async def test_a_stronger_clip_replaces_the_weakest_and_a_weaker_one_is_refused(settings, storage) -> None:
    store = candidate_store(settings, storage, max_clips=2)
    await save(store, *(request(score, category=CANDIDATE) for score in (0.5, 0.6, 0.9, 0.4, 0.6)))
    assert await stored(storage, "score") == [0.6, 0.9]
    assert files(settings) == await stored(storage)
    assert store.snapshot()["outcomes"] == {"saved": 3, "not_saved:quota_full": 2}


async def test_each_period_has_its_own_quota(settings, storage) -> None:
    store = candidate_store(settings, storage, max_clips=1)
    day_ns = 86_400 * NANOSECONDS_PER_SECOND
    await save(store, request(category=CANDIDATE), request(0.1, category=CANDIDATE, event_time_ns=EVENT_NS + day_ns))
    assert len(files(settings)) == 2


def test_a_night_counted_from_noon_is_one_period() -> None:
    policy = EvidenceCategoryPolicy(CANDIDATE, 1, max_age_seconds=1.0, period_start_hour=12)

    def period(*local_time: int) -> str:
        return policy.quota_period(int(datetime(*local_time).timestamp()) * NANOSECONDS_PER_SECOND)

    assert period(2026, 12, 24, 23) == period(2026, 12, 25, 5) == "2026-12-24"
    assert period(2026, 12, 25, 13) == "2026-12-25"


async def test_an_alert_whose_clip_was_replaced_says_so(settings, storage) -> None:
    settings.alert_evidence_clips_per_day = 1
    store = EvidenceClipStore(storage=storage, config_provider=settings.evidence_clip_config)
    weak, strong = await raise_alert(storage), await raise_alert(storage)
    await save(store, request(0.5, alert_ids=(weak,)), request(0.9, alert_ids=(strong,)))
    by_id = {alert["id"]: alert for alert in await storage.list_alerts()}
    assert by_id[weak]["audio_unavailable_reason"] == "expired_or_replaced"
    assert by_id[strong]["audio_source"] == "evidence"
    assert len(files(settings)) == 1


# --- writing ------------------------------------------------------------------------------------


async def test_files_are_written_without_the_storage_lock_and_only_complete(
    settings, storage, store, monkeypatch
) -> None:
    seen: list[tuple[bool, str]] = []
    write = evidence_clip_store.write_wav_mono

    def record(path, samples, sample_rate_hz) -> None:
        seen.append((storage._write_lock.locked(), Path(path).suffix))
        write(path, samples, sample_rate_hz)

    monkeypatch.setattr(evidence_clip_store, "write_wav_mono", record)
    await save(store, request())
    assert seen == [(False, ".partial")]
    assert files(settings) == await stored(storage)


async def test_nothing_is_left_when_the_disk_or_the_database_refuses(settings, storage, store, monkeypatch) -> None:
    alert_id = await raise_alert(storage)

    def disk_full(path, samples, sample_rate_hz) -> None:
        Path(path).write_bytes(b"RIFF")
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(evidence_clip_store, "write_wav_mono", disk_full)
        settings.evidence_clip_dir.mkdir()
        await save(store, request(alert_ids=(alert_id,)))
    assert files(settings) == []
    assert (await storage.list_alerts())[0]["audio_unavailable_reason"] == "write_failed"

    async def refuse(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(storage, "insert_evidence_clip", refuse)
    await save(store, request())
    assert files(settings) == []


async def test_nothing_is_written_below_the_free_space_floor_and_it_is_logged_once(
    settings, storage, store, monkeypatch, caplog
) -> None:
    free_bytes = 0
    monkeypatch.setattr(evidence_clip_store.shutil, "disk_usage", lambda _path: SimpleNamespace(free=free_bytes))
    alert_ids = [await raise_alert(storage) for _ in range(3)]
    await save(store, *(request(alert_ids=(alert_id,)) for alert_id in alert_ids[:2]))
    assert files(settings) == [] and await stored(storage) == []
    assert {alert["audio_unavailable_reason"] for alert in await storage.list_alerts() if alert["id"] in alert_ids[:2]} == {
        "disk_space_low"
    }
    assert [record.exc_info for record in caplog.records] == [None]  # one line for both, no traceback
    assert store.snapshot()["disk_space_low"] is True

    free_bytes = 10**12
    await save(store, request(alert_ids=(alert_ids[2],)))
    assert len(files(settings)) == 1 and store.snapshot()["disk_space_low"] is False
    free_bytes = 0
    await save(store, request())
    assert len([record for record in caplog.records if record.levelname == "WARNING"]) == 2  # a new episode


async def test_a_disk_that_fills_up_during_the_write_counts_as_low_space(settings, storage, store, monkeypatch, caplog) -> None:
    def disk_full(path, samples, sample_rate_hz) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(evidence_clip_store, "write_wav_mono", disk_full)
    await save(store, request(), request())
    assert store.snapshot()["outcomes"] == {"not_saved:disk_space_low": 2}
    assert len(caplog.records) == 1


async def test_a_clip_that_must_wait_holds_up_no_other(settings, storage) -> None:
    settings.evidence_clip_max_pending = 1
    store = EvidenceClipStore(storage=storage, config_provider=settings.evidence_clip_config)
    due_later = time.monotonic() + 60.0
    assert store.submit(request(label="speech", not_before_monotonic=due_later)) is None
    for _ in range(3):  # each while the first one waits
        assert store.submit(request()) is None
        for _ in range(500):
            if store.snapshot()["pending_clips"] == 1:
                break
            await asyncio.sleep(0.01)
    assert store.submit(request(not_before_monotonic=due_later)) == "not_saved:too_many_waiting"
    await store.drain(5.0)
    assert await stored(storage, "label") == ["coyote"] * 3


async def test_an_alert_deleted_before_its_clip_was_written_leaves_no_file(settings, storage, store) -> None:
    await save(store, request(alert_ids=("alr-gone",)))
    assert files(settings) == [] and await stored(storage) == []


async def test_clips_past_the_queue_limit_are_refused_and_shutdown_gives_up_in_time(settings, storage) -> None:
    settings.evidence_clip_max_pending = 1
    store = EvidenceClipStore(storage=storage, config_provider=settings.evidence_clip_config)
    alert_id = await raise_alert(storage)
    assert store.submit(request(alert_ids=(alert_id,), not_before_monotonic=time.monotonic() + 60.0)) is None
    assert store.submit(request(not_before_monotonic=time.monotonic() + 60.0)) == "not_saved:too_many_waiting"
    assert await store.drain(0.05) is False
    assert (await storage.list_alerts())[0]["audio_unavailable_reason"] == "server_stopped"
    assert files(settings) == []


async def test_a_clip_lost_with_its_process_does_not_stay_pending(storage) -> None:
    alert_id = await raise_alert(storage)
    assert (await storage.list_alerts())[0]["audio_source"] == "pending"
    await execute(storage, "UPDATE alerts SET timestamp_ns = timestamp_ns - ? WHERE id = ?", PENDING_GIVE_UP_NS, alert_id)
    assert (await storage.list_alerts())[0]["audio_unavailable_reason"] == "interrupted"


# --- cleanup ------------------------------------------------------------------------------------


async def housekeeping(settings: Settings, storage: Storage, *, after_seconds: float = 0.0, dry_run: bool = False) -> dict:
    now_ns = time.time_ns() + int(after_seconds * NANOSECONDS_PER_SECOND)
    service = CleanupService(settings=settings, storage=storage)
    return (await service.run_housekeeping_cycle(now_ns=now_ns, dry_run=dry_run))["evidence_clips"]


async def test_old_evidence_is_deleted_with_its_file_and_new_is_kept(settings, storage, store) -> None:
    old_alert, new_alert = await raise_alert(storage), await raise_alert(storage)
    await save(store, request(alert_ids=(old_alert,)))
    (old_file,) = files(settings)
    await execute(storage, "UPDATE evidence_clips SET created_ns = created_ns - ?", 2 * RETENTION_SECONDS * NANOSECONDS_PER_SECOND)
    await save(store, request(alert_ids=(new_alert,)))

    assert (await housekeeping(settings, storage, dry_run=True))["clips_deleted"] == 1
    assert len(files(settings)) == 2
    assert (await housekeeping(settings, storage))["clips_deleted"] == 1
    assert old_file not in files(settings)
    assert files(settings) == await stored(storage) and len(files(settings)) == 1
    by_id = {alert["id"]: alert for alert in await storage.list_alerts()}
    assert by_id[old_alert]["audio_unavailable_reason"] == "expired_or_replaced"
    assert by_id[new_alert]["audio_source"] == "evidence"


async def test_a_category_this_revision_does_not_know_still_ages_out(settings, storage) -> None:
    unknown = "from_a_newer_version"
    policy = EvidenceCategoryPolicy(unknown, 5, max_age_seconds=86_400.0)
    config = EvidenceClipConfig(settings.evidence_clip_dir, 32, 10**9, 0, {unknown: policy})
    await save(EvidenceClipStore(storage=storage, config_provider=lambda: config), request(category=unknown))
    await housekeeping(settings, storage)
    assert len(files(settings)) == 1
    await housekeeping(settings, storage, after_seconds=2 * RETENTION_SECONDS)
    assert files(settings) == []


async def test_deleting_the_alert_deletes_its_clip_but_not_other_categories(settings, storage, store) -> None:
    alert_id = await raise_alert(storage)
    await save(store, request(alert_ids=(alert_id,)))
    await save(candidate_store(settings, storage, max_clips=5), request(category=CANDIDATE))
    await execute(storage, "DELETE FROM alerts")
    assert (await housekeeping(settings, storage))["orphan_sweep"]["clips_without_alert"] == 1
    assert await stored(storage, "category") == [CANDIDATE]
    assert files(settings) == await stored(storage)


async def test_deleting_the_detection_keeps_the_evidence(settings, storage, store) -> None:
    await store_detection(storage, "det-1", None)
    alert_id = await raise_alert(storage, detection_id="det-1")
    await save(store, request(alert_ids=(alert_id,), detection_id="det-1"))
    await execute(storage, "DELETE FROM detections")
    await housekeeping(settings, storage)
    (alert,) = await storage.list_alerts()
    assert alert["detection_id"] is None and alert["audio_source"] == "evidence"
    assert len(files(settings)) == 1


async def test_files_without_a_row_are_swept_after_the_grace_period(settings, storage, store) -> None:
    alert_id = await raise_alert(storage)
    await save(store, request(alert_ids=(alert_id,)))
    (kept,) = files(settings)
    two_hours_ago = time.time() - 7_200
    for name in ("evd-lost.wav", "evd-crashed.wav.partial", "notes.wav", "evd-new.wav", kept):
        path = settings.evidence_clip_dir / name
        path.touch()
        if name != "evd-new.wav":
            os.utime(path, (two_hours_ago, two_hours_ago))
    assert (await housekeeping(settings, storage, dry_run=True))["orphan_sweep"]["orphan_files_found"] == 2
    assert (await housekeeping(settings, storage))["orphan_sweep"]["orphan_files_deleted"] == 2
    assert files(settings) == sorted(["evd-new.wav", "notes.wav", kept])


async def test_speech_in_evidence_goes_when_speech_audio_may_no_longer_be_kept(settings, storage, store) -> None:
    settings.stt_enabled = settings.speech_audio_retention_enabled = True
    settings.speech_audio_retention_seconds = 600.0
    speech_alert, other_alert = await raise_alert(storage), await raise_alert(storage)
    await save(store, request(alert_ids=(speech_alert,), contains_speech=True), request(alert_ids=(other_alert,)))
    await housekeeping(settings, storage)
    assert len(files(settings)) == 2
    settings.speech_audio_retention_enabled = False
    await housekeeping(settings, storage)
    assert await stored(storage, "contains_speech") == [0]
    settings.speech_audio_retention_enabled = True
    await save(store, request(alert_ids=(speech_alert,), contains_speech=True))
    await housekeeping(settings, storage, after_seconds=601.0)  # past the speech limit, not past the alert limit
    assert await stored(storage, "contains_speech") == [0]
    assert files(settings) == await stored(storage)


def write_policy(settings: Settings, *rules: dict) -> None:
    settings.retention_policy_path.write_text(json.dumps({"rules": list(rules)}), encoding="utf-8")


def label_rule(label: str, max_age_seconds: int, *, priority: int = 5_000) -> dict:
    return {
        "id": f"{label}-{max_age_seconds}",
        "priority": priority,
        "match": {"label": label},
        "actions": {"snippet_max_age_seconds": max_age_seconds},
    }


async def test_an_edited_retention_policy_reaches_clips_already_saved(settings, storage, store) -> None:
    settings.retention_policy_rows_per_cycle = 2  # so the pass needs several cycles
    alert_ids = {}
    for label in ("coyote", "owl", "fox", "dog", "wolf"):
        alert_ids[label] = await raise_alert(storage)
        await save(store, request(label=label, alert_ids=(alert_ids[label],)))
    service = CleanupService(settings=settings, storage=storage)

    async def cycles(after_seconds: float) -> None:
        for _ in range(4):
            await service.run_housekeeping_cycle(now_ns=time.time_ns() + int(after_seconds * NANOSECONDS_PER_SECOND))

    await cycles(0.0)
    assert len(await stored(storage)) == 5
    # Zero always counts. A limit counts only above the rule for alerts (priority 10000), as for detection audio.
    write_policy(settings, label_rule("coyote", 0), label_rule("owl", 60), label_rule("fox", 60, priority=20_000))
    assert (await housekeeping(settings, storage, after_seconds=120.0, dry_run=True))["clips_deleted"] == 2
    await cycles(120.0)
    assert await stored(storage, "label") == ["dog", "owl", "wolf"]
    assert files(settings) == await stored(storage)
    by_id = {alert["id"]: alert for alert in await storage.list_alerts()}
    assert by_id[alert_ids["coyote"]]["audio_unavailable_reason"] == "audio_not_kept_for_this_label"
    assert by_id[alert_ids["dog"]]["audio_source"] == "evidence"


async def test_full_cleanup_removes_the_evidence_directory(settings, storage, store) -> None:
    await save(store, request())
    summary = await CleanupService(settings=settings, storage=storage).run_full_cleanup()
    assert summary["evidence_clip_dir"]["file_count"] == 1
    assert not settings.evidence_clip_dir.exists()


# --- migration and playback ---------------------------------------------------------------------


async def test_a_database_from_before_evidence_is_migrated_and_its_alerts_play_the_detection(settings, storage) -> None:
    await raise_alert(storage, status=None)
    await storage.close()
    with sqlite3.connect(settings.db_path) as db:
        db.executescript(
            """
            DROP INDEX idx_alerts_evidence_clip_id;
            ALTER TABLE alerts DROP COLUMN evidence_clip_id;
            ALTER TABLE alerts DROP COLUMN evidence_status;
            DROP TABLE evidence_clips;
            """
        )
    await store_and_reopen(storage)
    snippet = settings.snippet_dir / "det-1.wav"
    write_wav_mono(snippet, np.full(1_600, 0.1, dtype=np.float32), SAMPLE_RATE_HZ)
    await store_detection(storage, "det-1", snippet)
    await execute(storage, "UPDATE alerts SET detection_id = 'det-1'")
    (alert,) = await storage.list_alerts()
    assert alert["audio_source"] == "detection"
    response = await play(settings, storage, alert["id"])
    assert (response.status_code, response.headers[AUDIO_SOURCE_HEADER]) == (200, "detection")


async def store_and_reopen(storage: Storage) -> None:
    await asyncio.gather(storage.initialize(), other_process(storage.db_path))


async def other_process(db_path: Path) -> None:
    """The API and ingest processes of a split deployment open the same old database together."""
    second = Storage(db_path)
    await second.initialize()
    await second.close()


async def play(settings: Settings, storage: Storage, alert_id: str, query: str = "") -> httpx.Response:
    app = FastAPI()
    app.include_router(alert_audio_router)
    app.state.settings, app.state.storage = settings, storage
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.get(f"/api/v1/alerts/{alert_id}/audio{query}")


async def test_an_alert_plays_its_evidence_and_never_its_detection_instead(settings, storage, store, monkeypatch) -> None:
    snippet = settings.snippet_dir / "det-1.wav"
    write_wav_mono(snippet, np.full(1_600, 0.1, dtype=np.float32), SAMPLE_RATE_HZ)
    await store_detection(storage, "det-1", snippet)
    alert_id = await raise_alert(storage, detection_id="det-1")
    await save(store, request(alert_ids=(alert_id,)))
    response = await play(settings, storage, alert_id, "?level=canonical")
    assert (response.status_code, response.headers[AUDIO_SOURCE_HEADER]) == (200, "evidence")
    assert response.content == (settings.evidence_clip_dir / files(settings)[0]).read_bytes()
    assert (await play(settings, storage, alert_id)).status_code == 200

    find_file = alert_audio_routes._existing_file_inside

    def removed_right_after(path, root):
        found = find_file(path, root)
        found.unlink()
        return found

    monkeypatch.setattr(alert_audio_routes, "_existing_file_inside", removed_right_after)
    for query in ("?level=canonical", ""):
        await save(store, request(alert_ids=(alert_id,)))
        assert (await play(settings, storage, alert_id, query)).status_code == 404

    withheld_id = await raise_alert(storage, detection_id="det-1", status="not_saved:speech_audio_not_kept")
    refused = await play(settings, storage, withheld_id)
    assert refused.status_code == 404 and "speech_audio_not_kept" in refused.json()["detail"]
    assert (await play(settings, storage, "alr-unknown")).status_code == 404
