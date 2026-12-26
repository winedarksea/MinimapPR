"""Cleanup of ``alert_actions``, and the range mode new alert snapshots record."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.storage.db import Storage
from tests.alert_action_helpers import SECOND_NS, store_alert
from tests.entity_alert_scene import DEN_M, entity_alert_scene, modality_rule

_DAY_NS = 86_400 * SECOND_NS


@pytest.fixture
async def storage(tmp_path: Path):
    opened = Storage(tmp_path / "actions.db")
    await opened.initialize()
    yield opened
    await opened.close()


async def _action(storage: Storage, action_id: str, alert_id: str, requested_ns: int) -> None:
    await storage.insert_alert_action(
        id=action_id, alert_id=alert_id, action="point_camera", destination="camera", target_id=None,
        requested_ns=requested_ns,
    )


async def _left(storage: Storage) -> set[str]:
    return {row["id"] for row in await storage._require_db().execute_fetchall("SELECT id FROM alert_actions")}


async def test_cleanup_removes_old_actions_and_those_without_an_alert(storage: Storage, tmp_path: Path) -> None:
    now_ns = time.time_ns()
    await store_alert(storage, "new", timestamp_ns=now_ns)
    await store_alert(storage, "old", timestamp_ns=now_ns - 40 * _DAY_NS)
    await _action(storage, "kept", "new", now_ns)
    await _action(storage, "past-its-own-limit", "new", now_ns - 8 * _DAY_NS)
    await _action(storage, "goes-with-its-alert", "old", now_ns)
    await _action(storage, "orphan", "gone", now_ns)
    settings = Settings(
        db_path=tmp_path / "actions.db", snippet_dir=tmp_path / "snippets", large_artifact_dir=tmp_path / "artifacts",
        effector_snapshot_dir=tmp_path / "stills", evidence_clip_dir=tmp_path / "clips",
        retention_policy_path=tmp_path / "policy.json", retention_alert_actions_seconds=7 * 86_400,
    )
    service = CleanupService(settings=settings, storage=storage)

    dry = await service.run_housekeeping_cycle(now_ns=now_ns, dry_run=True)
    assert "'alert_actions': 3" in str(dry)
    assert len(await _left(storage)) == 4
    done = await service.run_housekeeping_cycle(now_ns=now_ns)
    assert "'alert_actions': 3" in str(done)
    assert await _left(storage) == {"kept"}


async def test_kept_alerts_keep_their_actions(storage: Storage) -> None:
    await store_alert(storage, "old", timestamp_ns=1)
    await _action(storage, "kept", "old", 1)
    summary = await storage.cleanup_retention(
        now_ns=time.time_ns(), tier_ttls_seconds={}, operational_ttls_seconds={"alerts": -1, "alert_actions": -1}
    )
    assert (summary["alert_actions"], await _left(storage)) == (0, {"kept"})


@pytest.mark.parametrize("range_mode", ["range_refined", "range_bearing_projected"])
async def test_new_snapshots_say_whether_the_distance_was_assumed(tmp_path: Path, range_mode: str) -> None:
    scene = await entity_alert_scene(tmp_path, rules=[modality_rule("any", [])])
    try:
        await scene.hear(0, position_m=DEN_M, range_projection_mode=range_mode)
        (alert,) = await scene.alerts("any")
        assert alert["payload"]["evidence"]["range_projection_mode"] == range_mode
    finally:
        await scene.close()
