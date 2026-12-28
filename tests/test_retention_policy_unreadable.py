"""What the operator's retention policy protects outlives a broken policy file and the row age limit."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest

from minimappr.cleanup_policy import CleanupPolicy, CleanupPolicyError
from minimappr.cleanup_service import CleanupService, load_cleanup_policy
from minimappr.config import Settings
from minimappr.core.fusion_node import _build_snippet_max_age_resolver
from minimappr.core.retention_limits import LONGEST_RETENTION_SECONDS
from minimappr.models import DetectionEvent, NodeSpec, NodeType
from minimappr.storage.db import Storage

SECONDS_PER_DAY = 86_400
NOW_NS = time.time_ns()
KEEP_COYOTES = {"rules": [{"id": "keep-coyotes", "match": {"label": "coyote"}, "actions": {"keep_snippets": True, "keep_artifacts": True}}]}
KEEP = {"keep_snippets": True}
BROKEN_POLICIES = {
    "syntax error": '{"rules": [',
    "not an object": "[]",
    "wrong type": json.dumps({"defaults": {"snippet_max_age_seconds": [1]}}),
    "says nothing": "{}",
    "rules without a value": '{"rules": null}',
    "endless nesting": '{"rules":' + "[" * 100_000 + "]" * 100_000 + "}",
}
UNKNOWN_KEYS = {
    "'rule' in the file": {"rule": []},
    "'keep_snippet' in the actions of rule 'k'": {
        "rules": [{"id": "k", "match": {"label": "coyote"}, "actions": {"keep_snippet": True}}]
    },
    "'labels' in the match of rule 'k'": {"rules": [{"id": "k", "match": {"labels": "coyote"}, "actions": KEEP}]},
    "'action' in rule 'k'": {"rules": [{"id": "k", "match": {"label": "coyote"}, "action": KEEP}]},
    "'snippets_max_age_seconds' in defaults": {"defaults": {"snippets_max_age_seconds": 5}},
    "'keep' in the keep_labels entry 'coyote'": {"keep_labels": {"coyote": {"keep": None}}},
}
UNUSABLE_STATEMENTS = {
    "'label' in the match of rule 'k' has no value": {"rules": [{"id": "k", "match": {"label": None}, "actions": KEEP}]},
    "the actions of rule 'k' say nothing": {"rules": [{"id": "k", "match": {"label": "coyote"}}]},
    "the keep_labels entry 'coyote' say nothing": {"keep_labels": {"coyote": {}}},
    "must be a number of seconds": {"rules": [{"id": "k", "actions": {"snippet_max_age_seconds": True}}]},
}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "test.db",
        snippet_dir=tmp_path / "snippets",
        speech_audio_dir=tmp_path / "speech",
        large_artifact_dir=tmp_path / "artifacts",
        effector_snapshot_dir=tmp_path / "stills",
        evidence_clip_dir=tmp_path / "evidence",
        object_recording_raw_root_dir=tmp_path / "raw",
        retention_policy_path=tmp_path / "retention_policy.json",
        retention_detection_metadata_seconds=30 * SECONDS_PER_DAY,
        retention_long_seconds=30 * SECONDS_PER_DAY,
    )


@pytest.fixture
async def storage(settings: Settings):
    storage = Storage(settings.db_path)
    await storage.initialize()
    yield storage
    await storage.close()


async def heard(
    storage: Storage, settings: Settings, detection_id: str, label: str, *, days_ago: float = 100, tier: str = "short",
    has_audio: bool = True,
) -> Path:
    settings.snippet_dir.mkdir(exist_ok=True)
    snippet = settings.snippet_dir / f"{detection_id}.wav"
    if has_audio:
        snippet.write_bytes(b"audio")
    await storage.insert_detection(
        detection=DetectionEvent(
            id=detection_id, timestamp_ns=NOW_NS - int(days_ago * SECONDS_PER_DAY * 10**9), position_m=(1.0, 2.0, 0.0),
            confidence=0.8, gdop=1.0, label=label, label_confidence=0.9, reference_sensor="node:0",
        ),
        snippet_path=str(snippet) if has_audio else None,
        snippet_expires_ns=None,
        retention_tier=tier,
    )
    return snippet


async def old_alert(storage: Storage, detection_id: str) -> str:
    return await storage.insert_alert(
        timestamp_ns=1, rule_id="coyote_alert", detection_id=detection_id, track_id=None, destination="cop",
        priority="normal", status="sent", payload={},
    )


@pytest.mark.parametrize(
    "broken",
    [*BROKEN_POLICIES.values(), *map(json.dumps, UNKNOWN_KEYS.values())],
    ids=[*BROKEN_POLICIES, *UNKNOWN_KEYS],
)
async def test_a_protected_detection_survives_a_broken_policy_and_its_repair(storage, settings, broken: str) -> None:
    coyote_audio = await heard(storage, settings, "coyote-1", "coyote")
    robin_audio = await heard(storage, settings, "robin-1", "robin")
    alert_id = await old_alert(storage, "coyote-1")
    orphan = settings.snippet_dir / "det-orphan.wav"
    orphan.write_bytes(b"audio")
    evidence_calls: list[str] = []
    storage.delete_evidence_clip_batch = lambda *args: evidence_calls.append("deleted")  # type: ignore[method-assign]
    service = CleanupService(settings=settings, storage=storage)

    settings.retention_policy_path.write_text(broken, encoding="utf-8")
    summary = await service.run_housekeeping_cycle(now_ns=NOW_NS)
    assert await storage.get_detection("coyote-1") is not None and coyote_audio.exists()
    assert await storage.get_detection("robin-1") is not None and robin_audio.exists()
    assert orphan.exists() and evidence_calls == []
    # An alert's evidence, and the longer life of its detection's audio, end with the alert.
    assert [alert["id"] for alert in await storage.list_alerts()] == [alert_id]
    assert str(settings.retention_policy_path) in summary["partial_cleanup"]["error"]
    assert summary["sqlite_maintenance"] is not None and "error" not in summary["recording_objects"]
    del storage.delete_evidence_clip_batch

    settings.retention_policy_path.write_text(json.dumps(KEEP_COYOTES), encoding="utf-8")
    await service.run_housekeeping_cycle(now_ns=NOW_NS)
    assert await storage.get_detection("coyote-1") is not None and coyote_audio.exists()
    assert await storage.get_detection("robin-1") is None and not robin_audio.exists()


async def test_other_rows_still_age_out_while_the_policy_is_broken(storage, settings) -> None:
    settings.retention_policy_path.write_text("{", encoding="utf-8")
    asked: dict[str, object] = {}
    real_cleanup = storage.cleanup_retention

    async def remember(**arguments):
        asked["summary"] = await real_cleanup(**arguments)
        return asked["summary"]

    storage.cleanup_retention = remember  # type: ignore[method-assign]
    node = NodeSpec(id="node", node_type=NodeType.POINT, position_m=(0.0, 0.0, 0.0), sensor_offsets_m=[(0.0, 0.0, 0.0)])
    await storage.upsert_node(node, last_seen_ns=1)
    async with storage.begin_batch():
        await storage._require_db().execute(
            "INSERT INTO environment (id, node_id, timestamp_ns, metadata_json) VALUES ('old', 'node', 1, '{}')"
        )
    await CleanupService(settings=settings, storage=storage).run_housekeeping_cycle(now_ns=NOW_NS)
    assert asked["summary"]["environment"] == 1


async def test_rules_for_a_label_outlive_the_row_age_limit(storage, settings) -> None:
    """Rows used to go at their own age limit, with the audio that a rule keeps."""
    settings.retention_policy_path.write_text(
        json.dumps({"rules": [*KEEP_COYOTES["rules"], {
            "id": "owls-long", "match": {"label": "owl"}, "actions": {"snippet_max_age_seconds": 200 * SECONDS_PER_DAY},
        }]}), encoding="utf-8",
    )
    for index in range(130):  # more than one page and several delete batches
        await heard(storage, settings, f"robin-{index}", "robin")
    await heard(storage, settings, "coyote-short", "coyote")
    await heard(storage, settings, "coyote-long", "coyote", tier="long")
    await heard(storage, settings, "coyote-hidden", "coyote", days_ago=1, tier="ephemeral")
    await heard(storage, settings, "coyote-without-audio", "coyote", has_audio=False)
    await heard(storage, settings, "owl-kept", "owl", days_ago=199)
    await heard(storage, settings, "owl-old", "owl", days_ago=201)
    service = CleanupService(settings=settings, storage=storage)
    dry = await service.run_housekeeping_cycle(now_ns=NOW_NS, dry_run=True)
    done = await service.run_housekeeping_cycle(now_ns=NOW_NS)
    kept = {row["id"] for row in await storage.list_detections(limit=500)}
    assert kept == {"coyote-short", "coyote-long", "coyote-hidden", "owl-kept"}
    assert dry["retention_cleanup"]["detections"] == done["retention_cleanup"]["detections"] == 132
    assert {path.stem for path in settings.snippet_dir.iterdir()} == kept


async def test_the_detection_that_names_a_kept_artifact_stays(storage, settings, tmp_path) -> None:
    settings.retention_policy_path.write_text(json.dumps(
        {"rules": [{"id": "coyote", "match": {"label": "coyote"}, "actions": {"keep_artifacts": True}}]}
    ), encoding="utf-8")
    for label in ("coyote", "robin"):
        await heard(storage, settings, f"{label}-1", label, has_audio=False)
        artifact = tmp_path / f"{label}.bin"
        artifact.write_bytes(b"spectrogram")
        async with storage.begin_batch():
            await storage._require_db().execute(
                "INSERT INTO large_artifacts (id, artifact_type, path, retention_tier, source_detection_id, created_ns, "
                "metadata_json) VALUES (?, 'test', ?, 'short', ?, 1, '{}')", (label, str(artifact), f"{label}-1"),
            )
    service = CleanupService(settings=settings, storage=storage)
    for _ in range(2):
        await service.run_housekeeping_cycle(now_ns=NOW_NS)
    assert await storage.get_detection("coyote-1") is not None and (tmp_path / "coyote.bin").exists()
    assert await storage.get_detection("robin-1") is None and not (tmp_path / "robin.bin").exists()


def load_policy(tmp_path: Path, text: str) -> CleanupPolicy:
    path = tmp_path / "policy.json"
    path.write_text(text, encoding="utf-8")
    return CleanupPolicy.from_file(path, default_snippet_max_age_seconds=1, default_artifact_max_age_seconds=1)


@pytest.mark.parametrize("problem", UNUSABLE_STATEMENTS)
def test_a_statement_without_a_value_is_named(tmp_path: Path, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        load_policy(tmp_path, json.dumps(UNUSABLE_STATEMENTS[problem]))


@pytest.mark.parametrize("named", UNKNOWN_KEYS)
async def test_an_unknown_key_is_ignored_and_named(settings, caplog, named: str) -> None:
    settings.retention_policy_path.write_text(json.dumps(UNKNOWN_KEYS[named]), encoding="utf-8")
    assert load_cleanup_policy(settings).ignored_keys == (named,)
    assert _build_snippet_max_age_resolver(settings) is not None and named in caplog.text
    with pytest.raises(CleanupPolicyError, match=re.escape(named)):
        CleanupService(settings=settings).load_policy()


def test_the_rest_of_a_file_with_an_unknown_key_counts(settings) -> None:
    def snippet_age(policy: dict, label: str = "coyote") -> int | None:
        settings.retention_policy_path.write_text(json.dumps(policy), encoding="utf-8")
        return load_cleanup_policy(settings).snippet_max_age_seconds_for_label(label)

    speech_goes = {"id": "s", "match": {"label": "speech"}, "actions": {"snippet_max_age_seconds": 0}}
    all_go = {"id": "all", "priority": 9, "actions": {"snippet_max_age_seconds": 0}}
    owls_stay_a_week = {"id": "o", "match": {"label": "owl"}, "actions": {"snippet_max_age_seconds": 7 * SECONDS_PER_DAY}}
    rest = {"owner": "me", "rules": [speech_goes, owls_stay_a_week]}
    assert snippet_age(rest, "owl") == 7 * SECONDS_PER_DAY
    # What was meant to be kept is unknown, so no "keep nothing" of the file counts, whatever is misspelled.
    assert snippet_age({"rules": [speech_goes]}, "speech") == 0
    assert snippet_age(rest, "speech") is None
    coyotes = {"id": "k", "match": {"label": "coyote"}, "actions": KEEP}
    for misread in (
        {"rules": [{**coyotes, "actions": {"keep_snippet": True}}, all_go]},
        {"rules": [{"id": "k", "match": {"label": "coyote"}, "action": KEEP}, all_go]},
        {"rules": [{**coyotes, "match": {"lable": "coyote"}}, all_go]},
        {"rules": [coyotes, {**all_go, "match": {}, "priorty": -5}]},
        {"rules": [{**speech_goes, "match": {"lable": "speech"}}]},
        {"rules": [all_go], "keep_label": {"coyote": KEEP}},
        {"rules": [all_go], "rule": [coyotes]},
        {"rules": [all_go], "default": {"snippet_max_age_seconds": 5}},
        {"defaults": {"snippet_max_age_seconds": 0}, "keep_lables": {"coyote": KEEP}},
    ):
        assert snippet_age(misread) is None, misread


def test_a_statement_made_twice_is_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'rules' is there twice"):
        load_policy(tmp_path, '{"rules": [], "rules": []}')


def test_remarks_are_no_misspellings(tmp_path: Path) -> None:
    rule = {"id": "k", "description": "until May", "_since": 5, "match": {"label": "coyote"}, "actions": KEEP}
    policy = load_policy(tmp_path, json.dumps({"comment": "mine", "rules": [rule]}))
    assert policy.snippet_max_age_seconds_for_label("coyote") is None


@pytest.mark.parametrize("for_ever", ["99999999999", "1e999", "Infinity"])
def test_an_age_meant_as_for_ever_is_the_longest_that_can_be_stored(tmp_path: Path, for_ever: str) -> None:
    policy = load_policy(tmp_path, '{"rules": [{"id": "k", "actions": {"snippet_max_age_seconds": %s}}]}' % for_ever)
    assert policy.snippet_max_age_seconds_for_label("coyote") == LONGEST_RETENTION_SECONDS
    with pytest.raises(ValueError):
        load_policy(tmp_path, '{"rules": [{"id": "k", "actions": {"snippet_max_age_seconds": NaN}}]}')
    with pytest.raises(ValueError, match="confidence_min"):
        load_policy(tmp_path, '{"rules": [{"id": "k", "match": {"confidence_min": NaN}, "actions": {"keep_snippets": true}}]}')
