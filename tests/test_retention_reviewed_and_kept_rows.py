"""Kept rows: found by the label a person confirmed, and judged again without holding up the others."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from minimappr.cleanup_policy import CleanupDefaults, CleanupPolicy, RetentionActions, RetentionMatchCriteria, RetentionRule
from minimappr.cleanup_service import CleanupService
from minimappr.config import Settings
from minimappr.core.evidence_clip_config import ALERT_EVIDENCE_CATEGORY
from minimappr.core.evidence_clip_policy import EvidenceRetentionPolicy
from minimappr.storage import expired_row_scan
from tests.test_retention_policy_unreadable import KEEP_COYOTES, NOW_NS, SECONDS_PER_DAY, heard, settings, storage  # noqa: F401

DEFAULT_SECONDS = 10 * SECONDS_PER_DAY


def label_rule(label: str, *, seconds: int | None = None, keep: bool | None = None, **match) -> RetentionRule:
    return RetentionRule(
        f"{label}-{seconds}", 0, RetentionMatchCriteria(label=label, **match),
        RetentionActions(snippet_max_age_seconds=seconds, keep_snippets=keep), is_set_by_operator=True,
    )


def policy_of(*rules: RetentionRule) -> CleanupPolicy:
    return CleanupPolicy(1, CleanupDefaults(DEFAULT_SECONDS, DEFAULT_SECONDS), list(rules))


async def review(storage, detection_id: str, state: str, label: str | None = None) -> None:  # noqa: F811
    await storage.update_detection_review(
        detection_id=detection_id, review_state=state, review_label_id=None, review_label=label,
        review_label_category="wildlife" if label else None, review_notes=None, promote_to_training=False,
        training_example_kind=None, review_updated_ns=NOW_NS,
    )


def write(settings: Settings, payload: object) -> None:  # noqa: F811
    settings.retention_policy_path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize("tier", ["short", "ephemeral"])
async def test_a_call_corrected_to_a_kept_label_keeps_row_audio_and_artifact(storage, settings, tier: str) -> None:  # noqa: F811
    write(settings, KEEP_COYOTES)
    clips = {
        name: await heard(storage, settings, name, label, tier=tier)
        for name, label in {
            "corrected": "dog", "proposed": "dog", "rejected": "coyote", "corrected-away": "coyote", "dog": "dog",
        }.items()
    }
    await review(storage, "corrected", "confirmed", " Coyote ")
    await review(storage, "proposed", "unreviewed", "coyote")
    await review(storage, "rejected", "rejected")
    await review(storage, "corrected-away", "confirmed", "dog")
    artifacts = {}
    for name in ("corrected", "dog"):
        artifacts[name] = settings.snippet_dir.parent / f"{name}.bin"
        artifacts[name].write_bytes(b"x")
        async with storage.begin_batch():
            await storage._require_db().execute(
                "INSERT INTO large_artifacts (id, artifact_type, path, retention_tier, source_detection_id, created_ns, "
                "metadata_json) VALUES (?, 'test', ?, 'short', ?, 1, '{}')", (name, str(artifacts[name]), name),
            )
    service = CleanupService(settings=settings, storage=storage)
    for later_seconds in (0, 7 * SECONDS_PER_DAY):  # both orphan sweeps run twice
        summary = await service.run_housekeeping_cycle(now_ns=NOW_NS + later_seconds * 10**9)
        assert "error" not in str(summary).replace("_errors", "")
    kept = {row["id"] for row in await storage.list_detections(limit=50)}
    assert kept == {"corrected", "rejected", "corrected-away"} == {name for name, clip in clips.items() if clip.exists()}
    assert artifacts["corrected"].exists() and not artifacts["dog"].exists()


@pytest.mark.parametrize("rules, model_label, confirmed_label, expected_seconds", [
    ((label_rule("coyote", keep=True),), "dog", "coyote", None),
    ((label_rule("dog", seconds=60),), "dog", "coyote", 60),  # as without a review
    ((label_rule("dog", seconds=60),), "coyote", "dog", DEFAULT_SECONDS),  # not shortened by the second label
    ((label_rule("dog", seconds=60), label_rule("coyote", seconds=900)), "dog", "coyote", 900),
    ((label_rule("dog", seconds=60), label_rule("coyote", seconds=900)), "coyote", "dog", 900),
    ((label_rule("dog", keep=True), label_rule("coyote", seconds=900)), "dog", "coyote", None),
    # A person's word has no score, and is on no model's scale.
    ((label_rule("coyote", keep=True, confidence_min=0.9, birdnet_model_version="3.0"),), "dog", "coyote", None),
    ((label_rule("coyote", keep=True, confidence_min=0.9),), "coyote", None, None),
])
def test_the_longer_keeping_wins(rules, model_label, confirmed_label, expected_seconds) -> None:
    context = {"label": model_label, "confidence": 0.3, "review_state": "confirmed", "review_label": confirmed_label}
    policy = policy_of(*rules)
    assert policy.resolve_for_context(context).snippet_max_age_seconds == expected_seconds
    assert policy.resolve_for_context(context).artifact_max_age_seconds == DEFAULT_SECONDS
    proposed = {**context, "review_state": "unreviewed"}
    assert policy.resolve_for_context(proposed) == policy.resolve_for_context({"label": model_label, "confidence": 0.3})


def test_a_shortening_rule_for_the_confirmed_label_does_not_keep_an_expired_row() -> None:
    policy = policy_of(label_rule("coyote", seconds=60))
    context = {"label": "dog", "review_state": "confirmed", "review_label": "coyote"}
    asked = {"max_age_field": "snippet_max_age_seconds"}
    assert policy.operator_keeps_file(context, age_seconds=30, **asked)
    assert not policy.operator_keeps_file(context, age_seconds=900, **asked)


def test_evidence_follows_the_confirmed_label(settings) -> None:  # noqa: F811
    never = label_rule("dog", seconds=0)
    row = {
        "id": "evd-1", "category": ALERT_EVIDENCE_CATEGORY, "created_ns": 0, "label": "dog", "label_confidence": 0.9,
        "details_json": "{}", "review_state": "confirmed", "review_label": "coyote",
    }

    def expired(*rules: RetentionRule, **changes) -> bool:
        rules = [replace(rule) for rule in rules]
        evidence = EvidenceRetentionPolicy(policy_of(*rules), settings.evidence_clip_config())
        return evidence.expired_clip_ids([row | changes], NOW_NS) == ["evd-1"]

    assert expired(never)
    assert not expired(never, label_rule("coyote", keep=True))
    assert expired(never, label_rule("coyote", keep=True), review_state="unreviewed")


# --- a few kept rows per cycle -------------------------------------------------------------------


@pytest.fixture
def judged_ids(storage, monkeypatch) -> list[str]:  # noqa: F811
    """Pages of 5 rows, 10 kept rows a cycle; the ids whose keeping was asked for."""
    monkeypatch.setattr(
        expired_row_scan, "RETENTION_BATCHES",
        replace(expired_row_scan.RETENTION_BATCHES, policy_rows_per_batch=5, kept_rows_judged_per_cycle=10),
    )
    asked: list[str] = []
    real_judge = storage._judge

    async def judge(table, ids, *others):
        asked.extend(ids)
        return await real_judge(table, ids, *others)

    monkeypatch.setattr(storage, "_judge", judge)
    return asked


async def ids_left(storage) -> set[str]:  # noqa: F811
    return {row["id"] for row in await storage.list_detections(limit=500)}


@pytest.mark.parametrize("same_moment", [False, True])
async def test_kept_rows_are_judged_in_turns_and_hold_up_nobody(
    storage, settings, judged_ids, same_moment: bool  # noqa: F811
) -> None:
    write(settings, KEEP_COYOTES)
    for index in range(43):
        await heard(storage, settings, f"kept-{index}", "coyote", days_ago=100 if same_moment else 100 + index)
    await heard(storage, settings, "robin-newest", "robin", days_ago=31, has_audio=False)
    service = CleanupService(settings=settings, storage=storage)

    async def cycle(after_days: float = 0) -> None:
        judged_ids.clear()
        await service.run_housekeeping_cycle(now_ns=NOW_NS + int(after_days * SECONDS_PER_DAY * 10**9))

    seen: set[str] = set()
    await cycle()
    assert "robin-newest" not in await ids_left(storage)
    seen.update(judged_ids)
    for _ in range(4):
        await cycle()
        assert len(judged_ids) <= 15
        seen.update(judged_ids)
    assert {f"kept-{index}" for index in range(43)} <= seen

    # One that expires while a round over the old ones is under way goes at once.
    await heard(storage, settings, "robin-later", "robin", days_ago=29, has_audio=False)
    await cycle()
    assert "robin-later" in await ids_left(storage)
    await cycle(after_days=2)
    assert "robin-later" not in await ids_left(storage)
    # So does one stored late, once the round reaches it.
    await heard(storage, settings, "robin-late", "robin", days_ago=120, has_audio=False)
    for _ in range(12):
        await cycle(after_days=2)
    assert await ids_left(storage) == {f"kept-{index}" for index in range(43)}


async def test_many_newly_expired_kept_rows_do_not_hide_an_ordinary_one(storage, settings, judged_ids) -> None:  # noqa: F811
    write(settings, KEEP_COYOTES)
    service = CleanupService(settings=settings, storage=storage)
    await service.run_housekeeping_cycle(now_ns=NOW_NS)
    for index in range(23):  # all of one moment: a place within it must be remembered
        await heard(storage, settings, f"kept-{index}", "coyote", days_ago=29)
    await heard(storage, settings, "robin", "robin", days_ago=28.5, has_audio=False)
    for _ in range(3):
        await service.run_housekeeping_cycle(now_ns=NOW_NS + 2 * SECONDS_PER_DAY * 10**9)
    assert "robin" not in await ids_left(storage)


@pytest.mark.parametrize("restarted", [False, True])
async def test_a_changed_rule_or_review_reaches_every_kept_row(storage, settings, judged_ids, restarted: bool) -> None:  # noqa: F811
    write(settings, KEEP_COYOTES)
    for index in range(33):
        await heard(storage, settings, f"kept-{index}", "coyote", days_ago=100 + index)
    await heard(storage, settings, "corrected", "dog", days_ago=131)
    await review(storage, "corrected", "confirmed", "coyote")
    service = CleanupService(settings=settings, storage=storage)
    for _ in range(2):
        await service.run_housekeeping_cycle(now_ns=NOW_NS)
    if restarted:
        service = CleanupService(settings=settings, storage=storage)
    await review(storage, "corrected", "unreviewed")
    for _ in range(9):
        await service.run_housekeeping_cycle(now_ns=NOW_NS)
    assert await ids_left(storage) == {f"kept-{index}" for index in range(33)}
    write(settings, {"rules": [{"id": "owls", "match": {"label": "owl"}, "actions": {"keep_snippets": True}}]})
    for _ in range(9):
        await service.run_housekeeping_cycle(now_ns=NOW_NS)
    assert await ids_left(storage) == set()


async def test_a_review_between_the_decision_and_the_deletion_counts(storage, settings, monkeypatch) -> None:  # noqa: F811
    write(settings, KEEP_COYOTES)
    clip = await heard(storage, settings, "late", "dog", tier="ephemeral", days_ago=0.02)
    real_judge = storage._judge

    async def judge_then_review(*arguments):
        judged = await real_judge(*arguments)
        await review(storage, "late", "confirmed", "coyote")
        return judged

    monkeypatch.setattr(storage, "_judge", judge_then_review)
    service = CleanupService(settings=settings, storage=storage)
    for _ in range(2):
        await service.run_housekeeping_cycle(now_ns=NOW_NS)
    assert await ids_left(storage) == {"late"} and clip.exists()
