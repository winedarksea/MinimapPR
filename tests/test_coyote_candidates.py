"""Coyote candidates: which clips are kept, what may bar them, and the alert rule on their score."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.coyote_score import coyote_score_from_features
from minimappr.config import Settings
from minimappr.core.alert_evidence import AlertEvidenceRecorder
from minimappr.core.assembly import carried_over_feature_summary
from minimappr.core.coyote_candidate_config import (
    COYOTE_CANDIDATE_CATEGORY,
    COYOTE_RANDOM_SAMPLE_CATEGORY,
    coyote_candidate_setting_errors,
)
from minimappr.core.evidence_clip_config import NANOSECONDS_PER_SECOND
from minimappr.core.rules import default_rules
from minimappr.evidence_clip_retention import run_evidence_clip_retention, run_evidence_orphan_sweep
from tests.entity_alert_scene import COYOTE, COYOTE_ALERT, DEN_M, SAMPLE_RATE_HZ, EntityAlertScene, entity_alert_scene
from tests.test_alert_evidence import add_square_zone, barred_utterance
from tests.test_speech_utterance_pipeline import _pipeline

AUDIO_KEPT = {"snippet_retention_seconds": 86_400}
NO_RULES = [{"id": "never", "when": {"labels": ["nothing"]}, "actions": [{"type": "alert"}]}]
DAY_SECONDS = 86_400
HALF_YEAR_SECONDS = 180 * DAY_SECONDS


def scored(score: float | None) -> dict:
    return {} if score is None else {"birdnet:coyote_score": score}


async def clips(scene: EntityAlertScene, category: str = COYOTE_CANDIDATE_CATEGORY) -> list[dict]:
    await scene.fusion.alert_evidence.clips.join()
    rows = await scene.storage.fetch_between_batches(
        "SELECT * FROM evidence_clips WHERE category = ? ORDER BY event_time_ns", (category,)
    )
    for row in rows:
        assert (scene.fusion.settings.evidence_clip_dir / row["file_name"]).stat().st_size > SAMPLE_RATE_HZ
    return [dict(row) for row in rows]


@pytest.fixture
async def scene(tmp_path: Path):
    scene = await entity_alert_scene(tmp_path, rules=NO_RULES, **AUDIO_KEPT)
    yield scene
    await scene.close()


async def test_every_scored_clip_from_the_bar_on_is_kept_whatever_its_label(scene) -> None:
    """The second and third calls are merged into the first one's report, which stores no audio of theirs."""
    scene.fusion.settings.coyote_candidate_spacing_seconds = 0.0
    await scene.hear(0, position_m=DEN_M, features=scored(0.9))
    await scene.hear(10, position_m=DEN_M, features=scored(0.05))
    await scene.hear(20, features=scored(0.6))
    await scene.hear(200, label="Wind", confidence=0.1, features=scored(0.3))
    await scene.hear(300, label="unknown", confidence=0.0, features=scored(0.2))
    await scene.hear(400, position_m=DEN_M, features=scored(0.0499))
    await scene.hear(500, position_m=DEN_M, features=scored(None))
    kept = await clips(scene)
    assert [(row["label"], row["score"]) for row in kept] == [(COYOTE, value) for value in (0.9, 0.05, 0.6, 0.3, 0.2)]
    assert json.loads(kept[3]["details_json"])["label"] == "Wind"  # what the server called it
    assert json.loads(kept[3]["details_json"])["coyote_score"] == 0.3
    assert scene.fusion.coyote_candidates.snapshot() == {
        "clips_scored": 6, "clips_without_score": 1, "candidates_seen": 5,
    }


async def test_only_the_best_of_a_night_stay(scene) -> None:
    scene.fusion.settings.coyote_candidate_clips_per_night = 2
    for at_s, score in ((0, 0.3), (100, 0.2), (200, 0.9), (300, 0.1)):
        await scene.hear(at_s, features=scored(score))
    assert [row["score"] for row in await clips(scene)] == [0.3, 0.9]
    assert len(list(scene.fusion.settings.evidence_clip_dir.glob("*"))) == 2


async def test_one_call_or_bout_takes_one_place(scene) -> None:
    """The omni and the localized clip of a call hold the same sound; so do overlapping renders."""
    for at_s, position_m, score in ((0, None, 0.3), (0, DEN_M, 0.6), (30, DEN_M, 0.4), (59, None, 0.5), (60, None, 0.2)):
        await scene.hear(at_s, position_m=position_m, features=scored(score))
    kept = await clips(scene)
    assert [row["score"] for row in kept] == [0.6, 0.2]
    assert len(list(scene.fusion.settings.evidence_clip_dir.glob("*"))) == 2


async def test_the_random_sample_holds_what_saves_no_audio_otherwise(tmp_path: Path) -> None:
    """It is there to find what the score misses, such as a faint coyote under wind."""
    scene = await entity_alert_scene(tmp_path, rules=NO_RULES, coyote_random_clips_per_night=5, **AUDIO_KEPT)
    try:
        labels = ["Wind", "Silence", "Outside, rural or natural", "Rustle"]
        for index, label in enumerate(labels):
            await scene.hear(100 * index, label=label, confidence=0.2, features=scored(0.01))
        assert [row["label"] for row in await clips(scene, COYOTE_RANDOM_SAMPLE_CATEGORY)] == labels
        await add_square_zone(scene, "private", DEN_M, 2.0, zone_type="exclusion_zone")
        await scene.hear(900, label="Wind", position_m=DEN_M, features=scored(0.01))
        assert len(await clips(scene, COYOTE_RANDOM_SAMPLE_CATEGORY)) == len(labels)
    finally:
        await scene.close()


async def test_the_random_sample_is_a_limited_category_of_its_own(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=NO_RULES, coyote_random_clips_per_night=2, **AUDIO_KEPT)
    try:
        draws = iter([0.5, 0.1, 0.4, 0.9, 0.3, 0.2])
        scene.fusion.coyote_candidates._draw_random = lambda: next(draws)
        await scene.hear(0, label="Rustle", features=scored(0.9))  # a candidate takes no draw
        for index in range(5):
            await scene.hear(100 * (index + 1), label="Rustle", features=scored(0.01))
        assert [row["score"] for row in await clips(scene, COYOTE_RANDOM_SAMPLE_CATEGORY)] == [0.5, 0.9]
        # Audio no rule lets us store is no part of the sample.
        await scene.hear(1_000, label="unknown", confidence=0.0)
        assert scene.fusion.coyote_candidates._random_draws.kept == [0.5, 0.9]
    finally:
        await scene.close()


# --- privacy ------------------------------------------------------------------------------------


async def test_what_yamnet_takes_for_speech_does_not_cost_a_candidate(scene) -> None:
    await scene.hear(0, position_m=DEN_M, features=scored(0.5), extra_scores={"Speech": 0.9})
    await scene.hear(100, label="speech", features=scored(0.5))
    kept = await clips(scene)
    assert len(kept) == 2
    # Nor does the housekeeping take it for a speech recording afterwards.
    await run_evidence_clip_retention(
        settings=scene.fusion.settings, storage=scene.storage, now_ns=kept[0]["created_ns"] + 1, dry_run=False
    )
    assert len(await clips(scene)) == 2


async def test_an_exclusion_zone_bars_a_candidate(scene) -> None:
    await add_square_zone(scene, "private", DEN_M, 2.0, zone_type="exclusion_zone")
    await scene.hear(0, position_m=DEN_M, features=scored(0.9))
    assert await clips(scene) == []


async def test_speech_barred_by_the_speech_pipeline_takes_the_candidate_with_it(scene) -> None:
    await scene.fusion.alert_evidence.on_speech_barred(barred_utterance(0))
    await scene.hear(0, features=scored(0.9))
    assert await clips(scene) == []
    await scene.hear(100, features=scored(0.9))
    assert len(await clips(scene)) == 1
    await scene.fusion.alert_evidence.on_speech_barred(barred_utterance(100))
    assert await clips(scene) == []


@pytest.mark.parametrize("speech_audio_kept", [False, True])
async def test_text_only_speech_takes_every_kind_of_clip_with_it(tmp_path: Path, speech_audio_kept: bool) -> None:
    scene = await entity_alert_scene(tmp_path, coyote_random_clips_per_night=5, **AUDIO_KEPT)
    try:
        await scene.hear(0, position_m=DEN_M, features=scored(0.9))  # an alert and a candidate
        await scene.hear(0.1, label="Rustle", features=scored(0.01))
        await scene.hear(500, label="Rustle", features=scored(0.01))
        await scene.end_grace()
        await scene.fusion.alert_evidence.clips.join()
        clip_dir = scene.fusion.settings.evidence_clip_dir
        assert len(list(clip_dir.glob("*"))) == 4
        pipeline, *_ = _pipeline(
            tmp_path=tmp_path,
            storage=scene.storage,
            settings_overrides={"speech_audio_retention_enabled": speech_audio_kept},
        )
        pipeline.add_barred_speech_listener(scene.fusion.alert_evidence.on_speech_barred)
        await pipeline.process_utterance(barred_utterance(0))
        assert len(list(clip_dir.glob("*"))) == (4 if speech_audio_kept else 1)
    finally:
        await scene.close()


async def test_the_operators_audio_opt_outs_cover_candidates(tmp_path: Path) -> None:
    policy_path = tmp_path / "retention.json"
    scene = await entity_alert_scene(tmp_path, rules=NO_RULES, retention_policy_path=policy_path)  # keeps no audio
    try:
        await scene.hear(0, features=scored(0.9))
        assert await clips(scene) == []
        scene.fusion.settings.snippet_retention_seconds = DAY_SECONDS
        no_coyotes = {"id": "x", "priority": 1, "match": {"label": COYOTE}, "actions": {"snippet_max_age_seconds": 0}}
        policy_path.write_text(json.dumps({"rules": [no_coyotes]}), encoding="utf-8")
        await scene.hear(100, label="Wind", features=scored(0.9))
        assert await clips(scene) == []
        policy_path.unlink()
        await scene.hear(200, label="Wind", features=scored(0.9))
        assert len(await clips(scene)) == 1
    finally:
        await scene.close()


# --- limits and cleanup -------------------------------------------------------------------------


async def test_candidates_outlive_alert_evidence_and_go_after_180_days(scene) -> None:
    await scene.hear(0, position_m=DEN_M, features=scored(0.9))
    (clip,) = await clips(scene)
    assert scene.fusion.alert_evidence.audio_budget.held_bytes == 0
    settings, storage = scene.fusion.settings, scene.storage

    async def after(age_seconds: float) -> int:
        now_ns = clip["created_ns"] + int(age_seconds * NANOSECONDS_PER_SECOND)
        await run_evidence_clip_retention(settings=settings, storage=storage, now_ns=now_ns, dry_run=False)
        await run_evidence_orphan_sweep(settings=settings, storage=storage, now_ns=now_ns, dry_run=False)
        return len(await clips(scene))

    assert await after(HALF_YEAR_SECONDS - DAY_SECONDS) == 1
    assert await after(HALF_YEAR_SECONDS + 1) == 0
    assert list(settings.evidence_clip_dir.glob("*")) == []


def test_the_night_runs_from_noon_to_noon() -> None:
    from datetime import datetime

    policy = Settings().evidence_clip_config().policy_for(COYOTE_CANDIDATE_CATEGORY)

    def night(*moment: int) -> str:
        return policy.quota_period(int(datetime(*moment).timestamp()) * NANOSECONDS_PER_SECOND)

    assert night(2026, 12, 11, 21) == night(2026, 12, 12, 11, 59) == "2026-12-11"
    assert night(2026, 12, 12, 12) == "2026-12-12"


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({}, None),
        ({"coyote_label_min_score": 1.2}, "coyote_label_min_score"),
        ({"coyote_label_min_score": 0.01}, "coyote_candidate_min_score"),
        ({"coyote_candidate_clips_per_night": -1}, "coyote_candidate_clips_per_night"),
        ({"coyote_candidate_day_start_hour": 24}, "coyote_candidate_day_start_hour"),
        ({"coyote_candidate_spacing_seconds": -1.0}, "coyote_candidate_spacing_seconds"),
    ],
)
def test_settings_are_checked(change, error) -> None:
    settings = Settings()
    for key, value in change.items():
        setattr(settings, key, value)
    errors = coyote_candidate_setting_errors(settings)
    assert (errors == []) if error is None else errors[0].startswith(error)


async def test_a_failure_while_considering_a_clip_does_not_cost_the_detection(scene, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("no budget")

    monkeypatch.setattr(AlertEvidenceRecorder, "request_for", broken)
    await scene.hear(0, position_m=DEN_M, features=scored(0.9))
    assert len(await scene.storage.list_detections(limit=5)) == 1


async def test_considering_a_clip_writes_nothing_itself(scene, monkeypatch) -> None:
    """The caller is the classification worker: only the background writer may touch the disk."""
    submitted = []
    monkeypatch.setattr(scene.fusion.alert_evidence.clips, "submit", submitted.append)
    await scene.hear(0, features=scored(0.9))
    assert [request.category for request in submitted] == [COYOTE_CANDIDATE_CATEGORY]
    assert np.asarray(submitted[0].audio.samples).size == SAMPLE_RATE_HZ
    assert not scene.fusion.settings.evidence_clip_dir.exists()


# --- the alert rule -----------------------------------------------------------------------------


async def test_the_coyote_alert_goes_by_the_score_when_there_is_one(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=None)  # the default rules
    try:
        await scene.hear(0, confidence=0.95, position_m=DEN_M, features=scored(0.19))
        assert await scene.alerts() == []
        # A real coyote: weak label, strong score. The second call is merged into the first report.
        await scene.hear(10, confidence=0.33, position_m=DEN_M, features=scored(0.65))
        await scene.end_grace()
        (alert,) = await scene.alerts()
        assert alert["payload"]["evidence"]["coyote_score"] == 0.65
    finally:
        await scene.close()


async def test_without_a_score_the_coyote_alert_goes_by_confidence_as_before(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=None)
    try:
        await scene.hear(0, confidence=0.39, position_m=DEN_M)
        await scene.end_grace()
        assert await scene.alerts() == []
        await scene.hear(10, confidence=0.41, position_m=DEN_M)
        await scene.end_grace()
        assert len(await scene.alerts()) == 1
    finally:
        await scene.close()


async def test_a_call_placed_at_its_animals_known_position_is_judged_by_its_own_score(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=None)
    try:
        await scene.hear(0, position_m=DEN_M, features=scored(0.1))
        await scene.hear(10, features=scored(0.7))  # not localized; the animal is
        await scene.end_grace()
        assert len(await scene.alerts()) == 1
    finally:
        await scene.close()


def test_a_merged_row_does_not_inherit_another_calls_score() -> None:
    carried = carried_over_feature_summary({"feature_summary": {"birdnet:coyote_score": 0.9, "model": "yamnet"}})
    assert carried == {"model": "yamnet"}
    assert coyote_score_from_features({"birdnet:coyote_score": 0.1, "head:coyote_score": 0.4}) == 0.4


async def test_a_rule_for_several_species_judges_only_its_coyotes_by_the_score(tmp_path: Path) -> None:
    when = {"labels": [COYOTE, "fox"], "min_confidence": 0.5, "min_candidate_score": 0.2}
    rules = [{"id": "canids", "when": when, "actions": [{"type": "alert", "destination": "cop"}]}]
    scene = await entity_alert_scene(tmp_path, rules=rules)
    try:
        await scene.hear(0, label="fox", confidence=0.9, features=scored(0.0))
        await scene.hear(100, confidence=0.9, features=scored(0.1))
        await scene.end_grace()
        assert [alert["payload"]["evidence"]["label"] for alert in await scene.alerts("canids")] == ["fox"]
    finally:
        await scene.close()


def test_the_default_rule_uses_both_minimums() -> None:
    (rule,) = [rule for rule in default_rules() if rule.rule_id == COYOTE_ALERT]
    assert (rule.condition.min_candidate_score, rule.condition.min_confidence) == (0.2, 0.4)
