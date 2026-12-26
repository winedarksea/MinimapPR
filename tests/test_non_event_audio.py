"""Silence, wind and plain scenes keep their entry but no audio."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import minimappr
from minimappr.core.non_event_audio import NON_EVENT_LABELS, is_non_event
from tests.entity_alert_scene import DEN_M, EntityAlertScene, entity_alert_scene

AUDIO_KEPT = {"snippet_retention_seconds": 86_400}
CANDIDATE_BAR = 0.05
ANIMAL_BAR = 0.2
ANY_RULE = [{"id": "any", "when": {"labels": ["wind", "silence"]}, "actions": [{"type": "alert"}]}]


def _member(member_id: str, label: str, confidence: float = 0.5) -> dict:
    return {"member_id": member_id, "label": label, "confidence": confidence}


def _is_non_event(label: str, scores: dict | None = None, **features) -> bool:
    return is_non_event(
        label, scores or {}, features, coyote_candidate_min_score=CANDIDATE_BAR, animal_min_score=ANIMAL_BAR
    )


def test_every_listed_label_is_one_yamnet_can_give() -> None:
    class_map = Path(minimappr.__file__).parent / "assets/yamnet/assets/yamnet_class_map.csv"
    with class_map.open(encoding="utf-8", newline="") as handle:
        assert NON_EVENT_LABELS <= {row["display_name"].lower() for row in csv.DictReader(handle)}


@pytest.mark.parametrize("label", ["Silence", "wind", "White noise", "Outside, rural or natural"])
def test_a_listed_label_is_no_event_also_as_a_guess(label) -> None:
    assert _is_non_event(label)
    guess = [_member("yamnet", "unknown", 0.1), _member("birdnet", "unknown", 0.0)]
    assert _is_non_event(label, abstention_recovered_from="yamnet", ensemble=guess)
    assert _is_non_event(label, ensemble=guess, chain=[{"stage_id": "drone_head", "label": "ambient"}])


@pytest.mark.parametrize(
    "label",
    ["Speech", "Vehicle", "Noise", "Environmental noise", "Hiss", "Rain", "Rustle", "Animal", "Wind chime",
     "Train horn", "unknown", "house sparrow"],
)
def test_other_labels_are_left_alone(label) -> None:
    assert not _is_non_event(label)


def test_what_another_classifier_found_saves_the_audio() -> None:
    assert not _is_non_event("Wind", ensemble=[_member("yamnet", "Wind"), _member("birdnet", "blue jay", 0.1)])
    assert not _is_non_event("Wind", chain=[{"stage_id": "drone_head", "label": "drone"}])
    assert not _is_non_event("Wind", **{"yamnet:chain": [{"stage_id": "drone_head", "label": "drone"}]})


def test_only_a_coyote_the_score_does_not_rule_out_saves_the_audio() -> None:
    head = {"chain": [{"stage_id": "drone_head", "label": "coyote"}]}
    assert _is_non_event("Wind", **head, **{"birdnet:coyote_score": 0.049})
    assert not _is_non_event("Wind", **head, **{"birdnet:coyote_score": 0.05})
    assert not _is_non_event("Wind", **head)  # no BirdNET to ask


@pytest.mark.parametrize("animal", ["Animal", "Wild animals", "Bird", "Howl", "Owl", "Yip", "Frog", "Insect", "yamnet:Bark"])
def test_an_animal_scored_beside_the_label_saves_the_audio(animal) -> None:
    assert not _is_non_event("Wind", {"Wind": 0.4, animal: 0.2})
    assert _is_non_event("Wind", {"Wind": 0.4, animal: 0.19})


def test_other_scores_beside_the_label_do_not_save_the_audio() -> None:
    scores = {"Speech": 0.9, "Vehicle": 0.9, "Rain": 0.9, "drone_head:coyote": 0.99, "drone_head:ambient": 0.9}
    assert _is_non_event("Wind", scores, **{"birdnet:coyote_score": 0.0})


# --- through the pipeline -----------------------------------------------------------------------


@pytest.fixture
async def scene(tmp_path: Path):
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, **AUDIO_KEPT)
    yield scene
    await scene.close()


async def _rows(scene: EntityAlertScene) -> list[dict]:
    """Newest first; a row and its file must agree."""
    rows = await scene.storage.list_detections(limit=20)
    stored_files = {path.name for path in scene.fusion.settings.snippet_dir.glob("*.wav")}
    assert stored_files == {Path(row["snippet_path"]).name for row in rows if row["snippet_path"]}
    return rows


async def test_silence_saves_an_entry_and_no_file(scene) -> None:
    await scene.hear(0, label="Silence", confidence=0.9, position_m=DEN_M)
    (row,) = await _rows(scene)
    assert (row["label"], row["snippet_path"]) == ("Silence", None)
    assert list(scene.fusion.settings.evidence_clip_dir.glob("*")) == []


async def test_a_bird_under_wind_keeps_its_audio(scene) -> None:
    ensemble = [_member("yamnet", "Wind", 0.6), _member("birdnet", "blue jay", 0.5)]
    await scene.hear(0, label="Wind", confidence=0.6, position_m=DEN_M, features={"ensemble": ensemble})
    (row,) = await _rows(scene)
    assert row["snippet_path"]


async def test_a_faint_animal_under_wind_keeps_its_audio_and_the_bar_is_a_live_setting(scene) -> None:
    call = {"label": "Wind", "confidence": 0.6, "position_m": DEN_M, "extra_scores": {"Animal": 0.25}}
    await scene.hear(0, **call)
    scene.fusion.settings.non_event_animal_min_score = 0.3
    await scene.hear(1_000, **call)
    newer, older = await _rows(scene)
    assert (bool(older["snippet_path"]), newer["snippet_path"]) == (True, None)


async def test_a_coyote_candidate_under_wind_keeps_its_audio(scene) -> None:
    await scene.hear(0, label="Wind", confidence=0.6, position_m=DEN_M, features={"birdnet:coyote_score": 0.05})
    (row,) = await _rows(scene)
    assert row["snippet_path"]
