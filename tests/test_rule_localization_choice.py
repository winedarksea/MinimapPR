"""The alert position choice: any / direction or position / position only / only when not localized."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest

from minimappr.core.pipeline_graph import _rule_condition_summary
from minimappr.core.rules import ConfigRuleEngine, RuleDef, default_rules
from minimappr.models import DetectionEvent, TrackState
from tests.bird_entity_helpers import seconds
from tests.entity_alert_scene import DEN_M, entity_alert_scene, modality_rule

CHOICES = {
    "any": [],
    "direction_or_position": ["localized"],
    "position_only": ["position_only"],
    "not_localized": ["omni"],
}
CHOICE_RULES = [modality_rule(rule_id, modalities) for rule_id, modalities in CHOICES.items()]

RANGE_MODES = [None, "range_refined", "range_asymptotic", "range_boundary", "range_bearing_projected", "unheard_of"]
RANGE_OBSERVABILITIES = [None, 0.0, 0.05, 0.10, 0.11, 1.0]


def _detection(modality: str, **features) -> DetectionEvent:
    return DetectionEvent(
        id="det-1", timestamp_ns=seconds(0), position_m=DEN_M, confidence=0.8, gdop=1.0,
        label="coyote", label_category="wildlife", label_confidence=0.9, reference_sensor="n:ch0",
        reporting_modality=modality, feature_summary=features,
    )


async def _matching_choices(tmp_path: Path, detection: DetectionEvent) -> set[str]:
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"rules": CHOICE_RULES}), encoding="utf-8")
    results = await ConfigRuleEngine(path).evaluate(detection=detection)
    assert {result.reason for result in results if not result.matched} <= {"reporting_modality"}
    return {result.rule_id for result in results if result.matched}


@pytest.mark.parametrize(
    ("detection", "expected"),
    [
        (_detection("omni"), {"any", "not_localized"}),
        (
            _detection("localized", localization_range_projection_mode="range_asymptotic"),
            {"any", "direction_or_position"},
        ),
        (_detection("localized", localization_range_observability=0.02), {"any", "direction_or_position"}),
        (
            _detection("localized", localization_range_projection_mode="range_refined"),
            {"any", "direction_or_position", "position_only"},
        ),
    ],
    ids=["not_localized", "bearing_only_range_mode", "bearing_only_weak_range", "position"],
)
async def test_each_choice_against_each_kind_of_detection(tmp_path: Path, detection, expected) -> None:
    assert await _matching_choices(tmp_path, detection) == expected


async def test_saved_localized_rules_match_exactly_the_detections_with_a_direction_or_a_position(tmp_path: Path) -> None:
    for modality, range_mode, observability in product(["localized", "omni"], RANGE_MODES, RANGE_OBSERVABILITIES):
        detection = _detection(
            modality,
            localization_range_projection_mode=range_mode,
            localization_range_observability=observability,
        )
        matched = "direction_or_position" in await _matching_choices(tmp_path, detection)
        assert matched == (modality == "localized")  # the comparison old rules were saved for
        assert matched == (detection.spatial_display_mode in {"bearing_only", "localized"})


async def test_a_bearing_only_call_is_not_given_the_position_of_the_report_it_was_merged_into(tmp_path: Path) -> None:
    """An absorbed call keeps the report's feature_summary, so only its display mode tells the two apart."""
    report = _detection("localized", localization_range_projection_mode="range_refined")
    call = report.model_copy(update={"spatial_display_mode": "bearing_only"})
    assert "position_only" not in await _matching_choices(tmp_path, call)


async def test_a_track_rule_that_needs_a_position_does_not_fire_without_a_detection(tmp_path: Path) -> None:
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"rules": [modality_rule("r", ["position_only"]) | {"scope": "track"}]}), encoding="utf-8")
    track = TrackState(
        id="trk-1", first_seen_ns=seconds(0), last_seen_ns=seconds(1), position_m=DEN_M,
        velocity_mps=(0.0, 0.0, 0.0), label="coyote", confidence=0.9, update_count=2, status="confirmed",
    )
    (result,) = await ConfigRuleEngine(path).evaluate(track=track)
    assert not result.matched


async def test_the_choices_through_the_whole_alert_path(tmp_path: Path) -> None:
    """One animal: heard as a direction only, then placed."""
    scene = await entity_alert_scene(tmp_path, rules=CHOICE_RULES)

    async def alerted() -> set[str]:
        return {rule_id for rule_id in CHOICES if await scene.alerts(rule_id)}

    try:
        await scene.hear(0, position_m=DEN_M, range_projection_mode="range_asymptotic")
        await scene.end_grace()
        assert await alerted() == {"any", "direction_or_position"}
        await scene.hear(5, position_m=DEN_M)
        await scene.end_grace()
        assert await alerted() == {"any", "direction_or_position", "position_only"}
    finally:
        await scene.close()


@pytest.mark.parametrize("rule_id", ["coyote_alert", "drone_alert"])
def test_coyote_and_drone_default_to_direction_or_position(rule_id: str) -> None:
    rule = next(rule for rule in default_rules() if rule.rule_id == rule_id)
    assert rule.condition.reporting_modalities == {"localized"}
    assert "direction or position" in _rule_condition_summary(rule)


@pytest.mark.parametrize(
    ("modalities", "shown"),
    [
        (["localized"], "direction or position"),
        (["position_only"], "position only"),
        (["omni"], "not localized"),
        (["bearing_only"], "bearing_only"),
    ],
)
def test_the_pipeline_page_names_the_choice(modalities: list[str], shown: str) -> None:
    summary = _rule_condition_summary(RuleDef.from_dict(modality_rule("r", modalities)))
    assert f"position: {shown};" in summary
