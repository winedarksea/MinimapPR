"""The browser harness's JSON fixtures must be what the server really answers.

See ``ux_fixture_recorder``. After a deliberate change of a model or route, rewrite the files with
``UX_FIXTURES_UPDATE=1`` and look at the diff: a browser test may need the new field.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from minimappr.models import AlertStatus, BirdEntityListResponse, DetectionEvent, TrackState, ZoneSpec
from tests.ux_fixture_recorder import FIXTURE_DIR, fixture_text, record_scene

UPDATE_VARIABLE = "UX_FIXTURES_UPDATE"
# Values depend on this machine's settings or on run-time counters; only keys and types are compared.
SHAPE_ONLY_FIXTURES = {"config", "fusion_status"}


@pytest.fixture
def recorded(monkeypatch, tmp_path) -> dict[str, Any]:
    scene = record_scene(monkeypatch, tmp_path)
    if os.environ.get(UPDATE_VARIABLE) == "1":
        FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        for name, value in scene.items():
            (FIXTURE_DIR / f"{name}.json").write_text(fixture_text(value), encoding="utf-8")
    return scene


def _committed(name: str) -> Any:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _shape_differences(expected: Any, actual: Any, path: str) -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences = [f"{path}.{key}: not in the fixture" for key in expected.keys() - actual.keys()]
        differences += [f"{path}.{key}: no longer sent" for key in actual.keys() - expected.keys()]
        for key in expected.keys() & actual.keys():
            differences += _shape_differences(expected[key], actual[key], f"{path}.{key}")
        return differences
    if isinstance(expected, list) and isinstance(actual, list):
        # The first records are enough to name a changed field.
        return [
            difference
            for index, (expected_item, actual_item) in enumerate(zip(expected[:1], actual[:1]))
            for difference in _shape_differences(expected_item, actual_item, f"{path}[{index}]")
        ]
    if expected is None or actual is None:
        return []

    def kind(value: Any) -> str:
        return "number" if type(value) in (int, float) else type(value).__name__

    return [] if kind(expected) == kind(actual) else [f"{path}: {kind(expected)} is now {kind(actual)}"]


def test_fixture_files_match_what_the_server_answers(recorded) -> None:
    assert {path.stem for path in FIXTURE_DIR.glob("*.json")} == set(recorded)
    stale: list[str] = []
    for name, value in recorded.items():
        if name in SHAPE_ONLY_FIXTURES:
            stale += _shape_differences(value, _committed(name), name)
        elif _committed(name) != value:
            fields = _shape_differences(value, _committed(name), name)
            stale += fields or [f"{name}: same fields, other values"]
    assert not stale, f"Rewrite with {UPDATE_VARIABLE}=1 and review the diff:\n" + "\n".join(stale)


def test_records_survive_their_server_models_unchanged() -> None:
    for record in [*_committed("detections"), *_committed("analytics_label_detail")["recent"]]:
        assert DetectionEvent.model_validate(record).model_dump(mode="json") == record
    for record in _committed("tracks"):
        assert set(record) <= set(TrackState.model_fields)
        TrackState.model_validate(record)
    for record in _committed("zones"):
        ZoneSpec.model_validate(record)
    entities = _committed("entities")
    assert BirdEntityListResponse.model_validate(entities).model_dump(mode="json") == entities


def test_scene_has_the_cases_the_browser_tests_rely_on() -> None:
    calls = {record["id"]: record for record in _committed("detections")}
    now_ns = _committed("clock")["now_ns"]
    assert calls["call-0"]["label"] == calls["call-1"]["label"] == "American Robin"
    assert calls["call-0"]["spatial_display_mode"] == "localized"
    assert calls["call-1"]["spatial_display_mode"] == "node_only"
    assert _committed("entities")["entities"][0]["canonical_detection_id"] == "call-1"
    assert calls["call-3"]["feature_summary"]["localization_solve_bearing"]["range_observable"] is False
    assert calls["call-4"]["snippet_path"] is None
    assert (now_ns - calls["call-5"]["timestamp_ns"], now_ns - calls["call-5"]["tor_ns"]) == (180 * 10**9, 2 * 10**9)
    assert {node["id"]: node["health_status"] for node in _committed("nodes")} == {
        "creek": "online", "orchard": "online", "ridge": "offline",
    }
    assert {alert["status"] for alert in _committed("alerts")} == {status.value for status in AlertStatus}


def test_times_are_whole_milliseconds_so_javascript_keeps_them_exact() -> None:
    def check(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key.endswith("_ns") and isinstance(child, int):
                    assert child % 1_000_000 == 0, f"{path}.{key}"
                check(child, f"{path}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                check(child, f"{path}[{index}]")

    for path in FIXTURE_DIR.glob("*.json"):
        if path.stem not in SHAPE_ONLY_FIXTURES:
            check(json.loads(path.read_text(encoding="utf-8")), path.stem)
