"""``GET /api/v1/zones/{id}/usage``: what a person is told before a zone moves or goes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.main import app

SQUARE = [[40.0, -88.0], [40.0, -87.999], [40.001, -87.999], [40.001, -88.0]]
CAMERA_ID = "porch-camera"


@pytest.fixture
def rules_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"rules": []}), encoding="utf-8")
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_RULES_CONFIG_PATH", str(path))
    monkeypatch.setenv("MINIMAPPR_FUSION_WORKER_COUNT", "1")
    monkeypatch.setenv("MINIMAPPR_SPEECH_CAPTURE_DENY_ZONE_IDS", "Garden, bedroom")
    monkeypatch.setenv("MINIMAPPR_SPEECH_CAPTURE_ALLOW_ZONE_IDS", "porch")
    return path


def _put_zone(client: TestClient, zone_id: str, zone_type: str = "interest_zone", properties: dict | None = None) -> None:
    zone = {"id": zone_id, "name": zone_id.title(), "zone_type": zone_type, "polygon_geo": SQUARE,
            "properties": properties or {}}
    assert client.put(f"/api/v1/zones/{zone_id}", json=zone).status_code == 200


def _rule(rule_id: str, zone_ids: list[str], enabled: bool = True) -> dict:
    return {"id": rule_id, "enabled": enabled, "scope": "detection", "when": {"zone_ids": zone_ids},
            "actions": [{"type": "alert", "destination": "cop", "priority": "high", "payload": {}}]}


def test_every_kind_of_use_is_named(rules_path: Path) -> None:
    with TestClient(app) as client:
        _put_zone(client, "Garden", "exclusion_zone")
        rules = [_rule("drone", ["garden", "pond"]), _rule("old", ["GARDEN"], enabled=False), _rule("else", ["pond"])]
        assert client.put("/api/v1/rules", json={"rules": rules}).status_code == 200
        camera = {"id": CAMERA_ID, "position_m": [0, 0, 2], "capabilities": ["ptz_camera"], "sensors": []}
        answer = client.post("/api/v1/nodes", json=camera)
        assert answer.status_code == 201, answer.text
        # The camera compares ids without regard to case, so this blocks it.
        safety = {"no_go_zone_ids": ["garden"]}
        assert client.patch(f"/api/v1/nodes/{CAMERA_ID}/safety", json=safety).status_code == 200

        assert client.get("/api/v1/zones/Garden/usage").json() == {
            "zone_id": "Garden",
            "no_go_node_ids": [CAMERA_ID],
            "speech_capture": "denied",
            "rules": [{"id": "drone", "enabled": True}, {"id": "old", "enabled": False}],
            "discards_sounds": "all",
            "has_sounds_reported_only_inside": False,
        }


def test_a_zone_nobody_uses(rules_path: Path) -> None:
    with TestClient(app) as client:
        # The speech lists are compared exactly, and the allow list is not in force.
        for zone_id in ("garden", "porch"):
            _put_zone(client, zone_id)
            assert client.get(f"/api/v1/zones/{zone_id}/usage").json() == {
                "zone_id": zone_id, "no_go_node_ids": [], "speech_capture": None, "rules": [],
                "discards_sounds": "none", "has_sounds_reported_only_inside": False,
            }


def test_a_zones_own_filters_and_the_allow_list(rules_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAPPR_SPEECH_CAPTURE_POLICY", "allow_listed_zones_only")
    with TestClient(app) as client:
        _put_zone(client, "porch", "exclusion_zone", {"suppress_labels": ["dog"]})
        _put_zone(client, "yard", "alert_zone", {"only_in_zone_label_categories": "security"})
        porch = client.get("/api/v1/zones/porch/usage").json()
        assert (porch["discards_sounds"], porch["speech_capture"]) == ("some", "allowed")
        assert client.get("/api/v1/zones/yard/usage").json()["has_sounds_reported_only_inside"] is True


def test_an_unknown_zone_is_not_an_unused_zone(rules_path: Path) -> None:
    with TestClient(app) as client:
        assert client.get("/api/v1/zones/nowhere/usage").status_code == 404
