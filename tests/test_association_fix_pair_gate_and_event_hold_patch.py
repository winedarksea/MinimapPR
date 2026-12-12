"""PATCH contract for the B3 keys: the fix-pair association gate and the
event-only Rust solve hold are patchable, validated, and restart-required
(TrackManager and the position-observation pipeline snapshot them at startup)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.api.config_patch_field_rules import config_patch_field_error
from minimappr.api.config_patch_restart_keys import (
    python_ingest_restart_required_keys,
    rust_ingest_restart_required_keys,
)
from minimappr.core.track_association_gate_floor import default_association_fix_pair_gate_by_category
from minimappr.main import app
from minimappr.settings_store import CONFIG_PATCH_ALLOWLIST

B3_PATCHABLE_KEYS = (
    "association_fix_pair_gate_enabled",
    "association_fix_pair_gate_by_category",
    "position_observation_event_solve_hold_enabled",
)


def _configure_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_CONFIG_PATH", str(tmp_path / "config_overrides.json"))
    monkeypatch.setenv("MINIMAPPR_FUSION_WORKER_COUNT", "1")


def test_keys_are_allowlisted_and_restart_required_on_both_backends() -> None:
    for key in B3_PATCHABLE_KEYS:
        assert key in CONFIG_PATCH_ALLOWLIST, key
        assert key in python_ingest_restart_required_keys(), key
        assert key in rust_ingest_restart_required_keys(), key


@pytest.mark.parametrize(
    "mapping",
    [
        {},
        default_association_fix_pair_gate_by_category(),
        {"Wildlife ": {"concurrent_activity_window_seconds": 1.0, "consistency_exempt_radius_m": 2.0, "horizontal_chi2_gate": 5.99}},
    ],
)
def test_field_rule_accepts_valid_gate_mappings(mapping: dict) -> None:
    error, _value = config_patch_field_error("association_fix_pair_gate_by_category", mapping)
    assert error is None


@pytest.mark.parametrize(
    "mapping",
    [
        {"wildlife": {"concurrent_activity_window_seconds": 2.0}},
        {"wildlife": {"concurrent_activity_window_seconds": 2.0, "consistency_exempt_radius_m": 1.5, "horizontal_chi2_gate": 0.0}},
        {"wildlife": {"concurrent_activity_window_seconds": "2", "consistency_exempt_radius_m": 1.5, "horizontal_chi2_gate": 9.21}},
        {"unknown": {"concurrent_activity_window_seconds": 2.0, "consistency_exempt_radius_m": 1.5, "horizontal_chi2_gate": 9.21}},
        {"wildlife": 3},
    ],
)
def test_field_rule_rejects_malformed_gate_mappings(mapping: dict) -> None:
    error, _value = config_patch_field_error("association_fix_pair_gate_by_category", mapping)
    assert error is not None


def test_patch_round_trips_and_reports_restart(monkeypatch, tmp_path: Path) -> None:
    _configure_env(monkeypatch, tmp_path)
    body = {
        "association_fix_pair_gate_enabled": False,
        "association_fix_pair_gate_by_category": {},
        "position_observation_event_solve_hold_enabled": True,
    }
    with TestClient(app) as client:
        response = client.patch("/api/v1/config", json=body)
        assert response.status_code == 200, response.text
        assert response.json()["restart_required"] == sorted(body)
        config = client.get("/api/v1/config").json()
        for key, value in body.items():
            assert config[key] == value, key
        rejected = client.patch(
            "/api/v1/config", json={"association_fix_pair_gate_by_category": {"wildlife": {"horizontal_chi2_gate": 9.21}}}
        )
        assert rejected.status_code == 422, rejected.text
