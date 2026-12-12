"""Tests for GET /api/v1/config/structured and config-group coverage."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from fastapi.testclient import TestClient

from minimappr.config import Settings
from minimappr.core.config_group_settings_fields import (
    COMPOSITE_FLAT_KEY_SETTINGS_FIELDS,
    SETTINGS_FIELDS_NOT_IN_FLAT_CONFIG_BY_GROUP,
)
from minimappr.core.config_groups import (
    CONFIG_STAGE_GROUPS,
    UNGROUPED_KEYS,
    group_flat_config,
    settings_field_group_placements,
)
from minimappr.main import app

SETTINGS_FIELD_NAMES: tuple[str, ...] = tuple(field.name for field in dataclasses.fields(Settings))


def _configure_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")


def _flat_config(monkeypatch, tmp_path) -> dict:
    _configure_env(monkeypatch, tmp_path)
    with TestClient(app) as client:
        resp = client.get("/api/v1/config")
        assert resp.status_code == 200
        return resp.json()


def test_every_flat_key_in_exactly_one_group_or_ungrouped(monkeypatch, tmp_path):
    flat = _flat_config(monkeypatch, tmp_path)
    group_keys: list[str] = []
    for _id, _title, _stage, keys in CONFIG_STAGE_GROUPS:
        group_keys.extend(keys)
    # No key appears in two groups.
    assert len(group_keys) == len(set(group_keys)), "config key duplicated across groups"
    grouped = set(group_keys)
    for key in flat:
        placements = (1 if key in grouped else 0) + (1 if key in UNGROUPED_KEYS else 0)
        assert placements == 1, f"config key {key!r} must be in exactly one group or UNGROUPED_KEYS (got {placements})"


def test_no_group_key_missing_from_flat_config(monkeypatch, tmp_path):
    flat = _flat_config(monkeypatch, tmp_path)
    for _id, _title, _stage, keys in CONFIG_STAGE_GROUPS:
        for key in keys:
            assert key in flat, f"group references nonexistent flat key {key!r}"


def test_every_settings_field_in_exactly_one_group():
    """AGENTS.md section 2.5, enforced over the whole Settings dataclass.

    The flat GET /api/v1/config serves only part of Settings, so deriving the
    key set from it left env-only fields (retention, federation, hass,
    effector, sidecar launch ...) unchecked.
    """
    placements = settings_field_group_placements(SETTINGS_FIELD_NAMES)
    unplaced = sorted(name for name, groups in placements.items() if not groups)
    duplicated = {name: groups for name, groups in placements.items() if len(groups) > 1}
    assert not unplaced, f"Settings fields with no config group: {unplaced}"
    assert not duplicated, f"Settings fields placed in more than one group: {duplicated}"


def test_group_registry_names_only_real_settings_fields():
    field_names = set(SETTINGS_FIELD_NAMES)
    group_ids = {group_id for group_id, _title, _stage, _keys in CONFIG_STAGE_GROUPS}
    for composite_key, composite_fields in COMPOSITE_FLAT_KEY_SETTINGS_FIELDS.items():
        assert composite_key not in field_names, f"composite key {composite_key!r} shadows a Settings field"
        for name in composite_fields:
            assert name in field_names, f"composite {composite_key!r} lists unknown Settings field {name!r}"
    for group_id, names in SETTINGS_FIELDS_NOT_IN_FLAT_CONFIG_BY_GROUP.items():
        assert group_id in group_ids, f"unknown config group id {group_id!r}"
        for name in names:
            assert name in field_names, f"group {group_id!r} lists unknown Settings field {name!r}"
    for _group_id, _title, _stage, keys in CONFIG_STAGE_GROUPS:
        for key in keys:
            # A flat key is a Settings field, a composite of several, or a
            # read-only alias property on Settings.
            is_alias_property = isinstance(getattr(Settings, key, None), property)
            assert key in field_names or key in COMPOSITE_FLAT_KEY_SETTINGS_FIELDS or is_alias_property, (
                f"group key {key!r} is not a Settings field, composite key, or Settings property"
            )


def test_settings_fields_declared_absent_from_flat_config_really_are(monkeypatch, tmp_path):
    """A field the flat config starts serving must move into its group's flat keys
    so the structured view and DAG deep links can show it."""
    flat = _flat_config(monkeypatch, tmp_path)
    for group_id, names in SETTINGS_FIELDS_NOT_IN_FLAT_CONFIG_BY_GROUP.items():
        for name in names:
            assert name not in flat, f"{name!r} is served flat; list it in group {group_id!r} keys instead"
    for composite_key in COMPOSITE_FLAT_KEY_SETTINGS_FIELDS:
        assert isinstance(flat.get(composite_key), dict), f"composite flat key {composite_key!r} missing"


def test_structured_endpoint_shape(monkeypatch, tmp_path):
    _configure_env(monkeypatch, tmp_path)
    with TestClient(app) as client:
        resp = client.get("/api/v1/config/structured")
        assert resp.status_code == 200
        body = resp.json()
        assert "groups" in body and "ungrouped" in body
        group_ids = {g["id"] for g in body["groups"]}
        assert "localization" in group_ids
        assert "classification" in group_ids
        # The "hass" block lives in its own group, not under rules_alerts; the id
        # matches the /settings/integrations route that edits it.
        assert "integrations" in group_ids
        integrations = next(g for g in body["groups"] if g["id"] == "integrations")
        assert [entry["key"] for entry in integrations["entries"]] == ["hass"]
        # ungrouped only holds the explicit meta keys.
        for key in body["ungrouped"]:
            assert key in UNGROUPED_KEYS


def test_group_flat_config_pure():
    flat = {"trigger_rms": 0.01, "beamformer_type": "das", "classifier_backends_available": []}
    out = group_flat_config(flat)
    gates = next(g for g in out["groups"] if g["id"] == "gates")
    assert {"key": "trigger_rms", "value": 0.01} in gates["entries"]
    assert "classifier_backends_available" in out["ungrouped"]


def test_patch_infinity_for_int_key_is_rejected(monkeypatch, tmp_path):
    _configure_env(monkeypatch, tmp_path)
    with TestClient(app) as client:
        resp = client.patch(
            "/api/v1/config",
            content=b'{"retention_effector_snapshot_seconds": Infinity}',
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 422
