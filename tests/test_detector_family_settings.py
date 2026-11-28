"""Use-case plan 0A Settings keys: defaults, validation, env, sidecar handoff,
structured-config registration and the onset_* JSON forwarding."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from minimappr.config import Settings
from minimappr.core.config_groups import GROUPED_CONFIG_KEYS
from minimappr.core.detector_family_config import DetectorFamily
from minimappr.core.detector_family_settings import (
    DETECTOR_FAMILY_SETTING_DEFAULTS,
    DETECTOR_FAMILY_SETTING_KEYS,
    detector_family_patch_errors,
    sidecar_detector_family_environment,
)
from minimappr.core.localization_overhaul_config import sidecar_environment_variable_name
from minimappr.core.onset_clustering_sidecar_forwarding import (
    ONSET_CLUSTERING_CONFIG_ENVIRONMENT_VARIABLE,
    onset_clustering_sidecar_environment,
)
from minimappr.ingest_sidecar_runtime import build_ingest_sidecar_environment

REPO_ROOT = Path(__file__).resolve().parents[1]
SIDECAR_DETECTOR_FAMILY_CONFIG_RS = REPO_ROOT / "minimappr-ingest-sidecar" / "src" / "detector_family_config.rs"


def test_defaults_leave_every_new_behaviour_off() -> None:
    settings = Settings()
    assert settings.localization_detector_family_policies == {}
    assert settings.localization_impulse_family_enabled is False
    assert settings.localization_sustained_narrowband_family_enabled is False
    assert settings.localization_continuous_source_cadence_enabled is False
    assert settings.classifier_event_clip_enabled is False
    assert settings.classifier_score_pooling == "mean"
    policy_set = settings.detector_family_policy_set()
    assert [family for family in DetectorFamily if policy_set.is_enabled(family)] == [DetectorFamily.BROADBAND]


def test_from_env_matches_dataclass_defaults(monkeypatch) -> None:
    for key in DETECTOR_FAMILY_SETTING_KEYS:
        monkeypatch.delenv(sidecar_environment_variable_name(key), raising=False)
    from_env, defaults = Settings.from_env(), Settings()
    for key in DETECTOR_FAMILY_SETTING_KEYS:
        assert getattr(from_env, key) == getattr(defaults, key), key


def test_from_env_parses_policy_json_and_enables(monkeypatch) -> None:
    monkeypatch.setenv(
        "MINIMAPPR_LOCALIZATION_DETECTOR_FAMILY_POLICIES", json.dumps({"impulse": {"cooldown_seconds": 0.1}})
    )
    monkeypatch.setenv("MINIMAPPR_LOCALIZATION_IMPULSE_FAMILY_ENABLED", "true")
    monkeypatch.setenv("MINIMAPPR_CLASSIFIER_SCORE_POOLING", "max_over_frames")
    settings = Settings.from_env()
    impulse = settings.detector_family_policy_set().policy(DetectorFamily.IMPULSE)
    assert impulse.enabled and impulse.cooldown_seconds == 0.1
    assert settings.classifier_score_pooling == "max_over_frames"


@pytest.mark.parametrize(
    ("overrides", "message_fragment"),
    [
        ({"localization_detector_family_policies": {"gunshot": {}}}, "unknown detector family"),
        ({"localization_detector_family_policies": {"impulse": {"cadence_seconds": 1.0}}}, "cadence_seconds"),
        ({"classifier_event_clip_seconds": 0.0}, "classifier_event_clip_seconds"),
        ({"classifier_event_clip_pre_onset_seconds": -0.1}, "classifier_event_clip_pre_onset_seconds"),
        ({"classifier_event_clip_pre_onset_seconds": 3.0}, "must be < classifier_event_clip_seconds"),
        ({"classifier_event_clip_min_interval_seconds": -1.0}, "classifier_event_clip_min_interval_seconds"),
        ({"classifier_score_pooling": "median"}, "classifier_score_pooling"),
        ({"localization_recent_event_solve_ledger_max_entries": 0}, "ledger_max_entries"),
    ],
)
def test_invalid_values_are_rejected(overrides, message_fragment) -> None:
    with pytest.raises(ValueError, match=message_fragment):
        Settings(**overrides)


def test_patch_validation_uses_the_merged_view() -> None:
    settings = Settings()
    assert detector_family_patch_errors({"trigger_rms": 0.02}, settings) == []
    # Pre-onset 0.5 s still fits a 1 s clip, but not a 0.4 s one.
    assert detector_family_patch_errors({"classifier_event_clip_seconds": 1.0}, settings) == []
    errors = detector_family_patch_errors({"classifier_event_clip_seconds": 0.4}, settings)
    assert any("pre_onset" in error for error in errors)


def test_every_key_is_grouped_for_the_structured_config() -> None:
    for key in DETECTOR_FAMILY_SETTING_KEYS:
        assert key in GROUPED_CONFIG_KEYS, key


def test_every_key_reaches_the_sidecar_env() -> None:
    settings = Settings(localization_impulse_family_enabled=True, classifier_event_clip_seconds=2.0)
    environment = sidecar_detector_family_environment(settings)
    assert set(environment) == {sidecar_environment_variable_name(key) for key in DETECTOR_FAMILY_SETTING_KEYS}
    assert environment["MINIMAPPR_LOCALIZATION_IMPULSE_FAMILY_ENABLED"] == "true"
    assert environment["MINIMAPPR_CLASSIFIER_EVENT_CLIP_SECONDS"] == "2.0"
    assert json.loads(environment["MINIMAPPR_LOCALIZATION_DETECTOR_FAMILY_POLICIES"]) == {}
    # A partial settings double falls back to the defaults.
    assert sidecar_detector_family_environment(SimpleNamespace())[
        "MINIMAPPR_CLASSIFIER_SCORE_POOLING"
    ] == "mean"


def test_full_launch_env_carries_the_family_keys_and_onset_json() -> None:
    environment = build_ingest_sidecar_environment(Settings(), default_classifier_command_json_builder=lambda _: None)
    assert environment["MINIMAPPR_CLASSIFIER_EVENT_CLIP_ENABLED"] == "false"
    onset_config = json.loads(environment[ONSET_CLUSTERING_CONFIG_ENVIRONMENT_VARIABLE])
    assert onset_config["enabled"] is False
    assert onset_config["analysis_post_trigger_seconds"] == Settings().onset_analysis_post_trigger_seconds


@pytest.mark.parametrize("setting_key", DETECTOR_FAMILY_SETTING_KEYS)
def test_defaults_match_the_sidecar_clap_literals(setting_key: str) -> None:
    rust_config = SIDECAR_DETECTOR_FAMILY_CONFIG_RS.read_text()
    match = re.search(
        rf'env = "{sidecar_environment_variable_name(setting_key)}",\s*'
        r'default_value(?:_t)? = ("[^"]*"|[A-Za-z0-9.eE+-]+)',
        rust_config,
    )
    assert match is not None, setting_key
    rust_literal = match.group(1)
    python_default = DETECTOR_FAMILY_SETTING_DEFAULTS[setting_key]
    assert getattr(Settings(), setting_key) == python_default
    if isinstance(python_default, bool):
        assert rust_literal == str(python_default).lower()
    elif isinstance(python_default, dict):
        assert json.loads(json.loads(rust_literal)) == python_default
    elif isinstance(python_default, str):
        assert json.loads(rust_literal) == python_default
    else:
        assert float(rust_literal) == pytest.approx(float(python_default))


def test_onset_json_keys_are_all_known_to_the_sidecar() -> None:
    """Every forwarded key is a field the Rust launch config or core
    OnsetClusteringConfig reads (serde ignores unknown keys, so a renamed
    Python field would otherwise be dropped silently)."""
    rust_sources = (
        (REPO_ROOT / "minimappr-ingest-sidecar" / "src" / "onset_clustering_launch_config.rs").read_text()
        + (REPO_ROOT / "minimappr-core" / "src" / "onset_clustering" / "config.rs").read_text()
    )
    rust_fields = set(re.findall(r"^\s*pub (\w+):", rust_sources, flags=re.MULTILINE))
    forwarded = json.loads(onset_clustering_sidecar_environment(Settings())[ONSET_CLUSTERING_CONFIG_ENVIRONMENT_VARIABLE])
    assert set(forwarded) <= rust_fields, sorted(set(forwarded) - rust_fields)
    assert onset_clustering_sidecar_environment(SimpleNamespace()) == {}
