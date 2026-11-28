"""Use-case plan 0B Settings keys: inert defaults, env, validation, TrackingConfig
projection, flat/structured config and pipeline DAG registration."""

from __future__ import annotations

import time

import pytest

from minimappr.classifiers.routing import default_routing
from minimappr.config import Settings
from minimappr.core.config_groups import GROUPED_CONFIG_KEYS
from minimappr.core.fast_target_tracking_settings import (
    FAST_TARGET_TRACKING_CONFIG_KEYS,
    FAST_TARGET_TRACKING_SETTING_DEFAULTS,
    FAST_TARGET_TRACKING_SETTING_KEYS,
    FAST_TARGET_TRACKING_SETTING_TYPES,
    fast_target_tracking_flat_config_entries,
    fast_target_tracking_patch_errors,
)
from minimappr.core.pipeline_graph import build_pipeline_graph
from minimappr.core.rules import default_rules
from minimappr.settings_store import CONFIG_PATCH_ALLOWLIST

_ENV_VARIABLE_BY_KEY = {key: f"MINIMAPPR_{key.upper()}" for key in FAST_TARGET_TRACKING_SETTING_KEYS}


def test_defaults_leave_every_new_behaviour_off() -> None:
    settings = Settings()
    for key, default in FAST_TARGET_TRACKING_SETTING_DEFAULTS.items():
        assert getattr(settings, key) == default, key
    assert settings.live_track_publishing_enabled is False
    assert settings.live_track_provisional_tracks_visible_enabled is False
    assert settings.tracking_two_point_velocity_initialization_enabled is False
    assert settings.tracking_aerial_category_enabled is False
    assert settings.tracking_speed_aware_association_gate_enabled is False


def test_aerial_defaults_equal_the_vehicle_values_drones_use_today() -> None:
    settings = Settings()
    assert settings.track_stale_seconds_aerial == settings.track_stale_seconds_vehicle
    assert settings.kalman_process_noise_aerial == settings.kalman_process_noise_vehicle


def test_tracking_config_carries_the_tracking_keys() -> None:
    settings = Settings(tracking_aerial_category_enabled=True, track_stale_seconds_aerial=12.0)
    tracking_config = settings.tracking_config()
    for key in FAST_TARGET_TRACKING_CONFIG_KEYS:
        assert getattr(tracking_config, key) == getattr(settings, key), key
    # No behaviour yet: the per-category lookups ignore the aerial keys.
    assert tracking_config.stale_seconds_for("aerial") == settings.track_stale_seconds


def test_from_env_matches_defaults_and_parses_overrides(monkeypatch) -> None:
    for variable in _ENV_VARIABLE_BY_KEY.values():
        monkeypatch.delenv(variable, raising=False)
    from_env, defaults = Settings.from_env(), Settings()
    for key in FAST_TARGET_TRACKING_SETTING_KEYS:
        assert getattr(from_env, key) == getattr(defaults, key), key
    monkeypatch.setenv("MINIMAPPR_LIVE_TRACK_PUBLISHING_ENABLED", "true")
    monkeypatch.setenv("MINIMAPPR_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_SCALE", "1.5")
    overridden = Settings.from_env()
    assert overridden.live_track_publishing_enabled is True
    assert overridden.tracking_speed_aware_association_gate_scale == 1.5


@pytest.mark.parametrize(
    ("overrides", "message_fragment"),
    [
        ({"track_stale_seconds_aerial": -1.0}, "track_stale_seconds_aerial"),
        ({"kalman_process_noise_aerial": float("nan")}, "kalman_process_noise_aerial"),
        ({"tracking_speed_aware_association_gate_scale": 0.0}, "gate_scale"),
    ],
)
def test_invalid_values_are_rejected(overrides, message_fragment) -> None:
    with pytest.raises(ValueError, match=message_fragment):
        Settings(**overrides)


def test_patch_validation_uses_the_merged_view() -> None:
    settings = Settings()
    assert fast_target_tracking_patch_errors({"trigger_rms": 0.02}, settings) == []
    assert fast_target_tracking_patch_errors({"track_stale_seconds_aerial": 0.0}, settings) == []
    errors = fast_target_tracking_patch_errors({"tracking_speed_aware_association_gate_scale": -2.0}, settings)
    assert errors and "gate_scale" in errors[0]


def test_keys_are_patchable_flat_and_grouped() -> None:
    entries = fast_target_tracking_flat_config_entries(Settings())
    assert set(entries) == set(FAST_TARGET_TRACKING_SETTING_KEYS)
    for key, value_type in FAST_TARGET_TRACKING_SETTING_TYPES.items():
        assert CONFIG_PATCH_ALLOWLIST.get(key) is value_type, key
        assert key in GROUPED_CONFIG_KEYS, key


def test_keys_appear_on_the_pipeline_tracking_node() -> None:
    graph = build_pipeline_graph(
        settings=Settings(),
        nodes=[],
        routing=default_routing(),
        rules=default_rules(),
        fusion_status=None,
        sidecar_dsp_status=None,
        active_pipeline="python",
        now_ns=time.time_ns(),
    )
    tracking_node = next(node for node in graph.nodes if node.id == "track:site")
    config_keys = {param.config_key for param in tracking_node.params}
    for key in FAST_TARGET_TRACKING_SETTING_KEYS:
        assert key in config_keys, key
