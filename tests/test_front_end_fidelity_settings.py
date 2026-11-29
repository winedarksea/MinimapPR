"""Wave 4 Settings contract (use-case plan 4A): every front-end fidelity key is
off by default and reaches the flat config, PATCH allowlist, restart lists,
pipeline DAG / config groups and (where Rust reads it) the sidecar env.
Behaviour wiring is the integrator's; this pins only the registration."""

from __future__ import annotations

import pytest

from minimappr.config import Settings
from minimappr.core.config_groups import GROUPED_CONFIG_KEYS
from minimappr.core.front_end_fidelity_settings import (
    FRONT_END_FIDELITY_SETTING_KEYS,
    FRONT_END_FIDELITY_SIDECAR_SETTING_KEYS,
    front_end_fidelity_patch_errors,
)
from minimappr.core.localization_overhaul_config import RUST_FORWARDED_LOCALIZATION_SETTING_KEYS
from minimappr.ingest_sidecar_runtime import build_ingest_sidecar_environment
from minimappr.settings_store import CONFIG_PATCH_ALLOWLIST
from tests.test_pipeline_graph import _build as build_pipeline_graph_for_test_nodes

RATE_FIT_KEY = "localization_timeline_rate_fit_enabled"
WAVE4_KEYS = (*FRONT_END_FIDELITY_SETTING_KEYS, RATE_FIT_KEY)
EXPECTED_SIDECAR_ENVIRONMENT_NAMES = {
    "classifier_render_f32le_enabled": "MINIMAPPR_CLASSIFIER_RENDER_F32LE_ENABLED",
    "raw_audio_frame_pcm24le_enabled": "MINIMAPPR_RAW_AUDIO_FRAME_PCM24LE_ENABLED",
    "shared_sound_speed_enabled": "MINIMAPPR_SHARED_SOUND_SPEED_ENABLED",
    "reported_position_fix_enabled": "MINIMAPPR_REPORTED_POSITION_FIX_ENABLED",
    "position_fix_gps_uere_m": "MINIMAPPR_POSITION_FIX_GPS_UERE_M",
    RATE_FIT_KEY: "MINIMAPPR_LOCALIZATION_TIMELINE_RATE_FIT_ENABLED",
}


def test_wave4_keys_default_off() -> None:
    settings = Settings()
    for key in WAVE4_KEYS:
        if key == "position_fix_gps_uere_m":
            assert settings.position_fix_gps_uere_m == 5.0
        else:
            assert getattr(settings, key) is False, key


def test_wave4_keys_are_patchable_grouped_and_restart_listed() -> None:
    from minimappr import main

    for key in WAVE4_KEYS:
        assert key in CONFIG_PATCH_ALLOWLIST, key
        assert key in GROUPED_CONFIG_KEYS, key
        assert key in main._STARTUP_SNAPSHOT_RESTART_REQUIRED_KEYS, key
    for key in (*FRONT_END_FIDELITY_SIDECAR_SETTING_KEYS, RATE_FIT_KEY):
        assert key in main._SIDECAR_RESTART_REQUIRED_KEYS, key
    assert RATE_FIT_KEY in RUST_FORWARDED_LOCALIZATION_SETTING_KEYS
    assert "localization_clock_measured_residual_uncertainty_enabled" not in main._SIDECAR_RESTART_REQUIRED_KEYS


def test_wave4_keys_appear_as_pipeline_dag_params() -> None:
    graph = build_pipeline_graph_for_test_nodes()
    exposed = {param.config_key for node in graph.nodes for param in node.params if param.config_key}
    assert set(WAVE4_KEYS) <= exposed


def test_sidecar_environment_forwards_wave4_keys() -> None:
    environment = build_ingest_sidecar_environment(Settings(), default_classifier_command_json_builder=lambda _: None)
    for key, environment_name in EXPECTED_SIDECAR_ENVIRONMENT_NAMES.items():
        assert environment[environment_name] == ("5.0" if key == "position_fix_gps_uere_m" else "false"), key
    enabled = build_ingest_sidecar_environment(
        Settings(**{key: True for key in WAVE4_KEYS if key != "position_fix_gps_uere_m"}, position_fix_gps_uere_m=3.5),
        default_classifier_command_json_builder=lambda _: None,
    )
    for key, environment_name in EXPECTED_SIDECAR_ENVIRONMENT_NAMES.items():
        assert enabled[environment_name] == ("3.5" if key == "position_fix_gps_uere_m" else "true"), key
    # Python-only key: the sidecar never reads it.
    assert "MINIMAPPR_LOCALIZATION_CLOCK_MEASURED_RESIDUAL_UNCERTAINTY_ENABLED" not in enabled


@pytest.mark.parametrize("bad_uere_m", [0.0, -1.0, float("nan"), float("inf")])
def test_uere_must_be_finite_and_positive(bad_uere_m: float) -> None:
    with pytest.raises(ValueError, match="position_fix_gps_uere_m"):
        Settings(position_fix_gps_uere_m=bad_uere_m)
    assert front_end_fidelity_patch_errors({"position_fix_gps_uere_m": bad_uere_m}, Settings())


def test_patch_errors_ignore_unrelated_keys() -> None:
    assert front_end_fidelity_patch_errors({"trigger_rms": 0.01}, Settings()) == []
    assert front_end_fidelity_patch_errors({"reported_position_fix_enabled": True}, Settings()) == []
