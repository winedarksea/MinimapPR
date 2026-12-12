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
# Numeric (non-flag) Wave 4 keys: default, and a valid non-default value.
NUMERIC_KEY_VALUES = {
    "position_fix_gps_uere_m": (5.0, 3.5),
    "position_fix_stationary_std_floor_m": (0.5, 0.75),
    "position_fix_kde_admission_max_sigma_m": (25.0, 12.0),
}
EXPECTED_SIDECAR_ENVIRONMENT_NAMES = {
    "classifier_render_f32le_enabled": "MINIMAPPR_CLASSIFIER_RENDER_F32LE_ENABLED",
    "raw_audio_frame_pcm24le_enabled": "MINIMAPPR_RAW_AUDIO_FRAME_PCM24LE_ENABLED",
    "shared_sound_speed_enabled": "MINIMAPPR_SHARED_SOUND_SPEED_ENABLED",
    "reported_position_fix_enabled": "MINIMAPPR_REPORTED_POSITION_FIX_ENABLED",
    "position_fix_gps_uere_m": "MINIMAPPR_POSITION_FIX_GPS_UERE_M",
    "position_fix_stationary_std_floor_m": "MINIMAPPR_POSITION_FIX_STATIONARY_STD_FLOOR_M",
    RATE_FIT_KEY: "MINIMAPPR_LOCALIZATION_TIMELINE_RATE_FIT_ENABLED",
}
PYTHON_ONLY_ENVIRONMENT_NAMES = (
    "MINIMAPPR_LOCALIZATION_CLOCK_MEASURED_RESIDUAL_UNCERTAINTY_ENABLED",
    "MINIMAPPR_POSITION_FIX_KDE_ADMISSION_MAX_SIGMA_M",
)


# Flags flipped on after their gate passed: the fitted-rate timeline (4K) and the
# shared no-environment sound speed (B3: E4 + km e2e pass on both paths).
FLAGS_ON_BY_DEFAULT = frozenset({RATE_FIT_KEY, "shared_sound_speed_enabled"})


def _expected_environment_value(key: str, *, enabled: bool) -> str:
    if key in NUMERIC_KEY_VALUES:
        return repr(NUMERIC_KEY_VALUES[key][1 if enabled else 0])
    return "true" if enabled or key in FLAGS_ON_BY_DEFAULT else "false"


def test_wave4_keys_default_off_unless_gated_on() -> None:
    settings = Settings()
    for key in WAVE4_KEYS:
        if key in NUMERIC_KEY_VALUES:
            assert getattr(settings, key) == NUMERIC_KEY_VALUES[key][0], key
        else:
            assert getattr(settings, key) is (key in FLAGS_ON_BY_DEFAULT), key


def test_wave4_keys_are_patchable_grouped_and_restart_listed() -> None:
    from minimappr.api import config_patch_restart_keys as restart_keys

    for key in WAVE4_KEYS:
        assert key in CONFIG_PATCH_ALLOWLIST, key
        assert key in GROUPED_CONFIG_KEYS, key
        assert key in restart_keys.python_ingest_restart_required_keys(), key
    for key in (*FRONT_END_FIDELITY_SIDECAR_SETTING_KEYS, RATE_FIT_KEY):
        assert key in restart_keys.rust_ingest_restart_required_keys(), key
    assert RATE_FIT_KEY in RUST_FORWARDED_LOCALIZATION_SETTING_KEYS
    assert "localization_clock_measured_residual_uncertainty_enabled" not in restart_keys.rust_ingest_restart_required_keys()


def test_wave4_keys_appear_as_pipeline_dag_params() -> None:
    graph = build_pipeline_graph_for_test_nodes()
    exposed = {param.config_key for node in graph.nodes for param in node.params if param.config_key}
    assert set(WAVE4_KEYS) <= exposed


def test_sidecar_environment_forwards_wave4_keys() -> None:
    environment = build_ingest_sidecar_environment(Settings(), default_classifier_command_json_builder=lambda _: None)
    for key, environment_name in EXPECTED_SIDECAR_ENVIRONMENT_NAMES.items():
        assert environment[environment_name] == _expected_environment_value(key, enabled=False), key
    enabled = build_ingest_sidecar_environment(
        Settings(
            **{key: True for key in WAVE4_KEYS if key not in NUMERIC_KEY_VALUES},
            **{key: values[1] for key, values in NUMERIC_KEY_VALUES.items()},
        ),
        default_classifier_command_json_builder=lambda _: None,
    )
    for key, environment_name in EXPECTED_SIDECAR_ENVIRONMENT_NAMES.items():
        assert enabled[environment_name] == _expected_environment_value(key, enabled=True), key
    # Python-only keys: the sidecar never reads them.
    for environment_name in PYTHON_ONLY_ENVIRONMENT_NAMES:
        assert environment_name not in enabled


def test_each_forwarded_key_has_one_forwarding_path_and_a_sidecar_clap_arg() -> None:
    """One mechanism per key, and the name it writes is one the sidecar reads."""
    import re
    from pathlib import Path

    from minimappr.core.front_end_fidelity_settings import sidecar_front_end_fidelity_environment
    from minimappr.ingest_sidecar_runtime import sidecar_localization_solve_environment

    front_end = set(sidecar_front_end_fidelity_environment(Settings()))
    localization = set(sidecar_localization_solve_environment(Settings()))
    assert not front_end & localization
    sidecar_sources = "".join(
        path.read_text() for path in (Path(__file__).resolve().parents[1] / "minimappr-ingest-sidecar" / "src").glob("*.rs")
    )
    clap_environment_names = set(re.findall(r'env = "(MINIMAPPR_[A-Z0-9_]+)"', sidecar_sources))
    for environment_name in EXPECTED_SIDECAR_ENVIRONMENT_NAMES.values():
        assert environment_name in clap_environment_names, environment_name


@pytest.mark.parametrize("bad_uere_m", [0.0, -1.0, float("nan"), float("inf")])
def test_uere_must_be_finite_and_positive(bad_uere_m: float) -> None:
    with pytest.raises(ValueError, match="position_fix_gps_uere_m"):
        Settings(position_fix_gps_uere_m=bad_uere_m)
    assert front_end_fidelity_patch_errors({"position_fix_gps_uere_m": bad_uere_m}, Settings())


def test_patch_errors_ignore_unrelated_keys() -> None:
    assert front_end_fidelity_patch_errors({"trigger_rms": 0.01}, Settings()) == []
    assert front_end_fidelity_patch_errors({"reported_position_fix_enabled": True}, Settings()) == []
