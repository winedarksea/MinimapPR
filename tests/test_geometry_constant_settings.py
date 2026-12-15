"""Hard-coded geometry constants made Settings keys (plan 2.2).

``localization_cone_radial_std_floor_m``, ``localization_phase_slope_max_tau_seconds``
and ``onset_compact_array_max_aperture_m`` default to the old constants, reach
the sidecar with equal defaults, and change the solve they govern.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.far_field_bearing_cone import CONE_RADIAL_STD_FLOOR_M
from minimappr.core.far_field_model_selection import COMPACT_ARRAY_MAX_APERTURE_M
from minimappr.core.localization import gcc_phat
from minimappr.core.localization_band_policy import DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS, band_policy_from_config
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.localization_overhaul_config import (
    RUST_FORWARDED_LOCALIZATION_SETTING_KEYS,
    sidecar_environment_variable_name,
)
from minimappr.ingest_sidecar_runtime import sidecar_localization_solve_environment

SIDECAR_SOLVE_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "minimappr-ingest-sidecar" / "src" / "localization_solve_config.rs"
)
FORWARDED_KEYS = ("localization_cone_radial_std_floor_m", "localization_phase_slope_max_tau_seconds")


def test_defaults_are_the_old_constants() -> None:
    settings = Settings()
    assert settings.localization_cone_radial_std_floor_m == CONE_RADIAL_STD_FLOOR_M == 200.0
    assert settings.localization_phase_slope_max_tau_seconds == DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS == 200e-6
    assert settings.onset_compact_array_max_aperture_m == COMPACT_ARRAY_MAX_APERTURE_M == 0.5
    assert settings.onset_srp_clustering_config().compact_array_max_aperture_m == 0.5


@pytest.mark.parametrize("setting_key", FORWARDED_KEYS)
def test_keys_reach_the_sidecar_with_equal_defaults(setting_key: str) -> None:
    assert setting_key in RUST_FORWARDED_LOCALIZATION_SETTING_KEYS
    match = re.search(
        rf'env = "{sidecar_environment_variable_name(setting_key)}",\s*default_value_t = ([A-Za-z0-9.eE+-]+)',
        SIDECAR_SOLVE_CONFIG_PATH.read_text(),
    )
    assert match is not None, setting_key
    assert float(match.group(1)) == pytest.approx(float(getattr(Settings(), setting_key)))
    environment = sidecar_localization_solve_environment(Settings(**{setting_key: 1.5 * getattr(Settings(), setting_key)}))
    assert float(environment[sidecar_environment_variable_name(setting_key)]) == pytest.approx(
        1.5 * getattr(Settings(), setting_key)
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"localization_cone_radial_std_floor_m": -1.0},
        {"localization_phase_slope_max_tau_seconds": float("nan")},
        {"onset_compact_array_max_aperture_m": 0.0},
    ],
)
def test_invalid_values_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(overrides))):
        Settings(**overrides)


def test_settings_reach_the_python_solvers() -> None:
    settings = Settings(localization_cone_radial_std_floor_m=25.0, localization_phase_slope_max_tau_seconds=1e-3)
    dispatcher = build_localizer_from_settings(settings)
    for localizer in dispatcher.algorithms.values():
        assert localizer.cone_radial_std_floor_m == 25.0
    assert band_policy_from_config(settings.localization_config()).phase_slope_max_tau_s == 1e-3


def test_phase_slope_bound_of_zero_keeps_the_parabolic_lag() -> None:
    rng = np.random.default_rng(3)
    reference = rng.standard_normal(1024)
    # 0.3-sample delay at 16 kHz (19 us): inside the default bound.
    spectrum = np.fft.rfft(reference)
    frequencies = np.fft.rfftfreq(reference.size, d=1.0 / 16_000)
    delayed = np.fft.irfft(spectrum * np.exp(-2j * np.pi * frequencies * 0.3 / 16_000), n=reference.size)
    refined_tau_s, _ = gcc_phat(delayed, reference, 16_000, max_tau_s=3e-4, interp=4)
    parabolic_tau_s, _ = gcc_phat(delayed, reference, 16_000, max_tau_s=3e-4, interp=4, phase_slope_max_tau_s=0.0)
    assert refined_tau_s != parabolic_tau_s
    assert abs(refined_tau_s - 0.3 / 16_000) < abs(parabolic_tau_s - 0.3 / 16_000)


def test_srp_search_height_reaches_the_sidecar_default_off() -> None:
    """Plan 2.3: the SRP grid ceiling above the sensors (0 = the old grid)."""
    key = "localization_search_height_above_sensors_m"
    assert Settings().localization_search_height_above_sensors_m == 0.0
    assert key in RUST_FORWARDED_LOCALIZATION_SETTING_KEYS
    match = re.search(
        rf'env = "{sidecar_environment_variable_name(key)}",\s*default_value_t = ([A-Za-z0-9.eE+-]+)',
        SIDECAR_SOLVE_CONFIG_PATH.read_text(),
    )
    assert match is not None and float(match.group(1)) == 0.0
    environment = sidecar_localization_solve_environment(Settings(**{key: 70.0}))
    assert float(environment[sidecar_environment_variable_name(key)]) == 70.0
    with pytest.raises(ValueError, match=key):
        Settings(**{key: -1.0})
