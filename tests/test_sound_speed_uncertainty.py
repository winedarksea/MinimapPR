"""Which sound speed error a solve assumes (``core/sound_speed_uncertainty.py``)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core import cartesian_tdoa
from minimappr.core.environment import LiveEnvironmentProvider, StaticEnvironmentProvider
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.node_temperature_override import apply_node_temperature_override
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.sound_speed_uncertainty import solve_sound_speed_uncertainty_fraction
from minimappr.core.tdoa_outlier_refit import DEFAULT_ASSUMED_SOUND_SPEED_UNCERTAINTY_FRACTION
from tests.pair_weight_scenes import HUMIDITY_FRACTION, SAMPLE_RATE_HZ, TEMPERATURE_C, SceneSpec, draw_scene

SETTINGS = Settings()
MEASURED = SETTINGS.localization_sound_speed_uncertainty_fraction
ASSUMED = SETTINGS.localization_assumed_sound_speed_uncertainty_fraction


def provider(age_seconds: float = 1.0, temperature_c: float | None = 5.0) -> LiveEnvironmentProvider:
    environment = LiveEnvironmentProvider(fallback_temperature_c=20.0, fallback_humidity_fraction=0.5)
    environment.ingest_sample(
        node_id="n0", timestamp_ns=time.time_ns() - int(age_seconds * 1.0e9), temperature_c=temperature_c, humidity_fraction=0.5,
        pressure_pa=None, wind_speed_mps=None, wind_dir_deg=None, solar_lux=None, location_m=None,
    )
    return environment


def test_only_a_recent_temperature_reading_counts_as_measured() -> None:
    def fraction(environment) -> float:
        return solve_sound_speed_uncertainty_fraction(environment.get_conditions(), SETTINGS)

    assert ASSUMED == DEFAULT_ASSUMED_SOUND_SPEED_UNCERTAINTY_FRACTION > MEASURED
    assert fraction(provider()) == MEASURED
    assert fraction(provider(age_seconds=3_600.0)) == ASSUMED
    assert fraction(provider(temperature_c=None)) == ASSUMED
    assert fraction(StaticEnvironmentProvider(20.0, 0.5)) == ASSUMED


def test_a_node_override_is_a_statement_not_a_reading() -> None:
    conditions = apply_node_temperature_override(provider().get_conditions(), ["n0:0"], {"n0:0": "n0"}, {"n0": 21.0})
    assert solve_sound_speed_uncertainty_fraction(conditions, SETTINGS) == ASSUMED


def test_the_sidecar_speed_is_measured_when_it_is_that_of_the_reading() -> None:
    conditions = provider().get_conditions()
    for temperature_c, expected in ((5.0, MEASURED), (20.0, ASSUMED)):
        used_mps = speed_of_sound_mps(temperature_c, 0.5)
        assert solve_sound_speed_uncertainty_fraction(conditions, SETTINGS, used_sound_speed_mps=used_mps) == expected


@pytest.mark.parametrize("algorithm", ["gcc_phat", "srp_phat", "music", "esprit"])
def test_the_fraction_of_the_solve_reaches_the_solver(monkeypatch: pytest.MonkeyPatch, algorithm: str) -> None:
    from minimappr.core import advanced_localization

    scene = draw_scene(SceneSpec("tetra x3, 12 m", "near", "strong", 1))
    localizer = build_localizer_from_settings(Settings(localization_algorithm=algorithm))
    seen: list[float] = []
    solve = cartesian_tdoa.solve_cartesian_tdoa

    def spy(**inputs):
        seen.append(inputs["sound_speed_uncertainty_fraction"])
        return solve(**inputs)

    monkeypatch.setattr(cartesian_tdoa, "solve_cartesian_tdoa", spy)
    if hasattr(advanced_localization, "solve_cartesian_tdoa"):
        monkeypatch.setattr(advanced_localization, "solve_cartesian_tdoa", spy)
    inputs = dict(
        sensor_positions=scene.sensor_positions, sensor_windows=scene.sensor_windows, sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION, sensor_node_ids=scene.sensor_node_ids,
        sensor_timing_uncertainty_seconds=scene.sensor_clock_std_s,
    )
    localizer.localize(**inputs)
    assert np.unique(seen).tolist() == [MEASURED]
    seen.clear()
    localizer.localize(**inputs, sound_speed_uncertainty_fraction=ASSUMED)
    assert np.unique(seen).tolist() == [ASSUMED]
