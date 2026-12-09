"""Single-node GCC-PHAT front end: intra-array pairs on the array's c / (2 d_max) band.

Regression for the Python solvers correlating same-node pairs over every bin
(0 to Nyquist) with a rectangular window. Above the tetra's ~3266 Hz ceiling a
150-3200 Hz source leaves only whitened noise and the leakage of the window
cut, which pulled 5 cm pair lags of +100/-120/+147 us to +39/-5/-3 us and
bench sweep bearings 84 deg off (2026-12-07 live tetra replay).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.localization import gcc_phat
from minimappr.core.localization_band_policy import band_policy_from_config, solve_pair_front_ends
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.tdoa_measurements import measure_pair_tdoas
from tests.helpers import SIRITH_TETRA_SENSOR_OFFSETS_M

SAMPLE_RATE_HZ = 32_000
WINDOW_SAMPLES = 2_560  # the 80 ms trigger window
SOURCE_BAND_HZ = (150.0, 3_200.0)
SIGNAL_TO_NOISE_DB = 60.0
TEMPERATURE_C = 20.0
HUMIDITY_FRACTION = 0.5
TDOA_TOLERANCE_S = 3.0e-6
BEARING_TOLERANCE_DEG = 2.0
# Directions (azimuth deg from +y toward +x, elevation deg) that drive the
# tetra's pair lags to within ~10 % of baseline / c (~153 us for its 52.5 mm
# widest pair): along a base edge, a base vertex and the top mic's axis.
PLANE_WAVE_DIRECTIONS_DEG = ((0.0, 0.0), (90.0, 0.0), (210.0, 0.0), (270.0, 0.0), (90.0, -35.0))
SENSOR_IDS = [f"tetra:ch{index}" for index in range(len(SIRITH_TETRA_SENSOR_OFFSETS_M))]
SENSOR_POSITIONS = {
    sensor_id: np.asarray(offset_m, dtype=np.float64)
    for sensor_id, offset_m in zip(SENSOR_IDS, SIRITH_TETRA_SENSOR_OFFSETS_M, strict=True)
}
# The live 2-D tier drops the top mic and solves on the three base mics.
BASE_SENSOR_IDS = SENSOR_IDS[:3]


def _unit_vector_toward_source(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    azimuth_rad, elevation_rad = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array(
        [
            np.cos(elevation_rad) * np.sin(azimuth_rad),
            np.cos(elevation_rad) * np.cos(azimuth_rad),
            np.sin(elevation_rad),
        ]
    )


def _arrival_times_s(direction_to_source: np.ndarray, sound_speed_mps: float) -> dict[str, float]:
    """Plane-wave arrival per mic relative to the array origin (nearer mics first)."""
    return {
        sensor_id: -float(position_m @ direction_to_source) / sound_speed_mps
        for sensor_id, position_m in SENSOR_POSITIONS.items()
    }


def _band_limited_plane_wave_windows(arrival_times_s: dict[str, float], seed: int) -> dict[str, np.ndarray]:
    """150-3200 Hz noise, fractionally delayed per mic, cut mid-signal by the window."""
    rng = np.random.default_rng(seed)
    total_samples = 4 * WINDOW_SAMPLES
    spectrum = np.fft.rfft(rng.standard_normal(total_samples))
    frequencies_hz = np.fft.rfftfreq(total_samples, 1.0 / SAMPLE_RATE_HZ)
    spectrum[(frequencies_hz < SOURCE_BAND_HZ[0]) | (frequencies_hz > SOURCE_BAND_HZ[1])] = 0.0
    windows: dict[str, np.ndarray] = {}
    for sensor_id, arrival_s in arrival_times_s.items():
        delayed = np.fft.irfft(spectrum * np.exp(-2j * np.pi * frequencies_hz * arrival_s), total_samples)
        window = delayed[WINDOW_SAMPLES : 2 * WINDOW_SAMPLES]
        noise_std = float(np.std(window)) * 10.0 ** (-SIGNAL_TO_NOISE_DB / 20.0)
        windows[sensor_id] = window + noise_std * rng.standard_normal(WINDOW_SAMPLES)
    return windows


def _azimuth_error_deg(position_m: tuple[float, float, float], sensor_ids: list[str], azimuth_deg: float) -> float:
    centroid_m = np.mean([SENSOR_POSITIONS[sensor_id] for sensor_id in sensor_ids], axis=0)
    offset_m = np.asarray(position_m, dtype=np.float64) - centroid_m
    solved_azimuth_deg = np.degrees(np.arctan2(offset_m[0], offset_m[1]))
    return abs((solved_azimuth_deg - azimuth_deg + 180.0) % 360.0 - 180.0)


def _scene(azimuth_deg: float, elevation_deg: float) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    sound_speed_mps = speed_of_sound_mps(TEMPERATURE_C, HUMIDITY_FRACTION)
    arrivals_s = _arrival_times_s(_unit_vector_toward_source(azimuth_deg, elevation_deg), sound_speed_mps)
    seed = int(azimuth_deg * 10 + elevation_deg * 1000) % (2**31)
    return arrivals_s, _band_limited_plane_wave_windows(arrivals_s, seed)


def test_the_directions_drive_pair_lags_near_the_baseline_limit() -> None:
    sound_speed_mps = speed_of_sound_mps(TEMPERATURE_C, HUMIDITY_FRACTION)
    for direction_deg in PLANE_WAVE_DIRECTIONS_DEG:
        arrivals_s = _arrival_times_s(_unit_vector_toward_source(*direction_deg), sound_speed_mps)
        widest_lag_s = max(abs(arrivals_s[a] - arrivals_s[b]) for a, b in itertools.combinations(SENSOR_IDS, 2))
        assert 100e-6 < widest_lag_s < 155e-6, direction_deg


@pytest.mark.parametrize(("azimuth_deg", "elevation_deg"), PLANE_WAVE_DIRECTIONS_DEG)
def test_3d_pair_measurement_recovers_band_limited_lags_near_the_baseline_limit(
    azimuth_deg: float, elevation_deg: float
) -> None:
    arrivals_s, windows = _scene(azimuth_deg, elevation_deg)
    settings = Settings()
    sound_speed_mps = speed_of_sound_mps(TEMPERATURE_C, HUMIDITY_FRACTION)
    pair_front_ends = solve_pair_front_ends(
        band_policy_from_config(settings.localization_config()), SENSOR_POSITIONS, SENSOR_IDS, None, sound_speed_mps
    )
    assert pair_front_ends is not None
    measurements = measure_pair_tdoas(
        sensor_positions=SENSOR_POSITIONS,
        sensor_windows=windows,
        sensor_ids=SENSOR_IDS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        sound_speed_mps=sound_speed_mps,
        max_tau_s=settings.localization_max_tau_seconds,
        interpolation_factor=settings.gcc_phat_interp_factor,
        sensor_timing_uncertainty_seconds=None,
        gcc_phat_function=gcc_phat,
        pair_front_ends=pair_front_ends,
    )
    assert len(measurements) == 6
    for measurement in measurements:
        true_tdoa_s = arrivals_s[measurement.sensor_a] - arrivals_s[measurement.sensor_b]
        assert measurement.tdoa_seconds == pytest.approx(true_tdoa_s, abs=TDOA_TOLERANCE_S), (
            measurement.sensor_a,
            measurement.sensor_b,
        )

    result = build_localizer_from_settings(settings).algorithms["gcc_phat"].localize(
        SENSOR_POSITIONS, windows, SAMPLE_RATE_HZ, TEMPERATURE_C, HUMIDITY_FRACTION
    )
    assert _azimuth_error_deg(result.position_m, SENSOR_IDS, azimuth_deg) < BEARING_TOLERANCE_DEG


@pytest.mark.parametrize(("azimuth_deg", "elevation_deg"), PLANE_WAVE_DIRECTIONS_DEG)
def test_2d_solve_recovers_band_limited_lags_and_bearing_near_the_baseline_limit(
    azimuth_deg: float, elevation_deg: float
) -> None:
    arrivals_s, windows = _scene(azimuth_deg, elevation_deg)
    base_positions = {sensor_id: SENSOR_POSITIONS[sensor_id] for sensor_id in BASE_SENSOR_IDS}
    base_windows = {sensor_id: windows[sensor_id] for sensor_id in BASE_SENSOR_IDS}
    result = build_localizer_from_settings(Settings()).algorithms["gcc_phat"].localize_2d(
        base_positions,
        base_windows,
        SAMPLE_RATE_HZ,
        TEMPERATURE_C,
        HUMIDITY_FRACTION,
        float(np.mean([position_m[2] for position_m in base_positions.values()])),
    )
    assert set(result.tdoa_s) == set(BASE_SENSOR_IDS) - {result.reference_sensor}
    for sensor_id, tdoa_s in result.tdoa_s.items():
        true_tdoa_s = arrivals_s[sensor_id] - arrivals_s[result.reference_sensor]
        assert tdoa_s == pytest.approx(true_tdoa_s, abs=TDOA_TOLERANCE_S), sensor_id
    assert _azimuth_error_deg(result.position_m, BASE_SENSOR_IDS, azimuth_deg) < BEARING_TOLERANCE_DEG
