"""A far-field bird call on the SIRITH tetra, for localization-coverage tests.

Kept free of ``core/localization_pair_coverage.py`` so the full-coverage
golden (``tests/fixtures/localization_full_coverage_golden.json``) can be
regenerated with the code from before per-pair coverage existed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

from minimappr.audio_processing.stages import HighpassFilterStage
from minimappr.core.localization import gcc_phat
from minimappr.core.localization_band_policy import LocalizationBandPolicy, solve_pair_front_ends
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.tdoa_measurements import measure_pair_tdoas
from tests.helpers import SIRITH_TETRA_SENSOR_OFFSETS_M

SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 1280  # the shipped 80 ms localization window
TEMPERATURE_C = 20.0
HUMIDITY_FRACTION = 0.5
SOUND_SPEED_MPS = speed_of_sound_mps(TEMPERATURE_C, HUMIDITY_FRACTION)
TETRA_HEIGHT_M = 1.5
TETRA_NODE_ID = "tetra"
TETRA_POSITIONS = {
    f"{TETRA_NODE_ID}:ch{index}": np.asarray(offset) + np.array([0.0, 0.0, TETRA_HEIGHT_M])
    for index, offset in enumerate(SIRITH_TETRA_SENSOR_OFFSETS_M)
}
TETRA_NODE_IDS = {sensor_id: TETRA_NODE_ID for sensor_id in TETRA_POSITIONS}
GOLDEN_SCENE_CASES = ((1, 120.0), (4, 250.0))


def bird_call_windows(seed: int, azimuth_deg: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """A 40 ms 500-3000 Hz call centred in the window, far-field from ``azimuth_deg``, 20 dB SNR."""
    rng = np.random.default_rng(seed)
    padding = 2000
    band = butter(4, [500.0, 3000.0], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos")
    source = sosfilt(band, rng.standard_normal(WINDOW_SAMPLES + 2 * padding))
    envelope = np.zeros_like(source)
    call_samples = WINDOW_SAMPLES // 2
    call_start = padding + (WINDOW_SAMPLES - call_samples) // 2
    envelope[call_start : call_start + call_samples] = np.hanning(call_samples)
    source *= envelope
    direction = np.array([np.cos(np.radians(azimuth_deg)), np.sin(np.radians(azimuth_deg)), 0.0])
    centroid = np.mean(list(TETRA_POSITIONS.values()), axis=0)
    frequencies_hz = np.fft.rfftfreq(source.size, 1.0 / SAMPLE_RATE_HZ)
    noise_rms = float(np.sqrt(np.mean(source[padding : padding + WINDOW_SAMPLES] ** 2))) * 0.1
    windows = {}
    for sensor_id, position in TETRA_POSITIONS.items():
        delay_s = -float(np.dot(position - centroid, direction)) / SOUND_SPEED_MPS
        delayed = np.fft.irfft(np.fft.rfft(source) * np.exp(-2j * np.pi * frequencies_hz * delay_s), n=source.size)
        windows[sensor_id] = delayed[padding : padding + WINDOW_SAMPLES] + noise_rms * rng.standard_normal(WINDOW_SAMPLES)
    return windows, direction


def conditioned_windows(windows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The live localization high-pass (50 Hz, isolated-window steady state)."""
    highpass = HighpassFilterStage(cutoff_hz=50.0)
    return {
        sensor_id: highpass.process_window(window.astype(np.float32), SAMPLE_RATE_HZ)
        for sensor_id, window in windows.items()
    }


def bearing_error_deg(position_m, direction: np.ndarray) -> float:
    offset = np.asarray(position_m)[:2] - np.mean(list(TETRA_POSITIONS.values()), axis=0)[:2]
    unit = offset / np.linalg.norm(offset)
    return float(np.degrees(np.arccos(np.clip(np.dot(unit, direction[:2]), -1.0, 1.0))))


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def full_coverage_solve_outputs(localizer, measure_kwargs: dict, localize_kwargs: dict) -> list[dict]:
    """Pair measurements and production-localizer results for the golden scenes.

    ``measure_kwargs`` / ``localize_kwargs`` are extra keyword arguments (the
    coverage the production path builds for a gap-free window, which must be
    ``None`` and change nothing); empty when recording from the older code.
    """
    sensor_ids = sorted(TETRA_POSITIONS)
    outputs = []
    for seed, azimuth_deg in GOLDEN_SCENE_CASES:
        windows = conditioned_windows(bird_call_windows(seed, azimuth_deg)[0])
        measurements = measure_pair_tdoas(
            sensor_positions=TETRA_POSITIONS,
            sensor_windows=windows,
            sensor_ids=sensor_ids,
            sample_rate_hz=SAMPLE_RATE_HZ,
            sound_speed_mps=SOUND_SPEED_MPS,
            max_tau_s=0.02,
            interpolation_factor=4,
            sensor_timing_uncertainty_seconds=None,
            gcc_phat_function=gcc_phat,
            sensor_node_ids=TETRA_NODE_IDS,
            pair_front_ends=solve_pair_front_ends(
                LocalizationBandPolicy(), TETRA_POSITIONS, sensor_ids, TETRA_NODE_IDS, SOUND_SPEED_MPS
            ),
            **measure_kwargs,
        )
        localized = localizer.localize(
            TETRA_POSITIONS, windows, SAMPLE_RATE_HZ, TEMPERATURE_C, HUMIDITY_FRACTION,
            sensor_node_ids=TETRA_NODE_IDS, **localize_kwargs,
        )
        localized_2d = localizer.localize_2d(
            TETRA_POSITIONS, windows, SAMPLE_RATE_HZ, TEMPERATURE_C, HUMIDITY_FRACTION, TETRA_HEIGHT_M,
            sensor_node_ids=TETRA_NODE_IDS, **localize_kwargs,
        )
        outputs.append(
            {
                "seed": seed,
                "azimuth_deg": azimuth_deg,
                "pairs": [
                    [m.sensor_a, m.sensor_b, m.tdoa_seconds, m.correlation_peak, m.weight] for m in measurements
                ],
                "localize": _plain(localized.model_dump(mode="json")),
                "localize_2d": _plain(localized_2d.model_dump(mode="json")),
            }
        )
    return outputs
