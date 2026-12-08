"""Inverted-mic detection for positive-lobe intra-array pairs (``core/sensor_polarity.py``)."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.localization import gcc_phat
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.sensor_polarity import (
    GccPhatLobeProbe,
    SensorPolarityCheckConfig,
    SensorPolarityMonitor,
)
from minimappr.models import PairPolarityCheck
from tests.helpers import SIRITH_TETRA_SENSOR_OFFSETS_M

SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 1_024
SOURCE_BAND_HZ = (150.0, 3_200.0)
SOUND_SPEED_MPS = 343.2
INVERTED_SENSOR = "tetra:ch2"
SENSOR_POSITIONS = {
    f"tetra:ch{index}": np.asarray(offset_m, dtype=np.float64)
    for index, offset_m in enumerate(SIRITH_TETRA_SENSOR_OFFSETS_M)
}


def _plane_wave_windows(seed: int, inverted: frozenset[str] = frozenset()) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    azimuth_rad = rng.uniform(0.0, 2.0 * np.pi)
    direction = np.array([np.sin(azimuth_rad), np.cos(azimuth_rad), 0.2])
    direction /= np.linalg.norm(direction)
    total = 4 * WINDOW_SAMPLES
    spectrum = np.fft.rfft(rng.standard_normal(total))
    frequencies_hz = np.fft.rfftfreq(total, 1.0 / SAMPLE_RATE_HZ)
    spectrum[(frequencies_hz < SOURCE_BAND_HZ[0]) | (frequencies_hz > SOURCE_BAND_HZ[1])] = 0.0
    windows = {}
    for sensor_id, position_m in SENSOR_POSITIONS.items():
        arrival_s = -float(position_m @ direction) / SOUND_SPEED_MPS
        delayed = np.fft.irfft(spectrum * np.exp(-2j * np.pi * frequencies_hz * arrival_s), total)
        window = delayed[WINDOW_SAMPLES : 2 * WINDOW_SAMPLES] + 1e-3 * rng.standard_normal(WINDOW_SAMPLES)
        windows[sensor_id] = -window if sensor_id in inverted else window
    return windows


def test_lobe_probe_separates_an_inverted_pair_from_a_normal_one() -> None:
    windows = _plane_wave_windows(seed=3)
    signal, reference = windows["tetra:ch1"], windows["tetra:ch0"]
    ratios = []
    for sign in (1.0, -1.0):
        probe = GccPhatLobeProbe()
        gcc_phat(
            sign * signal,
            reference,
            SAMPLE_RATE_HZ,
            1.6e-4,
            band_hz=(50.0, 3266.0),
            phat_beta=0.7,
            positive_peak_only=True,
            lobe_probe=probe,
        )
        ratios.append(probe.negative_to_positive_peak_ratio)
    decisive = SensorPolarityCheckConfig().decisive_lobe_ratio
    assert ratios[0] <= 1.0 / decisive
    assert ratios[1] >= decisive


def _solve_checks(windows: dict[str, np.ndarray]) -> list[PairPolarityCheck]:
    engine = build_localizer_from_settings(Settings()).algorithms["gcc_phat"]
    result = engine.localize(SENSOR_POSITIONS, windows, SAMPLE_RATE_HZ, 20.0, 0.5)
    assert result.intra_array_polarity_checks is not None
    assert "intra_array_polarity_checks" not in result.model_dump()
    return result.intra_array_polarity_checks


def test_monitor_flags_only_the_inverted_mic_after_enough_pairs(caplog: pytest.LogCaptureFixture) -> None:
    config = SensorPolarityCheckConfig(min_decisive_pairs=12)
    monitor = SensorPolarityMonitor(config)
    caplog.set_level(logging.WARNING, logger="minimappr.core.sensor_polarity")
    for seed in range(8):
        monitor.record(_solve_checks(_plane_wave_windows(seed, frozenset({INVERTED_SENSOR}))))
        if seed == 2:
            # 3 solves x 3 pairs each: still under the minimum.
            assert monitor.suspected_inverted_sensors() == []
    assert monitor.suspected_inverted_sensors() == [INVERTED_SENSOR]
    assert monitor.inverted_pair_count == 3 * 8
    warnings = [record for record in caplog.records if INVERTED_SENSOR in record.getMessage()]
    assert len(warnings) == 1


def test_monitor_stays_quiet_on_a_correctly_wired_array() -> None:
    monitor = SensorPolarityMonitor(SensorPolarityCheckConfig(min_decisive_pairs=12))
    for seed in range(8):
        monitor.record(_solve_checks(_plane_wave_windows(seed)))
    assert monitor.suspected_inverted_sensors() == []
    assert monitor.decisive_pair_count == 6 * 8
    assert monitor.inverted_pair_count == 0


def test_tonal_pairs_are_not_decisive() -> None:
    monitor = SensorPolarityMonitor()
    monitor.record(
        [
            PairPolarityCheck(sensor_a="a", sensor_b="b", negative_to_positive_peak_ratio=1.1),
            PairPolarityCheck(sensor_a="a", sensor_b="c", negative_to_positive_peak_ratio=0.9),
            PairPolarityCheck(sensor_a="a", sensor_b="d", negative_to_positive_peak_ratio=float("nan")),
        ]
    )
    assert monitor.decisive_pair_count == 0


def test_fusion_metrics_expose_the_suspected_sensor() -> None:
    from types import SimpleNamespace

    from minimappr.core.fusion_node import FusionMetrics, FusionNode

    node = FusionNode.__new__(FusionNode)
    node._metrics = FusionMetrics()
    node._sensor_polarity_monitor = SensorPolarityMonitor(SensorPolarityCheckConfig(min_decisive_pairs=12))
    for seed in range(8):
        checks = _solve_checks(_plane_wave_windows(seed, frozenset({INVERTED_SENSOR})))
        node._record_cross_node_pair_stats(SimpleNamespace(intra_array_polarity_checks=checks))
    assert node._metrics.sensors_suspected_inverted_polarity == [INVERTED_SENSOR]
    assert node._metrics.localization_polarity_inverted_pair_count == 24
