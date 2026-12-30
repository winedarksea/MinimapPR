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

pytestmark = pytest.mark.parity

SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 1_024
SOURCE_BAND_HZ = (150.0, 3_200.0)
SOUND_SPEED_MPS = 343.2
INVERTED_SENSOR = "tetra:ch2"
DEAD_SENSOR = "tetra:ch3"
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


# --- Rust sidecar parity -------------------------------------------------------


def test_sidecar_flags_the_same_inverted_sensor_as_python() -> None:
    """Same windows through the Python solver + monitor and the sidecar's SRP
    solve + monitor (``sensor-polarity-oracle``): same pair verdicts, same
    flagged sensor, same counts."""
    import dataclasses
    import json
    import subprocess

    from minimappr.core.localization_band_policy import band_policy_from_config
    from minimappr.core.sensor_polarity import polarity_check_config_from_settings
    from tests.rust_sidecar_binary import build_rust_sidecar_binary, cargo_is_available

    if not cargo_is_available():
        pytest.skip("cargo is required to build the Rust sidecar oracle")
    settings = Settings()
    config = dataclasses.replace(polarity_check_config_from_settings(settings), min_decisive_pairs=12)
    sensor_ids = sorted(SENSOR_POSITIONS)
    solves = [_plane_wave_windows(seed, frozenset({INVERTED_SENSOR})) for seed in range(8)]
    # A dead mic: its pairs have an all-zero lag window, decisive on neither side.
    dead_mic_solve = _plane_wave_windows(11, frozenset({INVERTED_SENSOR}))
    dead_mic_solve[DEAD_SENSOR] = np.zeros_like(dead_mic_solve[DEAD_SENSOR])
    solves.append(dead_mic_solve)

    python_monitor = SensorPolarityMonitor(config)
    python_ratios: list[dict[frozenset[str], float]] = []
    for windows in solves:
        checks = _solve_checks(windows)
        python_monitor.record(checks)
        python_ratios.append({frozenset((c.sensor_a, c.sensor_b)): c.negative_to_positive_peak_ratio for c in checks})

    request = {
        "config": dataclasses.asdict(config),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "sound_speed_mps": SOUND_SPEED_MPS,
        "interp_factor": settings.gcc_phat_interp_factor,
        "band_policy": dataclasses.asdict(band_policy_from_config(settings)),
        "sensor_ids": sensor_ids,
        "mic_positions_m": [SENSOR_POSITIONS[sensor_id].tolist() for sensor_id in sensor_ids],
        "solves": [[windows[sensor_id].astype(np.float32).tolist() for sensor_id in sensor_ids] for windows in solves],
    }
    completed = subprocess.run(
        [str(build_rust_sidecar_binary()), "sensor-polarity-oracle"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=True,
    )
    rust = json.loads(completed.stdout)

    decisive = config.decisive_lobe_ratio

    def verdict(ratio: float) -> str:
        return "inverted" if ratio >= decisive else "normal" if ratio <= 1.0 / decisive else "undecided"

    for python_solve, rust_solve in zip(python_ratios, rust["pair_checks"]):
        rust_solve_ratios = {
            frozenset((check["sensor_a"], check["sensor_b"])): float(check["negative_to_positive_peak_ratio"])
            for check in rust_solve
        }
        assert set(rust_solve_ratios) == set(python_solve)
        for pair, python_ratio in python_solve.items():
            assert verdict(rust_solve_ratios[pair]) == verdict(python_ratio), (pair, rust_solve_ratios[pair], python_ratio)
    assert rust["snapshot"] == {
        "sensors_suspected_inverted_polarity": python_monitor.suspected_inverted_sensors(),
        "localization_polarity_decisive_pair_count": python_monitor.decisive_pair_count,
        "localization_polarity_inverted_pair_count": python_monitor.inverted_pair_count,
    }
    assert python_monitor.suspected_inverted_sensors() == [INVERTED_SENSOR]
    dead_pairs = [pair for pair in python_ratios[-1] if DEAD_SENSOR in pair]
    assert len(dead_pairs) == 3
    assert all(np.isnan(python_ratios[-1][pair]) for pair in dead_pairs)


# --- Operator polarity override ----------------------------------------------


def test_polarity_override_validation_and_count_rule() -> None:
    from pydantic import ValidationError

    from minimappr.core.node_override_application import (
        applicable_sensor_polarity_override,
        sensor_polarity_signs_for_frame,
    )
    from minimappr.models import NodeOverrides

    for invalid in ([1, 0], [1, 2], [True, -1], [1.0, -1], [], "1,-1"):
        with pytest.raises(ValidationError):
            NodeOverrides(sensor_polarity=invalid)
    override = NodeOverrides(sensor_polarity=[1, -1, 1, 1])
    assert applicable_sensor_polarity_override(override, 4) == (1, -1, 1, 1)
    assert applicable_sensor_polarity_override(override, 3) is None
    assert applicable_sensor_polarity_override(NodeOverrides(sensor_polarity=[1, 1]), 2) is None
    np.testing.assert_array_equal(sensor_polarity_signs_for_frame("n", override, 4), [1.0, -1.0, 1.0, 1.0])
    assert sensor_polarity_signs_for_frame("n", override, 2) is None


def test_polarity_override_clears_the_python_flag() -> None:
    """Flipping the flagged mic at ingest gives the solver same-polarity audio."""
    from minimappr.core.node_override_application import sensor_polarity_signs_for_frame
    from minimappr.models import NodeOverrides

    sensor_ids = sorted(SENSOR_POSITIONS)
    signs = sensor_polarity_signs_for_frame(
        "tetra", NodeOverrides(sensor_polarity=[1, 1, -1, 1]), len(sensor_ids)
    )
    monitor = SensorPolarityMonitor(SensorPolarityCheckConfig(min_decisive_pairs=12))
    for seed in range(8):
        windows = _plane_wave_windows(seed, frozenset({INVERTED_SENSOR}))
        frame = np.stack([windows[sensor_id] for sensor_id in sensor_ids]) * signs[:, np.newaxis]
        monitor.record(_solve_checks(dict(zip(sensor_ids, frame))))
    assert monitor.suspected_inverted_sensors() == []
    assert monitor.inverted_pair_count == 0


def test_an_operator_flip_change_restarts_the_sensor_and_clears_its_flag() -> None:
    monitor = SensorPolarityMonitor(SensorPolarityCheckConfig(min_decisive_pairs=12))
    for seed in range(8):
        monitor.record(_solve_checks(_plane_wave_windows(seed, frozenset({INVERTED_SENSOR}))), operator_flipped=lambda _: False)
    assert monitor.suspected_inverted_sensors() == [INVERTED_SENSOR]
    flipped = lambda sensor_id: sensor_id == INVERTED_SENSOR  # noqa: E731
    # The first solve after the operator's flip clears the flag; old counts are gone.
    monitor.record(_solve_checks(_plane_wave_windows(20)), operator_flipped=flipped)
    assert monitor.suspected_inverted_sensors() == []
    for seed in range(8):
        monitor.record(_solve_checks(_plane_wave_windows(seed)), operator_flipped=flipped)
    assert monitor.suspected_inverted_sensors() == []


async def test_registry_reports_the_applied_operator_flip() -> None:
    from minimappr.core.node_registry import NodeRegistry
    from minimappr.models import NodeSpec, NodeType

    registry = NodeRegistry()
    await registry.upsert(
        NodeSpec(
            id="tetra",
            node_type=NodeType.SIRITH_TETRA,
            position_m=(0.0, 0.0, 0.0),
            sensor_offsets_m=[tuple(offset) for offset in SENSOR_POSITIONS.values()],
            capabilities=["audio"],
        ),
        1,
    )
    assert not registry.sensor_flipped_by_operator(INVERTED_SENSOR)
    await registry.set_overrides("tetra", {"sensor_polarity": [1, 1, -1, 1]})
    assert registry.sensor_flipped_by_operator(INVERTED_SENSOR)
    assert not registry.sensor_flipped_by_operator("tetra:ch0")
    # A count that does not match the reported channels is not applied by ingest.
    await registry.set_overrides("tetra", {"sensor_polarity": [1, -1]})
    assert not registry.sensor_flipped_by_operator("tetra:ch1")
    assert not registry.sensor_flipped_by_operator("missing:ch0")
