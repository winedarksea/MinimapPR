"""A sweep far above the noise shows its own matched-filter side lobes: they are not further sweeps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.phone_alignment.alignment_config import SweepDetectionConfig
from minimappr.calibration.phone_alignment.app_sweep_waveform import AppSweepSpec
from minimappr.calibration.phone_alignment.session_alignment import align_session
from minimappr.calibration.phone_alignment.session_description import load_session_file
from minimappr.calibration.phone_alignment.sweep_detection import detect_sweeps
from minimappr.calibration.phone_alignment.tetra_receivers import load_tetra_bundle
from scripts.measure_phone_alignment import clock_errors_at_heard_sweeps
from tests.phone_alignment_session_simulator import (
    SimulatedPhone,
    SimulatedTetra,
    SimulationSetup,
    simulate_session,
    sweep_value,
)

RATE = 32_000
LONG_SWEEP_SECONDS = 0.2  # the field app's default
LONG_SWEEP = AppSweepSpec("updown_hfm", 400.0, 3200.0, LONG_SWEEP_SECONDS)


def _detected_times_s(arrivals: list[tuple[float, float]]) -> list[float]:
    """Detections in a very quiet recording of sweeps given as (arrival second, amplitude)."""
    times = np.arange(4 * RATE) / RATE
    audio = np.random.default_rng(1).normal(0.0, 1e-4, times.shape[0])
    for arrival_s, amplitude in arrivals:
        audio += amplitude * sweep_value(times - arrival_s, LONG_SWEEP_SECONDS)
    found = detect_sweeps(audio[None, :].astype(np.float32), RATE, LONG_SWEEP, SweepDetectionConfig())
    return [detection.first_sample / RATE for detection in found]


def test_a_loud_sweep_is_detected_once() -> None:
    assert _detected_times_s([(2.0, 0.5)]) == pytest.approx([2.0], abs=1e-3)


def test_a_weaker_direct_sound_ahead_of_its_echo_is_kept() -> None:
    assert _detected_times_s([(1.9, 0.15), (2.0, 0.5)]) == pytest.approx([1.9, 2.0], abs=1e-3)


def test_a_faint_sweep_well_apart_from_a_loud_one_is_kept() -> None:
    assert _detected_times_s([(1.5, 0.002), (2.0, 0.5)]) == pytest.approx([1.5, 2.0], abs=1e-3)


def test_a_loud_quiet_site_session_aligns(tmp_path: Path) -> None:
    phone = SimulatedPhone("phone-0", (3.0, 0.5, 1.2), 0.0, period_count=8)
    tetra = SimulatedTetra("tetra-1", (0.0, 0.0, 1.5))
    setup = SimulationSetup([phone], [tetra], seconds=44.0, sweep_seconds=LONG_SWEEP_SECONDS, noise_rms=5e-5)
    session_path, truth = simulate_session(tmp_path / "s", setup, 1)
    bundle_path, entries = load_session_file(session_path)
    alignment = align_session(load_tetra_bundle(bundle_path), entries)
    errors = clock_errors_at_heard_sweeps(alignment.solution, "phone-0", truth)
    assert set(errors) == {"first", "middle", "last"}
    assert all(abs(item["error_us"]) < 1.96 * item["std_us"] for item in errors.values())


@pytest.mark.parametrize("sweep_seconds", [0.2, 1.0])
def test_the_end_of_a_noise_only_recording_holds_no_sweep(sweep_seconds: float) -> None:
    spec = AppSweepSpec("updown_hfm", 400.0, 3200.0, sweep_seconds)
    for seed in range(4):
        noise = np.random.default_rng(seed).normal(0.0, 1e-3, int(8.05 * RATE)).astype(np.float32)
        assert detect_sweeps(noise[None, :], RATE, spec, SweepDetectionConfig()) == []


def test_a_sweep_longer_than_the_fft_block_is_detected() -> None:
    spec = AppSweepSpec("updown_hfm", 400.0, 3200.0, 3.0)
    times = np.arange(12 * RATE) / RATE
    audio = np.random.default_rng(1).normal(0.0, 1e-2, times.shape[0]) + 0.1 * sweep_value(times - 4.0, 3.0)
    config = SweepDetectionConfig(fft_block_samples=1 << 16)  # 2 s
    (found,) = detect_sweeps(audio[None, :].astype(np.float32), RATE, spec, config)
    assert found.first_sample / RATE == pytest.approx(4.0, abs=1e-3)
