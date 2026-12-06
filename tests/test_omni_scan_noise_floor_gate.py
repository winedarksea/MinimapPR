"""Plan 2E: omni-scan gate relative to each node's tracked noise floor."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.core.omni_scan_noise_floor_gate import (
    OmniScanNoiseFloorGate,
    OmniScanNoiseFloorGateConfig,
    sub_band_block_levels_db,
)
from minimappr.core.omni_scanner import ContinuousOmniScanner, OmniScanResult
from minimappr.sim.synthetic_noise_backgrounds import QUIET_BACKGROUND, in_band_rms, render_background
from tests.test_omni_scanner import _node, _Runtime, _Settings, _StubBuffer, _StubClassifier, _StubRegistry

SAMPLE_RATE_HZ = 48_000
WINDOW_SECONDS = 21.0
CHANNEL_COUNT = 4
CALL_BAND_HZ = (400.0, 3200.0)
SHIPPED_ABSOLUTE_MIN_RMS = 0.001
ENABLED_CONFIG = OmniScanNoiseFloorGateConfig(enabled=True)


def test_gate_config_defaults_to_enabled():
    assert OmniScanNoiseFloorGateConfig().enabled is True


def _quiet_site_channels(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return render_background(
        QUIET_BACKGROUND, CHANNEL_COUNT, int(WINDOW_SECONDS * SAMPLE_RATE_HZ), rng, sample_rate_hz=SAMPLE_RATE_HZ
    )


def _add_faint_syllable(channels: np.ndarray, in_band_snr_db: float, start_seconds: float = 10.0) -> np.ndarray:
    """A 60 ms 2-3 kHz FM syllable at ``in_band_snr_db`` over one microphone's in-band floor."""
    duration_seconds = 0.06
    times = np.arange(int(duration_seconds * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    syllable = np.sin(2 * np.pi * (2000.0 * times + 1000.0 * times**2 / (2 * duration_seconds))) * np.hanning(times.size)
    syllable *= in_band_rms(channels, CALL_BAND_HZ) * 10 ** (in_band_snr_db / 20) / np.sqrt(np.mean(syllable**2))
    with_call = channels.copy()
    start = int(start_seconds * SAMPLE_RATE_HZ)
    with_call[:, start : start + syllable.size] += syllable
    return with_call


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_noise_only_window_stays_under_the_relative_bar(seed):
    decision = OmniScanNoiseFloorGate(ENABLED_CONFIG).evaluate(
        "node-a", _quiet_site_channels(seed).mean(axis=0), SAMPLE_RATE_HZ, 0.0
    )
    assert decision.peak_excess_db is not None
    assert not decision.passed


@pytest.mark.parametrize("in_band_snr_db", [6.0, 10.0])
def test_faint_call_far_below_the_absolute_gate_passes_the_relative_gate(in_band_snr_db):
    audio = _add_faint_syllable(_quiet_site_channels(5), in_band_snr_db).mean(axis=0)
    # The window's full-band RMS is ~40 dB under the shipped absolute gate.
    assert np.sqrt(np.mean(audio**2)) < SHIPPED_ABSOLUTE_MIN_RMS / 50
    assert OmniScanNoiseFloorGate(ENABLED_CONFIG).evaluate("node-a", audio, SAMPLE_RATE_HZ, 0.0).passed


def test_tracked_floor_falls_at_once_and_rises_with_its_time_constant():
    gate = OmniScanNoiseFloorGate(ENABLED_CONFIG)
    quiet = _quiet_site_channels(8).mean(axis=0)
    gate.evaluate("node-a", 10.0 * quiet, SAMPLE_RATE_HZ, 0.0)
    loud_floor_db = gate.tracked_floor_db("node-a")
    gate.evaluate("node-a", quiet, SAMPLE_RATE_HZ, 30.0)
    quiet_floor_db = gate.tracked_floor_db("node-a")
    # 20 dB quieter window: the floor follows it in one scan.
    assert np.allclose(loud_floor_db - quiet_floor_db, 20.0, atol=1.0)
    # Back to the loud ambience: one scan later the floor has risen only
    # 1 - exp(-30 / 300) of the way, so the steady loud source still counts as activity.
    decision = gate.evaluate("node-a", 10.0 * quiet, SAMPLE_RATE_HZ, 60.0)
    risen_db = gate.tracked_floor_db("node-a") - quiet_floor_db
    expected_rise_fraction = 1.0 - np.exp(-30.0 / ENABLED_CONFIG.floor_rise_seconds)
    assert np.allclose(risen_db, expected_rise_fraction * 20.0, atol=1.0)
    assert decision.passed


def test_floors_are_tracked_per_node():
    gate = OmniScanNoiseFloorGate(ENABLED_CONFIG)
    quiet = _quiet_site_channels(9).mean(axis=0)
    gate.evaluate("node-a", quiet, SAMPLE_RATE_HZ, 0.0)
    gate.evaluate("node-b", 10.0 * quiet, SAMPLE_RATE_HZ, 0.0)
    assert np.allclose(gate.tracked_floor_db("node-b") - gate.tracked_floor_db("node-a"), 20.0, atol=1.0)


def test_band_is_clipped_to_nyquist_and_short_windows_are_not_judged():
    levels = sub_band_block_levels_db(np.ones(16_000), 16_000, ENABLED_CONFIG)
    assert levels is not None and levels.shape[1] <= ENABLED_CONFIG.sub_band_count
    too_short = np.zeros(int(ENABLED_CONFIG.block_seconds * SAMPLE_RATE_HZ))
    decision = OmniScanNoiseFloorGate(ENABLED_CONFIG).evaluate("node-a", too_short, SAMPLE_RATE_HZ, 0.0)
    assert not decision.passed and decision.peak_excess_db is None


def test_digital_silence_does_not_pass():
    decision = OmniScanNoiseFloorGate(ENABLED_CONFIG).evaluate(
        "node-a", np.zeros(int(WINDOW_SECONDS * SAMPLE_RATE_HZ)), SAMPLE_RATE_HZ, 0.0
    )
    assert not decision.passed


@pytest.mark.parametrize(
    "field_overrides",
    [{"relative_db": 0.0}, {"block_seconds": 0.0}, {"band_min_hz": 5000.0, "band_max_hz": 1000.0},
     {"sub_band_count": 0}, {"floor_percentile": 100.0}, {"floor_rise_seconds": 0.0}],
)
def test_invalid_config_is_rejected(field_overrides):
    with pytest.raises(ValueError):
        OmniScanNoiseFloorGateConfig(**field_overrides)


class _ShippedMinRmsSettings(_Settings):
    omni_scan_min_rms = SHIPPED_ABSOLUTE_MIN_RMS


async def _scan(windows, noise_floor_gate_config):
    results: list[OmniScanResult] = []

    async def _sink(result):
        results.append(result)

    scanner = ContinuousOmniScanner(
        settings=_ShippedMinRmsSettings(),
        classifier=_StubClassifier(),
        registry=_StubRegistry([_Runtime(_node(), list(windows))]),
        buffer=_StubBuffer(windows, sample_rate_hz=SAMPLE_RATE_HZ),
        sink=_sink,
        noise_floor_gate_config=noise_floor_gate_config,
    )
    await scanner.scan_once()
    return scanner, results


def _windows(channels: np.ndarray) -> dict[str, np.ndarray]:
    return {f"node-a:ch{index}": channel.astype(np.float32) for index, channel in enumerate(channels)}


@pytest.mark.asyncio
async def test_scanner_classifies_a_faint_call_only_with_the_relative_gate_on():
    windows = _windows(_add_faint_syllable(_quiet_site_channels(11), 10.0))
    absolute_only, absolute_results = await _scan(windows, OmniScanNoiseFloorGateConfig(enabled=False))
    assert absolute_results == [] and absolute_only.stats()["scans_skipped_rms"] == 1
    assert absolute_only.stats()["noise_floor_relative_gate_enabled"] is False

    relative, relative_results = await _scan(windows, ENABLED_CONFIG)
    assert len(relative_results) == 1
    stats = relative.stats()
    assert stats["scans_admitted_noise_floor_relative"] == 1
    assert stats["last_noise_floor_peak_excess_db"] >= ENABLED_CONFIG.relative_db


@pytest.mark.asyncio
async def test_scanner_relative_gate_skips_a_noise_only_quiet_window():
    scanner, results = await _scan(_windows(_quiet_site_channels(12)), ENABLED_CONFIG)
    assert results == [] and scanner.stats()["scans_skipped_rms"] == 1


@pytest.mark.asyncio
async def test_absolute_gate_still_admits_a_steady_loud_window_with_the_relative_gate_on():
    """OR, not replace: a steady loud source has no excess over its own floor
    but every window the absolute gate admits today is still classified."""
    steady_loud = 100.0 * _quiet_site_channels(13)
    scanner, results = await _scan(_windows(steady_loud), ENABLED_CONFIG)
    assert len(results) == 1
    assert scanner.stats()["scans_admitted_noise_floor_relative"] == 0


def test_sweep_capture_relative_gate_classifies_quiet_site_calls_the_absolute_gate_misses():
    """The faint-call admission sweep's omni replay (docs/faint_call_admission_results.md):
    at the quiet site the absolute gate classifies no call; the relative gate
    passes the scans holding calls and none holding only noise."""
    from minimappr.config import Settings
    from tests.faint_admission_funnel import funnel_scene
    from tests.faint_admission_offline_replays import replay_omni_scans
    from tests.faint_admission_sweep_fixtures import admission_schedule, render_admission_capture

    scene = funnel_scene()
    schedule = admission_schedule((20.0,))
    captures, _ = render_admission_capture(scene, QUIET_BACKGROUND, schedule, noise_only_tail_seconds=30.0)
    capture = next(iter(captures.values()))
    sensor_ids = scene.nodes[0].sensor_ids
    absolute_only_settings = Settings(omni_scan_noise_floor_relative_enabled=False)
    absolute = replay_omni_scans(capture, sensor_ids, schedule, clearest_channel_gate=False, settings=absolute_only_settings)
    # The shipped default (relative gate on) and the explicit config replay identically.
    default = replay_omni_scans(capture, sensor_ids, schedule, clearest_channel_gate=False, settings=Settings())
    relative = replay_omni_scans(
        capture, sensor_ids, schedule, clearest_channel_gate=False, settings=absolute_only_settings,
        noise_floor_gate_config=ENABLED_CONFIG,
    )
    assert [result.classified_call_indices for result in default] == [result.classified_call_indices for result in relative]
    assert all(not result.classified_call_indices for result in absolute)
    assert all(result.classified_call_indices for result in relative)
    assert all(result.scans_passing_gate_without_call == 0 for result in relative)
