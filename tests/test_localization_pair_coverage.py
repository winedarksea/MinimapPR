"""Zero-filled (lost-packet) spans: per-pair coverage admission and weighting.

The canonical buffer keeps gaps zero-filled (playback and classifiers need
continuous audio); localization reads each window's coverage mask from the
same snapshot and weights / drops the TDOA pairs the fill touches
(``core/localization_pair_coverage.py``). Tau estimation is unchanged, and a
fully covered solve is byte-identical to the unweighted path.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from minimappr.audio_processing.stages import HighpassFilterStage
from minimappr.core.audio_buffer import MultiSensorBuffer, SensorStreamBuffer
from minimappr.core.localization import LocalizationEngine, gcc_phat
from minimappr.core.localization_band_policy import LocalizationBandPolicy, solve_pair_front_ends
from minimappr.core.localization_pair_coverage import (
    PairCoveragePolicy,
    SensorPairCoverage,
    coverage_admitted_sensor_ids,
    dilate_gaps_forward,
    sensor_pair_coverage_for_solve,
)
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.core.tdoa_measurements import PairMeasurementStats, measure_pair_tdoas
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
GAPPED_SENSOR = f"{TETRA_NODE_ID}:ch0"
DEFAULT_POLICY = PairCoveragePolicy()


def _mask(gap_start: int, gap_length: int, size: int = WINDOW_SAMPLES) -> np.ndarray:
    mask = np.ones(size, dtype=np.bool_)
    mask[gap_start : gap_start + gap_length] = False
    return mask


# ----------------------------------------------------------- coverage policy
def test_fully_covered_windows_build_no_coverage() -> None:
    masks = {sensor_id: np.ones(WINDOW_SAMPLES, dtype=np.bool_) for sensor_id in TETRA_POSITIONS}
    assert SensorPairCoverage.from_coverage_masks(DEFAULT_POLICY, masks, SAMPLE_RATE_HZ) is None


def test_pair_fraction_is_the_joint_coverage_of_both_sensors() -> None:
    # Two sensors each 90 % covered, with disjoint gaps: together 80 %.
    masks = {"a": _mask(0, 128), "b": _mask(640, 128)}
    coverage = SensorPairCoverage.from_coverage_masks(DEFAULT_POLICY, masks, SAMPLE_RATE_HZ)
    assert coverage is not None
    assert coverage.sensor_covered_fraction("a") == pytest.approx(0.9)
    assert coverage.pair_covered_fraction("a", "b") == pytest.approx(0.8)
    # A sensor with no mask is fully covered.
    assert coverage.pair_covered_fraction("a", "unmasked") == pytest.approx(0.9)
    assert coverage.admits_pair("a", "unmasked")
    assert not coverage.admits_pair("a", "b")
    assert coverage.scaled_pair_weight("a", "unmasked", 2.0) == pytest.approx(1.8)
    assert coverage.scaled_pair_weight("unmasked", "other", 2.0) == 2.0


def test_gap_dilation_extends_each_gap_forward_only() -> None:
    dilated = dilate_gaps_forward(_mask(10, 5, size=40), 4)
    assert dilated[:10].all()
    assert not dilated[10:19].any()
    assert dilated[19:].all()
    policy = PairCoveragePolicy(gap_dilation_seconds=4 / SAMPLE_RATE_HZ)
    coverage = SensorPairCoverage.from_coverage_masks(policy, {"a": _mask(10, 5, size=40)}, SAMPLE_RATE_HZ)
    assert coverage is not None and coverage.sensor_covered_fraction("a") == pytest.approx(31 / 40)


def test_policy_reads_config_keys() -> None:
    class _Config:
        localization_pair_min_covered_fraction = 0.7
        localization_pair_coverage_gap_dilation_seconds = 0.002

    assert PairCoveragePolicy.from_config(_Config()) == PairCoveragePolicy(0.7, 0.002)
    assert PairCoveragePolicy.from_config(object()) == PairCoveragePolicy()


def test_a_sensor_below_the_floor_leaves_the_solve() -> None:
    masks = {GAPPED_SENSOR: _mask(500, 320)}  # 20 ms of 80 ms: 75 % covered
    solve_ids = coverage_admitted_sensor_ids(object(), masks, sorted(TETRA_POSITIONS), SAMPLE_RATE_HZ)
    assert solve_ids == [sensor_id for sensor_id in sorted(TETRA_POSITIONS) if sensor_id != GAPPED_SENSOR]
    light_gap = {GAPPED_SENSOR: _mask(500, 80)}  # 5 ms: 94 % covered, stays
    assert coverage_admitted_sensor_ids(object(), light_gap, sorted(TETRA_POSITIONS), SAMPLE_RATE_HZ) == sorted(
        TETRA_POSITIONS
    )


# -------------------------------------------------------------- buffer reads
async def test_centered_window_with_coverage_comes_from_one_snapshot() -> None:
    start_time_ns = 1_000_000_000_000_000_000
    buffer = MultiSensorBuffer(max_duration_seconds=5.0)
    packet = np.arange(800, dtype=np.float32) + 1.0
    # Packets 0 and 2 arrive; packet 1 (50 ms) is lost and zero-filled.
    for packet_index in (0, 2):
        await buffer.append(
            sensor_id="s",
            sample_rate_hz=SAMPLE_RATE_HZ,
            start_time_ns=start_time_ns + packet_index * 50_000_000,
            samples=packet,
        )
    center_time_ns = start_time_ns + 75_000_000
    windows, coverage_masks = await buffer.get_synchronized_window_with_coverage(
        sensor_ids=["s", "missing"], center_time_ns=center_time_ns, window_seconds=0.15, sample_rate_hz=SAMPLE_RATE_HZ
    )
    plain = await buffer.get_synchronized_window(
        sensor_ids=["s"], center_time_ns=center_time_ns, window_seconds=0.15, sample_rate_hz=SAMPLE_RATE_HZ
    )
    assert set(windows) == set(coverage_masks) == {"s"}
    # Same samples as the plain read (whose shape every other caller keeps).
    np.testing.assert_array_equal(windows["s"], plain["s"])
    assert windows["s"].shape == coverage_masks["s"].shape == (2400,)
    assert not coverage_masks["s"][800:1600].any() and np.all(windows["s"][800:1600] == 0.0)
    assert coverage_masks["s"][:800].all() and coverage_masks["s"][1600:].all()


def test_window_with_coverage_is_none_outside_the_buffer() -> None:
    buffer = SensorStreamBuffer(sample_rate_hz=SAMPLE_RATE_HZ, max_duration_seconds=1.0)
    assert buffer.get_window_with_coverage(center_time_ns=0, window_seconds=0.08) is None


# ----------------------------------------------------- synthetic tetra scene
def _bird_call_windows(seed: int, azimuth_deg: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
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


def _conditioned(windows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The live localization high-pass (50 Hz, isolated-window steady state)."""
    highpass = HighpassFilterStage(cutoff_hz=50.0)
    return {sensor_id: highpass.process_window(window.astype(np.float32), SAMPLE_RATE_HZ) for sensor_id, window in windows.items()}


def _bearing_error_deg(position_m, direction: np.ndarray) -> float:
    offset = np.asarray(position_m)[:2] - np.mean(list(TETRA_POSITIONS.values()), axis=0)[:2]
    unit = offset / np.linalg.norm(offset)
    return float(np.degrees(np.arccos(np.clip(np.dot(unit, direction[:2]), -1.0, 1.0))))


SCENE_CASES = [(seed, azimuth_deg) for seed in range(6) for azimuth_deg in (30.0, 120.0, 250.0)]
# 20 ms lost packet through the call on ch0 only: 75 % covered, under the 0.85 floor.
GAP_START = WINDOW_SAMPLES // 2 - 160
GAP_SAMPLES = 320


def _gapped(windows: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    gapped = {sensor_id: window.copy() for sensor_id, window in windows.items()}
    gapped[GAPPED_SENSOR][GAP_START : GAP_START + GAP_SAMPLES] = 0.0
    masks = {sensor_id: np.ones(WINDOW_SAMPLES, dtype=np.bool_) for sensor_id in windows}
    masks[GAPPED_SENSOR] = _mask(GAP_START, GAP_SAMPLES)
    return gapped, masks


def _engine() -> LocalizationEngine:
    return LocalizationEngine(band_policy=LocalizationBandPolicy())


def test_one_gapped_tetra_channel_keeps_a_correct_bearing() -> None:
    engine = _engine()
    unmasked_errors_deg = []
    coverage_errors_deg = []
    pair_drop_errors_deg = []
    for seed, azimuth_deg in SCENE_CASES:
        windows, direction = _bird_call_windows(seed, azimuth_deg)
        gapped, masks = _gapped(windows)
        conditioned = _conditioned(gapped)
        # Today: four sensors, so the full-3D tier, with the zero fill at full weight.
        unmasked = engine.localize(
            TETRA_POSITIONS, conditioned, SAMPLE_RATE_HZ, TEMPERATURE_C, HUMIDITY_FRACTION,
            sensor_node_ids=TETRA_NODE_IDS,
        )
        unmasked_errors_deg.append(_bearing_error_deg(unmasked.position_m, direction))
        # Coverage: ch0 leaves the solve (so the tier count), the rest solve on the 2D tier.
        solve_ids = coverage_admitted_sensor_ids(object(), masks, sorted(TETRA_POSITIONS), SAMPLE_RATE_HZ)
        assert GAPPED_SENSOR not in solve_ids and len(solve_ids) == 3
        assert sensor_pair_coverage_for_solve(object(), masks, solve_ids, SAMPLE_RATE_HZ) is None
        solved = engine.localize_2d(
            {sensor_id: TETRA_POSITIONS[sensor_id] for sensor_id in solve_ids},
            {sensor_id: conditioned[sensor_id] for sensor_id in solve_ids},
            SAMPLE_RATE_HZ, TEMPERATURE_C, HUMIDITY_FRACTION, TETRA_HEIGHT_M,
            sensor_node_ids=TETRA_NODE_IDS,
        )
        coverage_errors_deg.append(_bearing_error_deg(solved.position_m, direction))
        # The 2D engine given every sensor drops ch0's pair itself.
        pair_coverage = sensor_pair_coverage_for_solve(object(), masks, sorted(TETRA_POSITIONS), SAMPLE_RATE_HZ)
        pair_dropped = engine.localize_2d(
            TETRA_POSITIONS, conditioned, SAMPLE_RATE_HZ, TEMPERATURE_C, HUMIDITY_FRACTION, TETRA_HEIGHT_M,
            sensor_node_ids=TETRA_NODE_IDS, sensor_pair_coverage=pair_coverage,
        )
        assert pair_dropped.reference_sensor != GAPPED_SENSOR
        assert pair_dropped.pairs_coverage_excluded == 1
        pair_drop_errors_deg.append(_bearing_error_deg(pair_dropped.position_m, direction))
    assert max(unmasked_errors_deg) > 30.0 and float(np.mean(unmasked_errors_deg)) > 8.0
    assert max(coverage_errors_deg) < 4.0 and float(np.mean(coverage_errors_deg)) < 2.0
    assert max(pair_drop_errors_deg) < 4.0 and float(np.mean(pair_drop_errors_deg)) < 2.0


def _measure(windows, coverage, stats=None):
    sensor_ids = sorted(TETRA_POSITIONS)
    return measure_pair_tdoas(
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
        stats=stats,
        pair_front_ends=solve_pair_front_ends(
            LocalizationBandPolicy(), TETRA_POSITIONS, sensor_ids, TETRA_NODE_IDS, SOUND_SPEED_MPS
        ),
        pair_coverage=coverage,
    )


def test_full_coverage_measurements_are_byte_identical() -> None:
    windows = _conditioned(_bird_call_windows(1, 120.0)[0])
    all_covered = SensorPairCoverage(
        DEFAULT_POLICY, {sensor_id: np.ones(WINDOW_SAMPLES, dtype=np.bool_) for sensor_id in TETRA_POSITIONS}
    )
    assert _measure(windows, all_covered) == _measure(windows, None)


def test_light_gap_scales_weights_and_keeps_every_tau() -> None:
    windows, _ = _bird_call_windows(2, 30.0)
    gapped = {sensor_id: window.copy() for sensor_id, window in windows.items()}
    gapped[GAPPED_SENSOR][600:680] = 0.0  # 5 ms: 93.75 % covered
    conditioned = _conditioned(gapped)
    coverage = SensorPairCoverage.from_coverage_masks(DEFAULT_POLICY, {GAPPED_SENSOR: _mask(600, 80)}, SAMPLE_RATE_HZ)
    stats = PairMeasurementStats()
    weighted = _measure(conditioned, coverage, stats)
    unweighted = _measure(conditioned, None)
    assert [(m.sensor_a, m.sensor_b, m.tdoa_seconds, m.correlation_peak) for m in weighted] == [
        (m.sensor_a, m.sensor_b, m.tdoa_seconds, m.correlation_peak) for m in unweighted
    ]
    for weighted_pair, unweighted_pair in zip(weighted, unweighted):
        touches_gap = GAPPED_SENSOR in (weighted_pair.sensor_a, weighted_pair.sensor_b)
        expected = unweighted_pair.weight * (0.9375 if touches_gap else 1.0)
        assert weighted_pair.weight == pytest.approx(expected)
    assert stats.pairs_coverage_downweighted == 3 and stats.pairs_coverage_excluded == 0


def test_heavy_gap_drops_the_gapped_pairs_and_reports_them() -> None:
    gapped, masks = _gapped(_bird_call_windows(0, 120.0)[0])
    coverage = SensorPairCoverage.from_coverage_masks(DEFAULT_POLICY, masks, SAMPLE_RATE_HZ)
    stats = PairMeasurementStats()
    measurements = _measure(_conditioned(gapped), coverage, stats)
    assert len(measurements) == 3
    assert all(GAPPED_SENSOR not in (m.sensor_a, m.sensor_b) for m in measurements)
    assert stats.pairs_coverage_excluded == 3
