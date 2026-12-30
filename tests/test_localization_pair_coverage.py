"""Zero-filled (lost-packet) spans: per-pair coverage admission and weighting.

The canonical buffer keeps gaps zero-filled (playback and classifiers need
continuous audio); localization reads each window's coverage mask from the
same snapshot and weights / drops the TDOA pairs the fill touches
(``core/localization_pair_coverage.py``). Tau estimation is unchanged, and a
fully covered solve is byte-identical to the unweighted path.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core import advanced_localization
from minimappr.core.advanced_localization import EspritLocalizer, SRPPhatLocalizer
from minimappr.core.audio_buffer import MultiSensorBuffer, SensorStreamBuffer
from minimappr.core.localization import LocalizationEngine, LocalizationError, gcc_phat
from minimappr.core.localization_band_policy import LocalizationBandPolicy, solve_pair_front_ends
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.localization_pair_coverage import (
    PairCoveragePolicy,
    SensorPairCoverage,
    coverage_admitted_sensor_ids,
    dilate_gaps_forward,
    sensor_pair_coverage_for_solve,
)
from minimappr.core.spatial_constraints import build_node_spatial_constraints
from minimappr.core.subspace_bearing import esprit_bearing_prior
from minimappr.core.tdoa_measurements import PairMeasurementStats, measure_pair_tdoas
from tests.tetra_call_scene import (
    HUMIDITY_FRACTION,
    SAMPLE_RATE_HZ,
    SOUND_SPEED_MPS,
    TEMPERATURE_C,
    TETRA_HEIGHT_M,
    TETRA_NODE_ID,
    TETRA_NODE_IDS,
    TETRA_POSITIONS,
    WINDOW_SAMPLES,
    bird_call_windows as _bird_call_windows,
    bearing_error_deg as _bearing_error_deg,
    conditioned_windows as _conditioned,
    full_coverage_solve_outputs,
)

pytestmark = pytest.mark.parity

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "localization_full_coverage_golden.json"
GAPPED_SENSOR = f"{TETRA_NODE_ID}:ch0"
DEFAULT_POLICY = PairCoveragePolicy()
# The golden's iterative solves move up to 1.3e-6 between BLAS kernels and platforms.
GOLDEN_SOLVE_RELATIVE_TOLERANCE = 1e-5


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


def test_a_pair_sharing_no_audio_is_refused_even_at_a_zero_floor() -> None:
    policy = PairCoveragePolicy(minimum_pair_covered_fraction=0.0)
    first_half = np.arange(WINDOW_SAMPLES) < WINDOW_SAMPLES // 2
    coverage = SensorPairCoverage.from_coverage_masks(policy, {"a": first_half, "b": ~first_half}, SAMPLE_RATE_HZ)
    assert coverage is not None
    assert coverage.pair_covered_fraction("a", "b") == 0.0
    assert not coverage.admits_pair("a", "b")
    assert coverage.admits_pair("a", "unmasked")


def test_a_sensor_left_without_any_admitted_pair_leaves_the_solve() -> None:
    """Each passes alone (90 %), but ch0's gap is disjoint from the shared gap
    of the others: all of ch0's pairs keep 80 %, so ch0 leaves (and the
    own-coverage-only mode keeps it)."""
    sensor_ids = sorted(TETRA_POSITIONS)
    masks = {sensor_id: _mask(900, 128) for sensor_id in sensor_ids}
    masks[sensor_ids[0]] = _mask(100, 128)
    assert coverage_admitted_sensor_ids(object(), masks, sensor_ids, SAMPLE_RATE_HZ) == sensor_ids[1:]
    assert (
        coverage_admitted_sensor_ids(object(), masks, sensor_ids, SAMPLE_RATE_HZ, require_admitted_pair=False)
        == sensor_ids
    )
    # Two sensors with disjoint gaps: neither keeps a pair.
    assert coverage_admitted_sensor_ids(object(), {"a": _mask(0, 128), "b": _mask(640, 128)}, ["a", "b"], SAMPLE_RATE_HZ) == []


def test_policy_reads_config_keys() -> None:
    class _Config:
        localization_pair_min_covered_fraction = 0.7
        localization_pair_coverage_gap_dilation_seconds = 0.002

    assert PairCoveragePolicy.from_config(_Config()) == PairCoveragePolicy(0.7, 0.002)
    assert PairCoveragePolicy.from_config(object()) == PairCoveragePolicy()


def test_policy_is_forwarded_to_the_sidecar_with_matching_clap_defaults() -> None:
    """The sidecar's joint-coverage pair rule reads the same two Settings keys
    (env, separate from its whole-channel ``min_coverage_ratio``), and its clap
    defaults equal the Settings defaults."""
    import re

    from minimappr.ingest_sidecar_runtime import sidecar_pair_coverage_environment

    import dataclasses

    settings = dataclasses.replace(
        Settings(), localization_pair_min_covered_fraction=0.7, localization_pair_coverage_gap_dilation_seconds=0.002
    )
    assert sidecar_pair_coverage_environment(settings) == {
        "MINIMAPPR_LOCALIZATION_PAIR_MIN_COVERED_FRACTION": "0.7",
        "MINIMAPPR_LOCALIZATION_PAIR_COVERAGE_GAP_DILATION_SECONDS": "0.002",
    }
    clap_source = (
        Path(__file__).resolve().parents[1] / "minimappr-ingest-sidecar" / "src" / "localization_solve_config.rs"
    ).read_text()
    defaults = Settings()
    for env_name, default in (
        ("MINIMAPPR_LOCALIZATION_PAIR_MIN_COVERED_FRACTION", defaults.localization_pair_min_covered_fraction),
        ("MINIMAPPR_LOCALIZATION_PAIR_COVERAGE_GAP_DILATION_SECONDS", defaults.localization_pair_coverage_gap_dilation_seconds),
    ):
        literal = re.search(rf'env = "{env_name}",\s*default_value_t = ([0-9.eE+-]+)', clap_source)
        assert literal is not None and float(literal.group(1)) == default


def test_pair_coverage_keys_restart_a_rust_ingest_sidecar() -> None:
    """The sidecar reads both keys once, from its spawn env."""
    from minimappr.api import config_patch_restart_keys as restart_keys
    from minimappr.core.localization_pair_coverage import SIDECAR_FORWARDED_PAIR_COVERAGE_SETTING_KEYS
    from minimappr.ingest_sidecar_runtime import sidecar_pair_coverage_environment
    from minimappr.core.localization_overhaul_config import sidecar_environment_variable_name

    assert set(sidecar_pair_coverage_environment(Settings())) == {
        sidecar_environment_variable_name(key) for key in SIDECAR_FORWARDED_PAIR_COVERAGE_SETTING_KEYS
    }
    for key in SIDECAR_FORWARDED_PAIR_COVERAGE_SETTING_KEYS:
        assert key in restart_keys.rust_ingest_restart_required_keys(), key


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
        # Unmasked: four sensors, so the full-3D tier, with the zero fill at full weight.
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
    # Before the intra-array band fix (c/2d mask + taper) the unmasked solve was
    # off by up to 174 deg here; the band fix alone now holds it to a few deg, so
    # only an upper bound is pinned for it.
    assert max(unmasked_errors_deg) < 10.0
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


def _rounding_equal(recorded_value):
    """Floats, also nested in lists and dicts, to platform rounding level; everything else exactly."""
    if isinstance(recorded_value, float):
        return pytest.approx(recorded_value, rel=GOLDEN_SOLVE_RELATIVE_TOLERANCE, abs=1e-12)
    if isinstance(recorded_value, list):
        return [_rounding_equal(value) for value in recorded_value]
    if isinstance(recorded_value, dict):
        return {key: _rounding_equal(value) for key, value in recorded_value.items()}
    return recorded_value


def test_full_coverage_matches_the_pre_coverage_golden() -> None:
    """Gap-free windows through the production shortcut reproduce what the code
    before per-pair coverage computed (recorded from 32a60562): pair TDOAs,
    weights and both production-localizer results."""
    masks = {sensor_id: np.ones(WINDOW_SAMPLES, dtype=np.bool_) for sensor_id in TETRA_POSITIONS}
    production_coverage = sensor_pair_coverage_for_solve(Settings(), masks, sorted(TETRA_POSITIONS), SAMPLE_RATE_HZ)
    assert production_coverage is None
    outputs = full_coverage_solve_outputs(
        build_localizer_from_settings(Settings()),
        {"pair_coverage": production_coverage},
        {"sensor_pair_coverage": production_coverage},
    )
    golden = json.loads(GOLDEN_PATH.read_text())["outputs"]
    assert len(outputs) == len(golden)
    for output, recorded in zip(outputs, golden):
        # Rounding-level tolerance: the polyphase upsampling
        # (core/gcc_phat_upsampling.py) reproduces the recorded correlation
        # to ~1e-16, not bit for bit.
        assert len(output["pairs"]) == len(recorded["pairs"])
        for pair, recorded_pair in zip(output["pairs"], recorded["pairs"]):
            assert pair[:2] == recorded_pair[:2]
            assert pair[2:] == pytest.approx(recorded_pair[2:], rel=1e-12, abs=1e-15)
        for key in ("localize", "localize_2d"):
            # Fields added since the recording: the coverage counters (None
            # here), the residual-gated cross-node pair counter (no gated nodes
            # here) and the three-point-node height fields (None here).
            added = set(output[key]) - set(recorded[key])
            assert added <= {
                "pairs_coverage_excluded",
                "pairs_coverage_downweighted",
                "cross_node_pairs_residual_gated_excluded",
                "height_assumption",
                "horizontal_outcome",
                "alternative_positions_m",
            }
            assert all(output[key][field] in (None, 0) for field in added)
            for field, recorded_value in recorded[key].items():
                if field == "cross_node_pairs_measured" and recorded_value is None:
                    # Only gcc_phat counted these pairs at the recording; one tetra has none.
                    assert output[key][field] in (None, 0)
                    continue
                assert output[key][field] == _rounding_equal(recorded_value), (key, field)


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


# ------------------------------------------------- constraints beyond pairs
def _three_node_disjoint_gap_scene():
    """4 sensors on 3 nodes, each 50 % covered with disjoint gaps: every pair excluded."""
    rng = np.random.default_rng(0)
    positions = {
        "a1": np.array([0.0, 0.0, 1.5]),
        "a2": np.array([0.3, 0.0, 1.5]),
        "b1": np.array([3.0, 0.0, 1.5]),
        "c1": np.array([0.0, 3.0, 1.5]),
    }
    node_ids = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
    windows = {sensor_id: rng.standard_normal(WINDOW_SAMPLES).astype(np.float32) for sensor_id in positions}
    first_half = np.arange(WINDOW_SAMPLES) < WINDOW_SAMPLES // 2
    masks = {"a1": first_half, "a2": ~first_half, "b1": first_half, "c1": ~first_half}
    coverage = SensorPairCoverage.from_coverage_masks(DEFAULT_POLICY, masks, SAMPLE_RATE_HZ)
    return positions, node_ids, windows, coverage


@pytest.mark.parametrize("localizer", [LocalizationEngine(band_policy=LocalizationBandPolicy()), SRPPhatLocalizer()])
def test_amplitude_ratios_cannot_carry_a_solve_coverage_emptied(localizer) -> None:
    positions, node_ids, windows, coverage = _three_node_disjoint_gap_scene()
    with pytest.raises(LocalizationError, match="zero-filled window coverage"):
        localizer.localize(
            positions, windows, SAMPLE_RATE_HZ, TEMPERATURE_C, HUMIDITY_FRACTION,
            sensor_node_ids=node_ids, sensor_pair_coverage=coverage,
        )


def test_amplitude_levels_use_received_samples_only() -> None:
    rng = np.random.default_rng(5)
    positions = {"a": np.array([0.0, 0.0, 1.5]), "b": np.array([10.0, 0.0, 1.5])}
    windows = {sensor_id: rng.standard_normal(16 * WINDOW_SAMPLES) for sensor_id in positions}
    windows["b"][: windows["b"].size // 2] = 0.0
    coverage = SensorPairCoverage.from_coverage_masks(
        DEFAULT_POLICY, {"b": np.arange(windows["b"].size) >= windows["b"].size // 2}, SAMPLE_RATE_HZ
    )

    def log_ratio(pair_coverage):
        _, [amplitude] = build_node_spatial_constraints(
            sensor_positions=positions, sensor_windows=windows, sensor_node_ids={"a": "A", "b": "B"},
            sample_rate_hz=SAMPLE_RATE_HZ, sound_speed_mps=SOUND_SPEED_MPS, max_tau_s=0.05,
            interpolation_factor=4, gcc_phat_function=gcc_phat, bearing_strength=1.0,
            amplitude_ratio_strength=0.15, pair_measurements=[], pair_coverage=pair_coverage,
        )
        return amplitude.measured_log_amplitude_ratio

    # Zero fill reads as a 3 dB quieter node B unless only received samples count.
    assert log_ratio(None) == pytest.approx(np.log(np.sqrt(2.0)), abs=0.03)
    assert log_ratio(coverage) == pytest.approx(0.0, abs=0.03)


def test_joint_masking_zeroes_every_gap_on_every_channel() -> None:
    windows = {"a": np.ones(40), "b": np.full(40, 2.0), "c": np.full(40, 3.0)}
    coverage = SensorPairCoverage(DEFAULT_POLICY, {"a": _mask(0, 4, size=40), "b": _mask(30, 6, size=40)})
    masked, joint_fraction = coverage.jointly_masked_windows(windows, ["a", "b", "c"])
    assert joint_fraction == pytest.approx(30 / 40)
    for sensor_id, level in (("a", 1.0), ("b", 2.0), ("c", 3.0)):
        assert np.all(masked[sensor_id][:4] == 0.0) and np.all(masked[sensor_id][30:36] == 0.0)
        assert np.all(masked[sensor_id][4:30] == level) and np.all(masked[sensor_id][36:] == level)


def test_subspace_bearing_prior_reads_jointly_masked_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    windows = _conditioned(_bird_call_windows(3, 30.0)[0])
    windows[GAPPED_SENSOR][600:760] = 0.0  # 10 ms: admitted, weighted
    coverage = SensorPairCoverage.from_coverage_masks(DEFAULT_POLICY, {GAPPED_SENSOR: _mask(600, 160)}, SAMPLE_RATE_HZ)
    seen_windows = []

    def recording_prior(**inputs):
        seen_windows.append(inputs["sensor_windows"])
        return esprit_bearing_prior(**inputs)

    monkeypatch.setattr(advanced_localization, "esprit_bearing_prior", recording_prior)
    result = EspritLocalizer(band_policy=LocalizationBandPolicy()).localize(
        sensor_positions=TETRA_POSITIONS, sensor_windows=windows, sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION,
        sensor_node_ids=TETRA_NODE_IDS, sensor_pair_coverage=coverage,
    )
    [prior_windows] = seen_windows
    for sensor_id in TETRA_POSITIONS:
        assert np.all(prior_windows[sensor_id][600:760] == 0.0)
        np.testing.assert_array_equal(prior_windows[sensor_id][:600], windows[sensor_id][:600])
    assert result.pairs_coverage_downweighted == 3
