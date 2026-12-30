"""Broadband gates for ``LcmvMultiSourceExtractor`` on nominal-manifold scenes (R4).

SIR is measured exactly: ``extract_with_components`` passes each known
mixture component through the same weights, post-filter gains and gate.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.types import CovarianceTier, DroppedNullReason, MultiSourceExtractor
from tests.object_render_simulation import (
    MICROPHONE_POSITIONS_M,
    NODE_ID,
    SAMPLE_RATE_HZ,
    START_TIME_NS,
    band_limited_noise,
    energy_db,
    extraction_config,
    gated_signal,
    render_source_to_microphones,
    source_position,
    static_trajectory,
)

TWO_SOURCE_SIR_GATE_DB = 30.0
BAND_NULL_GATE_DB = 40.0
DISTORTIONLESS_GATE_DB = 0.1
SENSOR_NOISE_STD = 1e-3
DISTANCE_M = 3.0


def _scene(sources: list[tuple[str, float, float, list[tuple[float, float]]]], duration_s: float, seed: int = 0):
    """sources: (id, azimuth, elevation, active spans). Returns (mixture, components, dry, trajectories)."""
    rng = np.random.default_rng(seed)
    sample_count = int(duration_s * SAMPLE_RATE_HZ)
    components, dry, trajectories = {}, {}, []
    for source_id, azimuth, elevation, spans in sources:
        dry[source_id] = gated_signal(band_limited_noise(rng, sample_count, 1000.0, 10_000.0), spans)
        components[source_id] = render_source_to_microphones(dry[source_id], source_position(azimuth, elevation, DISTANCE_M))
        trajectories.append(static_trajectory(source_id, azimuth, elevation, DISTANCE_M, spans))
    components["noise"] = SENSOR_NOISE_STD * rng.standard_normal((4, sample_count))
    mixture = sum(components.values()).astype(np.float32)
    return mixture, components, dry, tuple(trajectories)


def _run(mixture, components, trajectories, config=None, tuning=None):
    extractor = LcmvMultiSourceExtractor(config or extraction_config(), tuning)
    return extractor.extract_with_components(
        node_id=NODE_ID,
        microphone_signals=mixture,
        sample_rate_hz=SAMPLE_RATE_HZ,
        start_time_ns=START_TIME_NS,
        microphone_positions_node_local_m=MICROPHONE_POSITIONS_M,
        trajectories=trajectories,
        component_microphone_signals=components,
    )


def _band(signal: np.ndarray, center_hz: float, half_width_hz: float) -> np.ndarray:
    spectrum = np.fft.rfft(signal)
    frequencies = np.fft.rfftfreq(signal.size, d=1.0 / SAMPLE_RATE_HZ)
    spectrum[np.abs(frequencies - center_hz) > half_width_hz] = 0.0
    return np.fft.irfft(spectrum, n=signal.size)


def _overlap(start_s: float, end_s: float) -> slice:
    return slice(int(start_s * SAMPLE_RATE_HZ), int(end_s * SAMPLE_RATE_HZ))


def test_extractor_satisfies_protocol() -> None:
    extractor: MultiSourceExtractor = LcmvMultiSourceExtractor(extraction_config())
    assert callable(extractor.extract)


@pytest.mark.parametrize("separation_deg", [15.0, 30.0, 60.0, 120.0])
def test_two_source_sir_and_band_null_depth(separation_deg: float, record_property) -> None:
    sources = [("a", 20.0, 20.0, [(0.0, 2.2)]), ("b", 20.0 + separation_deg, 10.0, [(1.0, 3.2)])]
    mixture, components, _, trajectories = _scene(sources, 3.2, seed=int(separation_deg))
    outputs = _run(mixture, components, trajectories).component_outputs
    overlap = _overlap(1.1, 2.1)
    for target, interferer in (("a", "b"), ("b", "a")):
        sir = energy_db(outputs[target][target][overlap]) - energy_db(outputs[target][interferer][overlap])
        band_null = [
            energy_db(_band(outputs[target][target], f, 250.0)[overlap])
            - energy_db(_band(outputs[target][interferer], f, 250.0)[overlap])
            for f in (2000.0, 4000.0, 6000.0, 8000.0)
        ]
        record_property(f"sir_{target}_sep{int(separation_deg)}_db", round(float(sir), 1))
        assert sir >= TWO_SOURCE_SIR_GATE_DB, (target, sir)
        assert min(band_null) >= BAND_NULL_GATE_DB, (target, band_null)


def test_lone_source_is_distortionless_across_bands() -> None:
    mixture, components, dry, trajectories = _scene([("a", -40.0, 15.0, [(0.0, 2.0)])], 2.0, seed=3)
    outputs = _run(mixture, components, trajectories, extraction_config(postfilter_floor_db=0.0)).component_outputs
    interior = _overlap(0.2, 1.8)
    for center_hz in (1500.0, 2000.0, 4000.0, 6000.0, 8000.0, 9500.0):
        gain_db = energy_db(_band(outputs["a"]["a"], center_hz, 250.0)[interior]) - energy_db(
            _band(dry["a"], center_hz, 250.0)[interior]
        )
        assert abs(gain_db) <= DISTORTIONLESS_GATE_DB, (center_hz, gain_db)


def test_postfilter_keeps_target_band_and_reports_floor() -> None:
    mixture, components, dry, trajectories = _scene([("a", 70.0, 0.0, [(0.6, 2.4)])], 2.4, seed=4)
    result = _run(mixture, components, trajectories).result
    assert result.stems[0].covariance_tier is CovarianceTier.TARGET_SILENT_FRAMES
    interior = _overlap(0.8, 2.2)
    stem_in_band = _band(result.stems[0].samples, 5000.0, 3000.0)[interior]
    assert abs(energy_db(stem_in_band) - energy_db(_band(dry["a"], 5000.0, 3000.0)[interior])) < 0.5
    assert any("post-filter floor -15.0 dB" in note for note in result.stems[0].gain_notes)


def test_stem_is_silent_outside_activity_and_fade() -> None:
    mixture, components, _, trajectories = _scene([("a", 0.0, 0.0, [(0.5, 1.0)]), ("b", 90.0, 0.0, [(0.0, 2.0)])], 2.0)
    stem = _run(mixture, components, trajectories).result.stems[0].samples
    fade = int(extraction_config().activity_fade_ms * SAMPLE_RATE_HZ / 1000.0)
    assert not np.any(stem[: int(0.5 * SAMPLE_RATE_HZ) - fade - 1])
    assert not np.any(stem[int(1.0 * SAMPLE_RATE_HZ) + fade + 1 :])


def test_null_budget_drops_lowest_overlap_interferer_and_reports_it() -> None:
    sources = [
        ("t", 0.0, 0.0, [(0.0, 1.6)]),
        ("i1", 60.0, 0.0, [(0.0, 1.6)]),
        ("i2", 120.0, 0.0, [(0.0, 1.6)]),
        ("i3", -60.0, 0.0, [(0.0, 1.6)]),
        ("i4", -120.0, 30.0, [(0.8, 1.6)]),
    ]
    mixture, components, _, trajectories = _scene(sources, 1.6, seed=5)
    report = _run(mixture, components, trajectories).result.report
    target_summary = report.stems[0]
    assert target_summary.nulled_source_ids == ("i1", "i2", "i3")
    assert [(drop.interferer_source_id, drop.reason) for drop in target_summary.dropped_nulls] == [
        ("i4", DroppedNullReason.NULL_BUDGET_EXCEEDED)
    ]
    assert target_summary.dropped_nulls[0].affected_frame_count > 0


def test_too_close_interferer_is_reported_not_nulled() -> None:
    sources = [("a", 0.0, 0.0, [(0.0, 1.0)]), ("b", 2.0, 0.0, [(0.5, 1.5)])]
    mixture, components, _, trajectories = _scene(sources, 1.5)
    summary = _run(mixture, components, trajectories).result.report.stems[0]
    assert summary.nulled_source_ids == ()
    assert summary.dropped_nulls[0].reason == DroppedNullReason.TOO_CLOSE_TO_TARGET
    assert summary.dropped_nulls[0].angular_separation_deg == pytest.approx(2.0, abs=1e-6)


def test_always_active_target_uses_spatially_white_tier_explicitly() -> None:
    mixture, components, _, trajectories = _scene([("a", 0.0, 0.0, [(0.0, 1.0)]), ("b", 90.0, 0.0, [(0.0, 0.6)])], 1.0)
    result = _run(mixture, components, trajectories).result
    white = result.report.stems[0]
    assert white.covariance_tier is CovarianceTier.SPATIALLY_WHITE
    assert white.diagonal_loading_trace_relative == 0.0
    assert any("spatially_white" in note for note in white.gain_notes)
    assert any("post-filter disabled" in note for note in white.gain_notes)
    assert result.stems[0].covariance_tier is CovarianceTier.SPATIALLY_WHITE
    assert result.report.stems[1].covariance_tier is CovarianceTier.TARGET_SILENT_FRAMES


def test_leak_robust_tier_is_reported_with_its_loading() -> None:
    mixture, components, _, trajectories = _scene([("a", 0.0, 0.0, [(0.5, 1.0)])], 1.5)
    config = extraction_config(leak_robust_enabled=True)
    summary = _run(mixture, components, trajectories, config).result.report.stems[0]
    assert summary.covariance_tier is CovarianceTier.TARGET_SILENT_FRAMES_LEAK_ROBUST
    assert summary.diagonal_loading_trace_relative == config.leak_robust_diagonal_loading_trace_relative


def test_gating_error_leak_is_reduced_by_leak_robust_tier(record_property) -> None:
    """Truncated activity (gating error) puts the target into 'silent' frames; under capsule
    mismatch that cancels the target at default loading. The leak-robust tier limits it."""
    rng = np.random.default_rng(21)
    sample_count = 3 * SAMPLE_RATE_HZ
    mismatch = {"capsule_gains": 10.0 ** (rng.uniform(-1, 1, 4) / 20.0), "capsule_phases_rad": np.radians(rng.uniform(-5, 5, 4))}
    target = gated_signal(band_limited_noise(rng, sample_count, 1000.0, 10_000.0), [(0.0, 3.0)])
    interferer = gated_signal(band_limited_noise(rng, sample_count, 1000.0, 10_000.0), [(0.0, 3.0)])
    components = {
        "t": render_source_to_microphones(target, source_position(0.0, 10.0, DISTANCE_M), **mismatch),
        "i": render_source_to_microphones(interferer, source_position(45.0, 10.0, DISTANCE_M), **mismatch),
        "noise": SENSOR_NOISE_STD * rng.standard_normal((4, sample_count)),
    }
    mixture = sum(components.values()).astype(np.float32)
    # Claimed activity covers only the middle second; the true target plays throughout.
    trajectories = (
        static_trajectory("t", 0.0, 10.0, DISTANCE_M, [(1.0, 2.0)]),
        static_trajectory("i", 45.0, 10.0, DISTANCE_M, [(0.0, 3.0)]),
    )
    interior = _overlap(1.1, 1.9)
    gains = {}
    for name, leak_robust in (("default", False), ("leak_robust", True)):
        outputs = _run(mixture, components, trajectories, extraction_config(postfilter_floor_db=0.0, leak_robust_enabled=leak_robust))
        gains[name] = energy_db(outputs.component_outputs["t"]["t"][interior]) - energy_db(target[interior])
    record_property("gating_leak_target_gain_db", {key: round(float(value), 2) for key, value in gains.items()})
    print(f"\ngating-error leak: target gain {gains}")
    assert abs(gains["leak_robust"]) < abs(gains["default"])


def test_block_size_does_not_change_the_result() -> None:
    sources = [("a", 20.0, 0.0, [(0.0, 1.0)]), ("b", 100.0, 0.0, [(0.4, 1.4)])]
    mixture, _, _, trajectories = _scene(sources, 1.4, seed=8)
    stems = [
        _run(mixture, {}, trajectories, tuning=LcmvExtractorTuning(frames_per_block=block)).result
        for block in (5, 256)
    ]
    for small, large in zip(stems[0].stems, stems[1].stems):
        np.testing.assert_allclose(small.samples, large.samples, atol=1e-5)
    np.testing.assert_allclose(stems[0].residual_microphone_signals, stems[1].residual_microphone_signals, atol=1e-5)


def test_invalid_inputs_raise() -> None:
    mixture, _, _, trajectories = _scene([("a", 0.0, 0.0, [(0.0, 0.5)])], 0.5)
    with pytest.raises(ValueError, match="local frame"):
        _run(mixture, {}, (static_trajectory("x", 0.0, 0.0, 3.0, [(0.0, 0.5)], node_id="other"),))
    with pytest.raises(ValueError, match="duplicate"):
        _run(mixture, {}, trajectories + trajectories)
    with pytest.raises(ValueError, match="microphone_signals"):
        _run(mixture[:3], {}, trajectories)
