"""Separation scoreboard ratchet gate (M5).

Renders every catalog scene with ``minimappr-sim --stems`` (into the pytest temp dir), runs the
oracle baselines, and checks: the probe-C scene pins, pass-through == input SIR (0 +- 0.1 dB),
oracle masks >= 10 dB SIR, no regression against ``tests/data/separation_scoreboard_baseline.json``,
and the whole run inside the 90 s budget. Skips when the simulator binary is unavailable.
Regenerate the baseline with ``python scripts/run_separation_scoreboard.py --write-baseline``.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from minimappr.sim.separation.oracle_reference_separators import (
    BUILT_IN_SEPARATORS,
    EXTERNAL_SEPARATOR_ENTRY_POINTS,
    SeparatorUnavailableError,
    make_true_direction_delay_and_sum_separator,
    SeparationSceneGroundTruth,
    registered_separator_names,
    resolve_separator,
)
from minimappr.sim.separation.separation_gate_config import (
    COMMITTED_SCOREBOARD_BASELINE_PATH,
    DEFAULT_SEPARATION_GATE_CONFIG,
    SEPARATION_SCENARIO_DIRECTORY,
)
from minimappr.sim.separation.separation_scene_catalog import (
    SEPARATION_SCENE_CATALOG,
    SceneGating,
    renderable_scenes,
    scene_by_id,
    select_scenes,
)
from minimappr.sim.separation.separation_scene_rendering import (
    load_rendered_scene,
    render_scene_bundle,
    resolve_sim_binary,
)
from minimappr.sim.separation.separation_scoreboard import (
    compare_scoreboard_to_baseline,
    load_scoreboard_json,
    run_separation_scoreboard,
)
from minimappr.sim.separation.stem_bundle import build_synthetic_stem_bundle, stationary_emission

GATE = DEFAULT_SEPARATION_GATE_CONFIG
PCM16_HALF_STEP = 0.5 / 32767.0
FLOAT32_SUM_SLACK = 1e-6


def _sim_binary_or_skip():
    try:
        return resolve_sim_binary()
    except FileNotFoundError as missing:
        pytest.skip(f"separation gate SKIPPED: {missing}")


@pytest.fixture(scope="module")
def gate_run(tmp_path_factory):
    sim_binary = _sim_binary_or_skip()
    started = time.perf_counter()
    scoreboard = run_separation_scoreboard(
        select_scenes(GATE.gate_scene_ids),
        list(GATE.gate_separator_names),
        GATE.evaluation,
        GATE.scene_pins,
        tmp_path_factory.mktemp("separation_scene_cache"),
        sim_binary,
    )
    return scoreboard, time.perf_counter() - started


def test_catalog_matches_scenario_files_and_marks_special_scenes():
    on_disk = {path.stem for path in SEPARATION_SCENARIO_DIRECTORY.glob("*.toml")}
    assert on_disk == {scene.scene_id for scene in renderable_scenes()}
    assert scene_by_id("sep_two_birds_015deg").gating is SceneGating.REPORTED_NOT_GATED
    assert scene_by_id("sep_two_birds_060deg_reverberant_room").gating is SceneGating.GATED
    pending = [scene for scene in SEPARATION_SCENE_CATALOG if scene.gating is SceneGating.PENDING]
    assert all(scene.pending_reason and not scene.scenario_path.exists() for scene in pending)
    if pending:
        with pytest.raises(ValueError, match="pending"):
            select_scenes((pending[0].scene_id,))


def test_rendered_stems_sum_to_the_recorded_mixture(tmp_path):
    sim_binary = _sim_binary_or_skip()
    scene = scene_by_id("sep_bird_diffuse_ambient")
    bundle_path = render_scene_bundle(scene, tmp_path, sim_binary, GATE.evaluation.render_timeout_seconds)
    assert render_scene_bundle(scene, tmp_path, sim_binary, GATE.evaluation.render_timeout_seconds) == bundle_path
    rendered = load_rendered_scene(bundle_path, scene, GATE.evaluation.reference_channel)
    bundle = rendered.stem_bundle
    assert set(bundle.node_source_ids(scene.node_id)) == {"chsp-1", *(f"ambience-{k}" for k in range(8))}
    assert bundle.residual_stem(scene.node_id) is not None
    stem_sum = bundle.mixture_from_stems(scene.node_id)
    # Tetra nodes have no soft limiter: the WAV is the stem sum up to PCM16 rounding.
    assert np.max(np.abs(stem_sum - rendered.mixture)) <= PCM16_HALF_STEP + FLOAT32_SUM_SLACK
    rows = bundle.source("chsp-1").trajectory_rows_seconds()
    np.testing.assert_allclose(rows[0, 1:], [8.6603, 5.0, 1.5], atol=1e-3)
    assert rendered.ground_truth.sensor_positions_m.shape == (4, 3)


@pytest.mark.load_sensitive
def test_gate_runs_inside_the_runtime_budget(gate_run):
    _, elapsed_seconds = gate_run
    assert elapsed_seconds < GATE.runtime_budget_seconds


def test_gated_scenes_meet_probe_c_conditions(gate_run):
    scoreboard, _ = gate_run
    violations = [
        violation
        for conditions in scoreboard.scene_conditions
        if scoreboard.scene_gating[conditions.scene_id] == SceneGating.GATED.value
        for violation in conditions.violations(GATE.scene_pins)
    ]
    assert not violations, violations


def test_passthrough_reproduces_the_input_sir(gate_run):
    scoreboard, _ = gate_run
    acceptance = GATE.oracle_acceptance
    rows = [r for r in scoreboard.results_by_key().values() if r.separator_name == acceptance.passthrough_separator_name]
    assert rows
    for row in rows:
        assert abs(scoreboard.sir_improvement_db(row)) <= acceptance.passthrough_sir_tolerance_db, row


def test_equal_level_two_bird_passthrough_sir_is_near_zero(gate_run):
    """Absolute pass-through SIR on the equal-level pairs only drifts with clip duty cycle."""
    scoreboard, _ = gate_run
    for row in scoreboard.results_by_key().values():
        if row.separator_name == GATE.oracle_acceptance.passthrough_separator_name and row.scene_id.startswith("sep_two_birds"):
            assert abs(row.sir_db) < GATE.oracle_acceptance.equal_level_passthrough_absolute_sir_bound_db, row


def test_oracle_masks_reach_the_minimum_sir(gate_run):
    scoreboard, _ = gate_run
    acceptance = GATE.oracle_acceptance
    band = acceptance.oracle_mask_band.label if acceptance.oracle_mask_band else "full"
    rows = [
        r
        for r in scoreboard.results_by_key().values()
        if r.separator_name in acceptance.oracle_mask_separator_names
        and r.band_label == band
        and scoreboard.scene_gating[r.scene_id] == SceneGating.GATED.value
    ]
    assert rows
    failing = [r for r in rows if not r.sir_db >= acceptance.oracle_mask_minimum_sir_db]
    assert not failing, failing


def test_no_regression_against_committed_baseline(gate_run):
    scoreboard, _ = gate_run
    assert COMMITTED_SCOREBOARD_BASELINE_PATH.exists(), "run scripts/run_separation_scoreboard.py --write-baseline"
    comparison = compare_scoreboard_to_baseline(scoreboard, load_scoreboard_json(COMMITTED_SCOREBOARD_BASELINE_PATH), GATE.ratchet)
    assert comparison.passed, [f.describe() for f in comparison.regressions] + [str(k) for k in comparison.missing_rows]


def test_ratchet_flags_a_regression_and_a_missing_row(gate_run):
    scoreboard, _ = gate_run
    baseline = load_scoreboard_json(COMMITTED_SCOREBOARD_BASELINE_PATH)
    degraded = load_scoreboard_json(COMMITTED_SCOREBOARD_BASELINE_PATH)
    report = next(r for r in degraded.reports if r.separator_name == "ideal_ratio_mask" and r.scene_id == "sep_two_birds_060deg")
    report.results[0] = replace(report.results[0], sir_db=report.results[0].sir_db - 1.0)
    del report.results[1]
    comparison = compare_scoreboard_to_baseline(degraded, baseline, GATE.ratchet)
    assert [f.metric_name for f in comparison.regressions] == ["sir_db"]
    assert len(comparison.missing_rows) == 1 and not comparison.passed
    assert scoreboard.scene_gating["sep_two_birds_015deg"] == SceneGating.REPORTED_NOT_GATED.value


def test_scoreboard_json_round_trips(gate_run, tmp_path):
    scoreboard, _ = gate_run
    loaded = load_scoreboard_json(scoreboard.write_json(tmp_path / "scoreboard.json"))
    assert loaded.results_by_key() == scoreboard.results_by_key()
    assert loaded.input_sir_by_scene_source_band == scoreboard.input_sir_by_scene_source_band


def test_registering_a_separator_is_one_entry(monkeypatch):
    assert set(GATE.gate_separator_names) <= set(BUILT_IN_SEPARATORS)
    monkeypatch.setitem(EXTERNAL_SEPARATOR_ENTRY_POINTS, "missing_module_separator", "minimappr.no_such_module:separator")
    monkeypatch.setitem(EXTERNAL_SEPARATOR_ENTRY_POINTS, "passthrough_alias", "minimappr.sim.separation.oracle_reference_separators:passthrough_reference_mic")
    assert "passthrough_alias" in registered_separator_names()
    assert resolve_separator("passthrough_alias") is BUILT_IN_SEPARATORS["passthrough_reference_mic"]
    with pytest.raises(SeparatorUnavailableError, match="no_such_module"):
        resolve_separator("missing_module_separator")
    with pytest.raises(KeyError):
        resolve_separator("never_registered")


def test_delay_and_sum_aligns_a_synthetic_point_source_to_the_reference_mic():
    sample_rate_hz, frame_count, speed_of_sound_mps = 48_000, 9_600, 343.0
    microphones = np.array([[0.05, 0.0, 0.0], [-0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, -0.05, 0.0]])
    source_position = (3.0, 4.0, 0.0)
    rng = np.random.default_rng(11)
    dry = rng.standard_normal(frame_count + 400)
    frequencies = np.fft.rfftfreq(dry.size, 1.0 / sample_rate_hz)
    channels = []
    for microphone in microphones:
        delay_s = np.linalg.norm(np.asarray(source_position) - microphone) / speed_of_sound_mps
        channels.append(np.fft.irfft(np.fft.rfft(dry) * np.exp(-2j * math.pi * frequencies * delay_s), dry.size)[:frame_count])
    stems = np.asarray(channels)
    bundle = build_synthetic_stem_bundle(
        sample_rate_hz, {"n": {"bird": stems}}, source_emissions={"bird": [stationary_emission(0.0, 0.2, source_position)]}
    )
    truth = SeparationSceneGroundTruth(bundle, "n", ("bird",), 0, microphones, speed_of_sound_mps, sample_rate_hz)
    estimate = make_true_direction_delay_and_sum_separator()(stems, truth)["bird"]
    interior = slice(1024, frame_count - 1024)
    error = estimate[interior] - stems[0][interior]
    assert 10 * math.log10(np.sum(stems[0][interior] ** 2) / np.sum(error**2)) > 30.0
