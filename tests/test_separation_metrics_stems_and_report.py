"""Stem-bundle loading and separation-report checks (minimappr.sim.separation)."""

from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest

from minimappr.sim.separation.separation_metrics import BandLimitConfig, SeparationMetricConfig
from minimappr.sim.separation.separation_report import (
    format_markdown_table,
    evaluate_source_estimates,
    load_scene_report_json,
)
from minimappr.sim.separation.stem_bundle import (
    STEM_BUNDLE_LAYOUT,
    build_synthetic_stem_bundle,
    load_stem_bundle,
    stationary_emission,
    write_stem_bundle_directory,
)

SAMPLE_RATE_HZ = 48_000
SIGNAL_SAMPLES = 24_000
CHANNELS = 4


def _two_bird_bundle(seed: int = 0, residual_scale: float = 0.01):
    rng = np.random.default_rng(seed)
    robin = 0.1 * rng.standard_normal((CHANNELS, SIGNAL_SAMPLES))
    tanager = 0.1 * rng.standard_normal((CHANNELS, SIGNAL_SAMPLES))
    residual = residual_scale * rng.standard_normal((CHANNELS, SIGNAL_SAMPLES))
    return build_synthetic_stem_bundle(
        SAMPLE_RATE_HZ,
        {"node-a": {"robin-1": robin, "tanager-1": tanager}},
        source_labels={"robin-1": "American Robin", "tanager-1": "Scarlet Tanager"},
        source_emissions={
            "robin-1": [stationary_emission(0.1, 0.4, (10.0, 0.0, 2.0))],
            "tanager-1": [
                {
                    "start_s": 0.0,
                    "end_s": 0.5,
                    "trajectory_m": [[0.5, 1.0, 10.0, 2.0], [0.0, 0.0, 10.0, 2.0]],
                }
            ],
        },
        node_residual_stems={"node-a": residual},
    )


def test_synthetic_bundle_exposes_stems_mixture_and_trajectories():
    bundle = _two_bird_bundle()
    assert bundle.node_source_ids("node-a") == ["robin-1", "tanager-1"]
    assert bundle.source_stem("node-a", "robin-1").shape == (CHANNELS, SIGNAL_SAMPLES)
    expected_mixture = (
        bundle.source_stem("node-a", "robin-1")
        + bundle.source_stem("node-a", "tanager-1")
        + bundle.residual_stem("node-a")
    )
    np.testing.assert_allclose(bundle.mixture_from_stems("node-a"), expected_mixture, atol=1e-7)
    np.testing.assert_allclose(bundle.source("tanager-1").trajectory_rows_seconds()[1], [0.5, 1.0, 10.0, 2.0])
    static_row = bundle.source("robin-1").trajectory_rows_seconds()
    np.testing.assert_allclose(static_row, [[0.1, 10.0, 0.0, 2.0]])
    assert bundle.source("robin-1").emission_intervals_seconds() == [(0.1, 0.4)]


@pytest.mark.parametrize("as_zip", [False, True])
def test_directory_and_zip_round_trip(tmp_path, as_zip):
    original = _two_bird_bundle(seed=1)
    bundle_directory = write_stem_bundle_directory(original, tmp_path / "bundle")
    bundle_path = bundle_directory
    if as_zip:
        bundle_path = tmp_path / "bundle.zip"
        with zipfile.ZipFile(bundle_path, "w") as archive:
            for member in bundle_directory.rglob("*"):
                if member.is_file():
                    archive.write(member, member.relative_to(bundle_directory).as_posix())
    loaded = load_stem_bundle(bundle_path)
    assert loaded.sample_rate_hz == SAMPLE_RATE_HZ
    assert loaded.source("robin-1").label == "American Robin"
    assert loaded.node("node-a").channel_sensor_ids == original.node("node-a").channel_sensor_ids
    for source_id in original.source_ids:
        np.testing.assert_array_equal(loaded.source_stem("node-a", source_id), original.source_stem("node-a", source_id))
    np.testing.assert_array_equal(loaded.residual_stem("node-a"), original.residual_stem("node-a"))


def test_non_float32_stem_arrays_are_rejected(tmp_path):
    bundle_directory = write_stem_bundle_directory(_two_bird_bundle(seed=2), tmp_path / "bundle")
    stem_path = bundle_directory / STEM_BUNDLE_LAYOUT.stem_path("node-a", "robin-1")
    np.save(stem_path, np.zeros((CHANNELS, SIGNAL_SAMPLES), dtype=np.float64))
    with pytest.raises(ValueError, match="dtype"):
        load_stem_bundle(bundle_directory).source_stem("node-a", "robin-1")


def test_loader_reads_simulator_manifest_keys(tmp_path):
    bundle_directory = write_stem_bundle_directory(_two_bird_bundle(seed=7), tmp_path / "bundle")
    manifest = json.loads((bundle_directory / STEM_BUNDLE_LAYOUT.manifest_path).read_text())
    assert manifest["kind"] == "minimappr_sim_source_stems"
    assert [s["stem_kind"] for s in manifest["stems"]][-1] == "background_noise"
    assert manifest["stems"][0]["files"] == {"node-a": "stems/node-a/robin-1.npy"}
    loaded = load_stem_bundle(bundle_directory)
    assert loaded.source_ids == ["robin-1", "tanager-1"]  # noise stem is the residual, not a source


def test_loader_rejects_missing_manifest_and_mismatched_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="--stems"):
        load_stem_bundle(tmp_path)
    bundle_directory = write_stem_bundle_directory(_two_bird_bundle(seed=3), tmp_path / "bundle")
    manifest_path = bundle_directory / STEM_BUNDLE_LAYOUT.manifest_path
    manifest = json.loads(manifest_path.read_text())
    manifest["nodes"][0]["frame_count"] = SIGNAL_SAMPLES + 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="frame_count"):
        load_stem_bundle(bundle_directory).source_stem("node-a", "robin-1")
    manifest["nodes"][0]["frame_count"] = SIGNAL_SAMPLES
    manifest["stems"][0]["files"]["ghost-node"] = "stems/ghost-node/robin-1.npy"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="undeclared"):
        load_stem_bundle(bundle_directory)
    manifest["kind"] = "something_else"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="not a stem manifest"):
        load_stem_bundle(bundle_directory)


def test_oracle_estimates_score_perfectly_and_mixture_scores_near_zero_sir():
    bundle = _two_bird_bundle(seed=4)
    channel = 0
    oracle = {sid: bundle.source_stem("node-a", sid)[channel] for sid in bundle.node_source_ids("node-a")}
    oracle_report = evaluate_source_estimates(bundle, "node-a", oracle, "two_birds", "oracle", channel)
    assert all(r.si_sdr_db == math.inf and r.sir_db > 100.0 for r in oracle_report.results)

    mixture = bundle.mixture_from_stems("node-a")[channel]
    passthrough = {sid: mixture for sid in bundle.node_source_ids("node-a")}
    report = evaluate_source_estimates(bundle, "node-a", passthrough, "two_birds", "passthrough", channel)
    for result in report.results:
        assert result.residual_counted_as_interference
        assert result.sir_db == pytest.approx(0.0, abs=0.5)  # equal-power interferer, residual 20 dB down
        assert result.sar_db > 100.0  # the mixture lies entirely inside the reference subspace


def test_excluding_residual_moves_ambient_from_interference_to_artifact():
    bundle = _two_bird_bundle(seed=5, residual_scale=0.03)
    target = bundle.source_stem("node-a", "robin-1")[0]
    residual = bundle.residual_stem("node-a")[0]
    estimates = {"robin-1": target + residual}
    counted = evaluate_source_estimates(bundle, "node-a", estimates, "s", "x").results[0]
    excluded = evaluate_source_estimates(
        bundle, "node-a", estimates, "s", "x", count_residual_as_interference=False
    ).results[0]
    assert counted.sar_db > 100.0 and excluded.sir_db > 30.0
    assert excluded.sar_db == pytest.approx(counted.sir_db, abs=0.2)


def test_silent_stem_becomes_labelled_nan_row():
    bundle = build_synthetic_stem_bundle(
        SAMPLE_RATE_HZ,
        {"node-a": {"quiet": np.zeros(SIGNAL_SAMPLES), "loud": np.ones(SIGNAL_SAMPLES)}},
    )
    report = evaluate_source_estimates(
        bundle, "node-a", {"quiet": np.ones(SIGNAL_SAMPLES), "loud": np.ones(SIGNAL_SAMPLES)}, "s", "x"
    )
    quiet, loud = report.results
    assert quiet.undefined_reason == "silent_target_reference" and math.isnan(quiet.sdr_db)
    assert loud.undefined_reason is None and loud.silent_interferers_excluded == 1
    assert not math.isnan(report.median_metric_db("sdr_db"))


def test_report_json_and_table_round_trip(tmp_path):
    bundle = _two_bird_bundle(seed=6)
    mixture = bundle.mixture_from_stems("node-a")[0]
    band = BandLimitConfig(2000.0, 8000.0)
    report = evaluate_source_estimates(
        bundle, "node-a", {"robin-1": mixture, "tanager-1": np.zeros(SIGNAL_SAMPLES)}, "two_birds", "passthrough",
        metric_config=SeparationMetricConfig(band_limit=band),
    )
    assert {r.band_label for r in report.results} == {band.label}
    assert report.results[1].undefined_reason == "silent_estimate"
    loaded = load_scene_report_json(report.write_json(tmp_path / "report.json"))
    assert loaded.results[0] == report.results[0]
    assert math.isnan(loaded.results[1].si_sdr_db)
    table = format_markdown_table([loaded])
    assert "| two_birds | passthrough | robin-1 |" in table and "silent_estimate" in table
    assert loaded.median_metric_db("sir_db", band.label) == pytest.approx(report.results[0].sir_db)


def test_estimates_for_unknown_sources_are_rejected():
    with pytest.raises(KeyError, match="without stems"):
        evaluate_source_estimates(_two_bird_bundle(), "node-a", {"owl": np.ones(SIGNAL_SAMPLES)}, "s", "x")
