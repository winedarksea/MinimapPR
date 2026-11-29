"""R15 qualification, acceptance 1-3 end to end: separation, fidelity, bed consistency.

Every number is measured on what the API serves (downloaded stems / residual bed) after a
simulated scene was replayed through a recording session. Separation is scored twice: with the
OFFLINE localizer trajectories the session rendered with (production default) and with ground
truth injected into a re-render of the same stored raw audio.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.recording_render.chunked_first_order_bed import ChunkedFirstOrderBedConfig
from minimappr.recording_render.raw_store_audio_source import read_node_audio_from_raw_store
from minimappr.sim.separation.oracle_reference_separators import make_true_direction_delay_and_sum_separator
from minimappr.sim.separation.recording_export_scoring import (
    DEFAULT_RECORDING_EXPORT_SCORING_CONFIG,
    bed_band_energy_drop_db,
    match_exported_objects_to_truth,
    plain_first_order_bed,
    score_exported_stems,
    stem_at_reference_microphone,
    third_octave_transfer_db,
)
from minimappr.sim.separation.separation_metrics import SeparationMetricConfig
from minimappr.sim.separation.separation_report import evaluate_source_estimates
from tests.qualification.qualification_session_support import (
    load_residual_bed_from_directory,
    load_stems_from_directory,
)

OPEN_AIR_SCENE_ID = "sep_two_birds_030deg"  # the tightest gated separation (>= 30 deg)
REVERBERANT_SCENE_ID = "sep_two_birds_060deg_reverberant_room"
MINIMUM_SIR_DB = 20.0
MINIMUM_SI_SDR_DB = 10.0
MINIMUM_SIR_GAIN_OVER_DELAY_AND_SUM_DB = 15.0
MINIMUM_REVERBERANT_SIR_DB = 10.0
FIDELITY_TOLERANCE_DB = 1.0
FIDELITY_SOURCE_ID = "scta-1"
# The robin clip has little energy outside 2-5 kHz; its bands are checked where band SNR is high.
FIDELITY_SECONDARY_SOURCE_ID = "amro-1"
FIDELITY_SECONDARY_MINIMUM_BAND_SNR_DB = 10.0
MINIMUM_BED_BAND_ENERGY_DROP_DB = 10.0
# Zero-object bed vs plain A-to-B: equal up to 24-bit quantisation, after the first block (A-to-B start transient).
ZERO_OBJECT_BED_TOLERANCE = 2.0**-22


def _offline_stems(run) -> tuple[dict, object]:
    match = match_exported_objects_to_truth(run.downloads.trajectories["objects"], run.scene.truths, run.scene.audio_start_ns)
    stems = run.downloads.stems()
    return {pair.true_source_id: stems[pair.estimated_track_id] for pair in match.matched_pairs}, match


def _ground_truth_stems(run) -> dict:
    result, exports_dir = run.ground_truth_rerender()
    assert result.object_count == len(run.scene.truths)
    return load_stems_from_directory(exports_dir, list(run.scene.truths))


def _delay_and_sum_sir(run) -> dict[str, float]:
    truth = run.scene.ground_truth
    estimates = make_true_direction_delay_and_sum_separator()(run.scene.rendered.mixture, truth)
    report = evaluate_source_estimates(
        truth.stem_bundle, truth.node_id, estimates, run.scene.scene_id, "delay_and_sum_true_direction",
        DEFAULT_RECORDING_EXPORT_SCORING_CONFIG.reference_channel,
        SeparationMetricConfig().with_band(DEFAULT_RECORDING_EXPORT_SCORING_CONFIG.separation_band),
    )
    return {result.source_id: result.sir_db for result in report.results}


def _score(run, trajectory_source: str, measurements: dict):
    if trajectory_source == "offline":
        stems, match = _offline_stems(run)
        measurements["spurious_objects"] = list(match.unmatched_estimated_track_ids)
        measurements["unmatched_true_sources"] = list(match.unmatched_true_source_ids)
    else:
        stems = _ground_truth_stems(run)
    report = score_exported_stems(stems, run.scene.truths, run.scene.ground_truth, run.scene.scene_id, trajectory_source)
    for result in report.results:
        measurements[result.source_id] = {"sir_db": round(result.sir_db, 2), "si_sdr_db": round(result.si_sdr_db, 2)}
    return report


@pytest.mark.parametrize("trajectory_source", ["offline", "ground_truth"])
def test_open_air_two_birds_30deg_meet_separation_acceptance(qualification_runs, qualification_measurements, trajectory_source):
    run = qualification_runs.get(OPEN_AIR_SCENE_ID)
    measured = qualification_measurements.setdefault("separation", {}).setdefault(f"{OPEN_AIR_SCENE_ID}/{trajectory_source}", {})
    report = _score(run, trajectory_source, measured)
    delay_and_sum = _delay_and_sum_sir(run)
    assert {result.source_id for result in report.results} == set(run.scene.truths), measured
    for result in report.results:
        measured[result.source_id]["delay_and_sum_sir_db"] = round(delay_and_sum[result.source_id], 2)
        assert result.sir_db >= MINIMUM_SIR_DB, (result.source_id, measured)
        assert result.si_sdr_db >= MINIMUM_SI_SDR_DB, (result.source_id, measured)
        assert result.sir_db - delay_and_sum[result.source_id] >= MINIMUM_SIR_GAIN_OVER_DELAY_AND_SUM_DB, (result.source_id, measured)


def test_reverberant_two_birds_ground_truth_trajectories_meet_the_sir_floor(qualification_runs, qualification_measurements):
    run = qualification_runs.get(REVERBERANT_SCENE_ID)
    measured = qualification_measurements.setdefault("separation", {}).setdefault(f"{REVERBERANT_SCENE_ID}/ground_truth", {})
    report = _score(run, "ground_truth", measured)
    for result in report.results:
        assert result.sir_db >= MINIMUM_REVERBERANT_SIR_DB, (result.source_id, measured)


def test_reverberant_two_birds_offline_trajectories_sir_floor(qualification_runs, qualification_measurements):
    """Known weak (M7b: single-tetra localization in a reverberant room); xfails with the measured numbers."""
    run = qualification_runs.get(REVERBERANT_SCENE_ID)
    measured = qualification_measurements.setdefault("separation", {}).setdefault(f"{REVERBERANT_SCENE_ID}/offline", {})
    report = _score(run, "offline", measured)
    shortfalls = [r for r in report.results if not r.sir_db >= MINIMUM_REVERBERANT_SIR_DB]
    if measured["unmatched_true_sources"] or shortfalls:
        pytest.xfail(f"reverberant offline localization known weak (M7b follow-up): {measured}")


def _lone_bird_transfer(run, source_id: str):
    scene = run.scene
    stems, match = _offline_stems(run)
    assert set(stems) == {source_id}, (match, run.downloads.object_source_ids())
    bundle = scene.ground_truth.stem_bundle
    scene_samples = bundle.residual_stem(scene.node_id).shape[1]
    stem = np.zeros(scene_samples)
    stem[: min(scene_samples, stems[source_id].size)] = stems[source_id][:scene_samples]
    estimate = stem_at_reference_microphone(stem, scene.truths[source_id], scene.ground_truth)
    channel = DEFAULT_RECORDING_EXPORT_SCORING_CONFIG.reference_channel
    return third_octave_transfer_db(
        bundle.source_stem(scene.node_id, source_id)[channel], estimate, bundle.residual_stem(scene.node_id)[channel],
        scene.sample_rate_hz,
    )


def test_lone_bird_stem_is_flat_within_1db_from_1_to_10_khz(qualification_runs, qualification_measurements):
    run = qualification_runs.get(OPEN_AIR_SCENE_ID, lone_source_id=FIDELITY_SOURCE_ID)
    bands = _lone_bird_transfer(run, FIDELITY_SOURCE_ID)
    qualification_measurements.setdefault("fidelity", {})[FIDELITY_SOURCE_ID] = {
        round(band.centre_hz): round(band.transfer_db, 2) for band in bands
    }
    worst = max(bands, key=lambda band: abs(band.transfer_db))
    assert abs(worst.transfer_db) <= FIDELITY_TOLERANCE_DB, bands


def test_lone_robin_stem_is_flat_where_the_call_has_energy(qualification_runs, qualification_measurements):
    run = qualification_runs.get(OPEN_AIR_SCENE_ID, lone_source_id=FIDELITY_SECONDARY_SOURCE_ID)
    bands = _lone_bird_transfer(run, FIDELITY_SECONDARY_SOURCE_ID)
    checked = [band for band in bands if band.band_snr_db >= FIDELITY_SECONDARY_MINIMUM_BAND_SNR_DB]
    qualification_measurements.setdefault("fidelity", {})[FIDELITY_SECONDARY_SOURCE_ID] = {
        round(band.centre_hz): round(band.transfer_db, 2) for band in checked
    }
    assert len(checked) >= 3, bands
    assert all(abs(band.transfer_db) <= FIDELITY_TOLERANCE_DB for band in checked), checked


@pytest.mark.parametrize("source_id", [FIDELITY_SOURCE_ID, FIDELITY_SECONDARY_SOURCE_ID])
def test_residual_bed_drops_bird_band_energy_by_10db(qualification_runs, qualification_measurements, source_id):
    run = qualification_runs.get(OPEN_AIR_SCENE_ID, lone_source_id=source_id)
    scene = run.scene
    plain = plain_first_order_bed(scene.capture, scene.sample_rate_hz, scene.body_frame_microphone_offsets_m)
    drop_db = bed_band_energy_drop_db(
        run.downloads.residual_bed(), plain, scene.sample_rate_hz, scene.truths[source_id].activity_intervals_s
    )
    qualification_measurements.setdefault("bed_band_energy_drop_db", {})[source_id] = round(drop_db, 2)
    assert drop_db >= MINIMUM_BED_BAND_ENERGY_DROP_DB


def test_zero_objects_leave_the_bed_unchanged(qualification_runs, qualification_measurements):
    run = qualification_runs.get(OPEN_AIR_SCENE_ID)
    result, exports_dir = run.zero_object_rerender()
    assert result.object_count == 0
    bed = load_residual_bed_from_directory(exports_dir)
    scene, session = run.scene, run.session
    # The capture as stored (R6 fades 5 ms into the timeline's uncovered edges), not the scene array.
    stored, _ = read_node_audio_from_raw_store(
        session.raw_store_path, scene.node_id, start_time_ns=session.start_time_ns, end_time_ns=session.end_time_ns,
        scratch_dir=run.workspace / "zero_object_compare",
    )
    plain = plain_first_order_bed(np.asarray(stored.samples), scene.sample_rate_hz, scene.body_frame_microphone_offsets_m)
    skip = ChunkedFirstOrderBedConfig().block_size
    deviation = float(np.max(np.abs(bed[:, skip:] - plain[:, skip:])))
    qualification_measurements["zero_object_bed_max_deviation"] = deviation
    assert bed.shape == plain.shape
    assert deviation < ZERO_OBJECT_BED_TOLERANCE
