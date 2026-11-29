//! Rust <-> Python parity of the object extractor against the goldens in
//! `tests/fixtures/object_render_parity/` (run with `--nocapture` to see the
//! measured errors).

use num_complex::Complex64;

use super::activity_frames::{activity_gate_for_samples, frames_overlapping_sample_spans};
use super::extraction_types::{ExtractionSource, ObjectExtractionReport, ObjectExtractionRequest};
use super::lcmv_weights::{lcmv_weights_for_constraints, plan_target_nulls, DroppedNull, NullPlanningInput};
use super::multi_source_extractor::extract_objects;
use super::noise_covariance::apply_trace_relative_loading;
use super::parity_fixture_loading::*;
use super::postfilter::FloorLimitedWienerPostfilter;
use super::steering_vectors::ArraySteeringGeometry;
use super::stft_wola::{StftFrameGrid, WolaProcessor};
use super::complex_linear_algebra::invert_complex_matrix;

/// Per-bin math must agree with NumPy to this relative error (f64 throughout).
const PER_BIN_RELATIVE_TOLERANCE: f64 = 1e-5;
/// WOLA outputs are float32 in both implementations.
const FLOAT32_SIGNAL_RELATIVE_TOLERANCE: f64 = 1e-5;
/// Full-extractor stems/residual: error energy relative to the Python stem.
const STEM_ERROR_TOLERANCE_DB: f64 = -60.0;
/// Report floats (median separation, loading) relative tolerance.
const REPORT_FLOAT_RELATIVE_TOLERANCE: f64 = 1e-9;

fn per_bin() -> serde_json::Value {
    load_json("per_bin_goldens.json")
}

#[test]
fn steering_vectors_match_python() {
    let golden = &per_bin()["steering"];
    let geometry = ArraySteeringGeometry::new(
        &points3(&real_array(&golden["centred_microphone_positions_m"])),
        real_array(&golden["frequencies_hz"]),
        golden["speed_of_sound_mps"].as_f64().unwrap(),
    )
    .unwrap();
    let actual: Vec<Complex64> = points3(&real_array(&golden["source_positions_m"]))
        .into_iter()
        .flat_map(|position| geometry.steering(position).unwrap())
        .collect();
    let error = max_relative_error_complex(&actual, &complex_array(&golden["steering"]));
    eprintln!("parity steering max relative error {error:.3e}");
    assert!(error < PER_BIN_RELATIVE_TOLERANCE);
}

#[test]
fn trace_relative_loading_inverse_and_lcmv_weights_match_python() {
    let golden = &per_bin()["covariance_and_weights"];
    let covariance = complex_array(&golden["covariance"]);
    let loaded = apply_trace_relative_loading(&covariance, 4, golden["loading"].as_f64().unwrap());
    let loaded_error = max_relative_error_complex(&loaded, &complex_array(&golden["loaded"]));
    let inverse: Vec<Complex64> = loaded.chunks(16).flat_map(|matrix| invert_complex_matrix(matrix, 4).unwrap()).collect();
    let inverse_error = max_relative_error_complex(&inverse, &complex_array(&golden["loaded_inverse"]));
    // constraint_steering is (F, M, K) row-major; split into per-constraint (F, M).
    let steering_shape = shape(&golden["constraint_steering"]);
    let (bins, channels, constraints) = (steering_shape[0], steering_shape[1], steering_shape[2]);
    let flat = complex_array(&golden["constraint_steering"]);
    let per_constraint: Vec<Vec<Complex64>> = (0..constraints)
        .map(|k| (0..bins * channels).map(|cell| flat[cell * constraints + k]).collect())
        .collect();
    let slices: Vec<&[Complex64]> = per_constraint.iter().map(Vec::as_slice).collect();
    let null_enabled = bools(&golden["null_enabled_bins"]);
    let with_nulls = lcmv_weights_for_constraints(&inverse, &slices, &null_enabled, channels).unwrap();
    let mvdr = lcmv_weights_for_constraints(&inverse, &slices[..1], &null_enabled, channels).unwrap();
    let nulls_error = max_relative_error_complex(&with_nulls, &complex_array(&golden["weights_with_nulls"]));
    let mvdr_error = max_relative_error_complex(&mvdr, &complex_array(&golden["weights_mvdr"]));
    eprintln!(
        "parity loading {loaded_error:.3e} inverse {inverse_error:.3e} lcmv(nulls) {nulls_error:.3e} mvdr {mvdr_error:.3e}"
    );
    for error in [loaded_error, inverse_error, nulls_error, mvdr_error] {
        assert!(error < PER_BIN_RELATIVE_TOLERANCE);
    }
}

#[test]
fn wiener_postfilter_gains_and_state_carry_match_python() {
    let golden = &per_bin()["postfilter"];
    let beamformed_shape = shape(&golden["beamformed"]);
    let bins = beamformed_shape[1];
    let channels = shape(&golden["weights"])[2];
    let beamformed = complex_array(&golden["beamformed"]);
    let weights = complex_array(&golden["weights"]);
    let counted = bools(&golden["counted_frames"]);
    let split = golden["split_frame"].as_u64().unwrap() as usize;
    let mut postfilter = FloorLimitedWienerPostfilter::new(
        Some(complex_array(&golden["noise_covariance"])),
        channels,
        golden["floor_db"].as_f64().unwrap(),
        golden["smoothing_coefficient"].as_f64().unwrap(),
    )
    .unwrap();
    let mut gains = postfilter.gains(&beamformed[..split * bins], &weights[..split * bins * channels], bins, &counted[..split]);
    gains.extend(postfilter.gains(&beamformed[split * bins..], &weights[split * bins * channels..], bins, &counted[split..]));
    let error = max_relative_error_real(&gains, &real_array(&golden["gains"]));
    eprintln!("parity post-filter gains max relative error {error:.3e}");
    assert!(error < PER_BIN_RELATIVE_TOLERANCE);
    assert_eq!(postfilter.floor_limited_cell_count as u64, golden["floor_limited_cell_count"].as_u64().unwrap());
    assert_eq!(postfilter.evaluated_cell_count as u64, golden["evaluated_cell_count"].as_u64().unwrap());
}

#[test]
fn wola_analysis_and_synthesis_match_python() {
    let golden = &per_bin()["wola"];
    let signals_flat = real_array(&golden["signals"]);
    let channels = shape(&golden["signals"])[0];
    let signals: Vec<Vec<f32>> =
        signals_flat.chunks_exact(signals_flat.len() / channels).map(|row| row.iter().map(|&v| v as f32).collect()).collect();
    let grid = StftFrameGrid::new(
        golden["stft_size"].as_u64().unwrap() as usize,
        golden["stft_hop"].as_u64().unwrap() as usize,
        signals[0].len(),
    )
    .unwrap();
    let processor = WolaProcessor::new(grid).unwrap();
    let analysed = processor.analyse_frame_block(
        &signals,
        golden["analysis_first_frame"].as_u64().unwrap() as usize,
        golden["analysis_frame_count"].as_u64().unwrap() as usize,
    );
    let analysis_error = max_relative_error_complex(&analysed, &complex_array(&golden["analysed"]));
    let bin_gains = complex_array(&golden["synthesis_bin_gains"]);
    let mut output = vec![vec![0.0f32; grid.sample_count]; channels];
    for (first, count) in grid.frame_blocks(golden["synthesis_frames_per_block"].as_u64().unwrap() as usize) {
        let mut spectra = processor.analyse_frame_block(&signals, first, count);
        spectra.iter_mut().enumerate().for_each(|(cell, value)| *value *= bin_gains[cell % grid.bin_count()]);
        let mut outputs: Vec<&mut [f32]> = output.iter_mut().map(Vec::as_mut_slice).collect();
        processor.overlap_add_frame_block(&spectra, channels, first, &mut outputs, false);
    }
    let synthesised: Vec<f64> = output.concat().into_iter().map(f64::from).collect();
    let synthesis_error = max_relative_error_real(&synthesised, &real_array(&golden["synthesised"]));
    eprintln!("parity WOLA analysis {analysis_error:.3e} synthesis {synthesis_error:.3e}");
    assert!(analysis_error < PER_BIN_RELATIVE_TOLERANCE);
    assert!(synthesis_error < FLOAT32_SIGNAL_RELATIVE_TOLERANCE);
}

#[test]
fn activity_frames_and_gate_match_python() {
    let golden = &per_bin()["activity"];
    let grid = StftFrameGrid::new(
        golden["stft_size"].as_u64().unwrap() as usize,
        golden["stft_hop"].as_u64().unwrap() as usize,
        golden["sample_count"].as_u64().unwrap() as usize,
    )
    .unwrap();
    let spans: Vec<[i64; 2]> = serde_json::from_value(golden["sample_spans"].clone()).unwrap();
    assert_eq!(frames_overlapping_sample_spans(&grid, &spans), bools(&golden["frames"]));
    let gate = activity_gate_for_samples(&spans, 0, grid.sample_count, golden["gate_fade_samples"].as_i64().unwrap());
    assert!(max_relative_error_real(&gate, &real_array(&golden["gate"])) < PER_BIN_RELATIVE_TOLERANCE);
}

#[test]
fn null_plan_ranking_budget_and_drops_match_python() {
    let golden = &per_bin()["null_plan"];
    let source_ids: Vec<String> = serde_json::from_value(golden["source_ids"].clone()).unwrap();
    let active: Vec<Vec<bool>> = serde_json::from_value(golden["active_frames"].clone()).unwrap();
    let frames = active[0].len();
    let positions_flat = points3(&real_array(&golden["positions_per_frame"]));
    let positions: Vec<Vec<[f64; 3]>> = positions_flat.chunks_exact(frames).map(<[[f64; 3]]>::to_vec).collect();
    let plan = plan_target_nulls(&NullPlanningInput {
        target_index: 0,
        source_ids: &source_ids,
        active_frames: &active,
        output_frames: &bools(&golden["output_frames"]),
        positions_per_frame: &positions,
        max_nulls: golden["max_nulls"].as_u64().unwrap() as usize,
        min_null_angular_separation_deg: golden["min_null_angular_separation_deg"].as_f64().unwrap(),
    });
    let ranked: Vec<usize> = serde_json::from_value(golden["ranked_interferer_indices"].clone()).unwrap();
    let nulled: Vec<Vec<bool>> = serde_json::from_value(golden["nulled_frames"].clone()).unwrap();
    let expected_drops: Vec<DroppedNull> = serde_json::from_value(golden["dropped_nulls"].clone()).unwrap();
    assert_eq!(plan.ranked_interferer_indices, ranked);
    assert_eq!(plan.nulled_frames, nulled.concat());
    assert!(!expected_drops.is_empty(), "golden should exercise dropped nulls");
    assert_dropped_nulls_match(&plan.dropped_nulls, &expected_drops);
}

fn assert_dropped_nulls_match(actual: &[DroppedNull], expected: &[DroppedNull]) {
    assert_eq!(actual.len(), expected.len());
    for (first, second) in actual.iter().zip(expected) {
        assert_eq!((first.interferer_index, first.reason, first.affected_frame_count),
                   (second.interferer_index, second.reason, second.affected_frame_count));
        let relative = (first.angular_separation_deg - second.angular_separation_deg).abs() / second.angular_separation_deg.abs().max(1.0);
        assert!(relative < REPORT_FLOAT_RELATIVE_TOLERANCE);
    }
}

#[test]
fn two_source_scene_stems_residual_and_report_match_python() {
    let metadata = load_json("two_source_scene.json");
    let channel_count = metadata["channel_count"].as_u64().unwrap() as usize;
    let sources: Vec<ExtractionSource> = serde_json::from_value(metadata["sources"].clone()).unwrap();
    let request = ObjectExtractionRequest {
        sample_rate_hz: metadata["sample_rate_hz"].as_u64().unwrap() as u32,
        microphone_positions_node_local_m: serde_json::from_value(metadata["microphone_positions_m"].clone()).unwrap(),
        microphone_signals: load_float32_rows("two_source_scene_input.f32le", channel_count),
        sources,
        parameters: serde_json::from_value(metadata["parameters"].clone()).unwrap(),
    };
    let output = extract_objects(&request).unwrap();
    let expected_stems = load_float32_rows("two_source_scene_stems.f32le", request.sources.len());
    let expected_residual = load_float32_rows("two_source_scene_residual.f32le", channel_count);
    for (index, (actual, expected)) in output.stems.iter().zip(&expected_stems).enumerate() {
        let error_db = error_to_signal_db(actual, expected);
        eprintln!("parity stem {index} error-to-signal {error_db:.1} dB");
        assert!(error_db < STEM_ERROR_TOLERANCE_DB);
    }
    for (index, (actual, expected)) in output.residual_microphone_signals.iter().zip(&expected_residual).enumerate() {
        let error_db = error_to_signal_db(actual, expected);
        eprintln!("parity residual channel {index} error-to-signal {error_db:.1} dB");
        assert!(error_db < STEM_ERROR_TOLERANCE_DB);
    }
    let expected_report: ObjectExtractionReport = serde_json::from_value(metadata["expected_report"].clone()).unwrap();
    assert_reports_match(&output.report, &expected_report);
}

fn assert_reports_match(actual: &ObjectExtractionReport, expected: &ObjectExtractionReport) {
    assert_eq!(
        (actual.sample_rate_hz, actual.stft_size, actual.stft_hop, actual.frame_count, actual.bin_count),
        (expected.sample_rate_hz, expected.stft_size, expected.stft_hop, expected.frame_count, expected.bin_count)
    );
    assert_eq!(actual.stems.len(), expected.stems.len());
    for (first, second) in actual.stems.iter().zip(&expected.stems) {
        assert_eq!(first.source_id, second.source_id);
        assert_eq!(first.covariance_tier, second.covariance_tier);
        assert_eq!(first.target_silent_frame_count, second.target_silent_frame_count);
        assert_eq!(first.target_active_frame_count, second.target_active_frame_count);
        assert_eq!(first.zero_energy_bin_count, second.zero_energy_bin_count);
        assert_eq!(first.nulled_source_indices, second.nulled_source_indices);
        assert_eq!(first.postfilter_disabled_reason, second.postfilter_disabled_reason);
        assert_eq!(first.postfilter_evaluated_cell_count, second.postfilter_evaluated_cell_count);
        assert_eq!(first.postfilter_floor_limited_cell_count, second.postfilter_floor_limited_cell_count);
        assert!((first.diagonal_loading_trace_relative - second.diagonal_loading_trace_relative).abs() < REPORT_FLOAT_RELATIVE_TOLERANCE);
        assert!((first.postfilter_floor_gain - second.postfilter_floor_gain).abs() < REPORT_FLOAT_RELATIVE_TOLERANCE);
        assert_dropped_nulls_match(&first.dropped_nulls, &second.dropped_nulls);
    }
}
