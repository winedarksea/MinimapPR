//! Offline multi-source LCMV extractor: one separated stem per tracked source
//! plus a residual bed, from one multi-microphone capture.
//!
//! Passes:
//! 1. per-target noise covariance over target-silent frames (block-streamed STFT);
//! 2. per frame, LCMV with unit gain on the target and up to `max_nulls` nulls,
//!    floor-limited Wiener post-filter, WOLA synthesis;
//! 3. activity gate with raised-cosine fades;
//! 4. microphone-domain residual from the delivered stems.
//!
//! The block structure (which blocks are analysed, where post-filter smoothing
//! state is carried) matches the reference Python implementation in the
//! MinimapPR repository exactly, so stems agree with it to float rounding, not
//! merely statistically.

use num_complex::Complex64;

use super::activity_frames::{activity_gate_for_samples, frames_overlapping_sample_spans, SourceActivityFrames};
use super::extraction_types::{
    ObjectExtractionOutput, ObjectExtractionParameters, ObjectExtractionReport, ObjectExtractionRequest,
    StemExtractionReport,
};
use super::lcmv_weights::{lcmv_weights_for_constraints, plan_target_nulls, NullPlanningInput, TargetNullPlan};
use super::mic_domain_residual::{microphone_domain_residual, StemReprojection};
use super::noise_covariance::{
    resolve_noise_covariance, NoiseCovarianceAccumulator, NoiseCovarianceEstimate, NoiseCovarianceResolution,
};
use super::postfilter::{recursive_smoothing_coefficient, FloorLimitedWienerPostfilter};
use super::steering_vectors::ArraySteeringGeometry;
use super::stft_wola::{StftFrameGrid, WolaProcessor};
use super::ObjectRenderError;

struct TargetState {
    activity: SourceActivityFrames,
    output_frames: Vec<bool>,
    covariance: NoiseCovarianceEstimate,
    null_plan: TargetNullPlan,
    postfilter: FloorLimitedWienerPostfilter,
}

/// Python's `round()` (ties to even) of a millisecond span in samples.
fn milliseconds_to_samples(milliseconds: f64, sample_rate_hz: f64) -> i64 {
    (milliseconds * sample_rate_hz / 1000.0).round_ties_even() as i64
}

fn validate_request(request: &ObjectExtractionRequest, frame_count: usize) -> Result<(), ObjectRenderError> {
    let parameters = &request.parameters;
    if request.sample_rate_hz == 0 || parameters.frames_per_block == 0 {
        return Err(ObjectRenderError::InvalidInput("sample_rate_hz and frames_per_block must be > 0".into()));
    }
    if request.microphone_signals.len() != request.microphone_positions_node_local_m.len() {
        return Err(ObjectRenderError::InvalidInput(format!(
            "microphone_signals has {} channels but {} capsule positions were given",
            request.microphone_signals.len(),
            request.microphone_positions_node_local_m.len()
        )));
    }
    let sample_count = request.microphone_signals.first().map_or(0, Vec::len);
    if request.microphone_signals.iter().any(|channel| channel.len() != sample_count) {
        return Err(ObjectRenderError::InvalidInput("microphone channels differ in length".into()));
    }
    let mut source_ids: Vec<&str> = request.sources.iter().map(|source| source.source_id.as_str()).collect();
    source_ids.sort_unstable();
    if source_ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(ObjectRenderError::InvalidInput(format!("duplicate source ids: {source_ids:?}")));
    }
    for source in &request.sources {
        if source.positions_per_frame.len() != frame_count {
            return Err(ObjectRenderError::InvalidInput(format!(
                "source {:?} has {} per-frame positions, grid has {frame_count} frames",
                source.source_id,
                source.positions_per_frame.len()
            )));
        }
    }
    Ok(())
}

pub fn extract_objects(request: &ObjectExtractionRequest) -> Result<ObjectExtractionOutput, ObjectRenderError> {
    let parameters = &request.parameters;
    let sample_rate_hz = request.sample_rate_hz as f64;
    let sample_count = request.microphone_signals.first().map_or(0, Vec::len);
    let grid = StftFrameGrid::new(parameters.stft_size, parameters.stft_hop, sample_count)?;
    validate_request(request, grid.frame_count())?;
    let processor = WolaProcessor::new(grid)?;
    let geometry = ArraySteeringGeometry::new(
        &request.microphone_positions_node_local_m,
        grid.bin_frequencies_hz(sample_rate_hz),
        parameters.speed_of_sound_mps,
    )?;
    let fade_samples = milliseconds_to_samples(parameters.activity_fade_ms, sample_rate_hz);
    let guard_samples = milliseconds_to_samples(parameters.target_activity_guard_ms, sample_rate_hz);
    let mut targets = prepare_targets(request, &processor, &geometry, fade_samples, guard_samples)?;
    let mut stem_buffers = vec![vec![0.0f32; sample_count]; targets.len()];
    filter_pass(request, &processor, &geometry, &mut targets, &mut stem_buffers)?;
    for (target, buffer) in targets.iter().zip(stem_buffers.iter_mut()) {
        let gate = activity_gate_for_samples(&target.activity.sample_spans, 0, sample_count, fade_samples);
        buffer.iter_mut().zip(&gate).for_each(|(sample, gain)| *sample *= *gain as f32);
    }
    let reprojections: Vec<StemReprojection<'_>> = stem_buffers
        .iter()
        .zip(&request.sources)
        .map(|(samples, source)| StemReprojection { samples, source_positions_per_frame: &source.positions_per_frame })
        .collect();
    let residual = microphone_domain_residual(
        &request.microphone_signals,
        &reprojections,
        &processor,
        &geometry,
        parameters.frames_per_block,
    )?;
    let report = ObjectExtractionReport {
        sample_rate_hz: request.sample_rate_hz,
        stft_size: grid.stft_size,
        stft_hop: grid.stft_hop,
        frame_count: grid.frame_count(),
        bin_count: grid.bin_count(),
        stems: targets
            .iter()
            .zip(&request.sources)
            .map(|(target, source)| stem_report(target, &source.source_id, grid.frame_count()))
            .collect(),
    };
    Ok(ObjectExtractionOutput { stems: stem_buffers, residual_microphone_signals: residual, report })
}

fn prepare_targets(
    request: &ObjectExtractionRequest,
    processor: &WolaProcessor,
    geometry: &ArraySteeringGeometry,
    fade_samples: i64,
    guard_samples: i64,
) -> Result<Vec<TargetState>, ObjectRenderError> {
    let parameters = &request.parameters;
    let grid = processor.grid;
    let activities: Vec<SourceActivityFrames> = request
        .sources
        .iter()
        .map(|source| SourceActivityFrames::new(&grid, &source.sample_spans, guard_samples))
        .collect();
    let output_frames: Vec<Vec<bool>> = activities
        .iter()
        .map(|activity| {
            let widened: Vec<[i64; 2]> =
                activity.sample_spans.iter().map(|&[start, end]| [start - fade_samples, end + fade_samples]).collect();
            frames_overlapping_sample_spans(&grid, &widened)
        })
        .collect();
    let mut accumulators: Vec<NoiseCovarianceAccumulator> =
        activities.iter().map(|_| NoiseCovarianceAccumulator::new(grid.bin_count(), geometry.channel_count())).collect();
    if !activities.is_empty() {
        for (first_frame, block_frame_count) in grid.frame_blocks(parameters.frames_per_block) {
            let spectra = processor.analyse_frame_block(&request.microphone_signals, first_frame, block_frame_count);
            for (accumulator, activity) in accumulators.iter_mut().zip(&activities) {
                accumulator.add_frames(&spectra, block_frame_count, |offset| {
                    activity.silent_for_covariance(first_frame + offset)
                });
            }
        }
    }
    let active_matrix: Vec<Vec<bool>> = activities.iter().map(|activity| activity.active.clone()).collect();
    let positions: Vec<Vec<[f64; 3]>> = request.sources.iter().map(|source| source.positions_per_frame.clone()).collect();
    let source_ids: Vec<String> = request.sources.iter().map(|source| source.source_id.clone()).collect();
    let smoothing = recursive_smoothing_coefficient(
        parameters.postfilter_power_smoothing_ms,
        grid.stft_hop,
        request.sample_rate_hz as f64,
    );
    let resolution = NoiseCovarianceResolution {
        channel_count: geometry.channel_count(),
        bin_count: grid.bin_count(),
        min_target_silent_frames: parameters.min_target_silent_frames,
        diagonal_loading_trace_relative: parameters.diagonal_loading_trace_relative,
        leak_robust_enabled: parameters.leak_robust_enabled,
    };
    let mut targets = Vec::with_capacity(activities.len());
    for (index, (activity, accumulator)) in activities.into_iter().zip(&accumulators).enumerate() {
        let covariance = resolve_noise_covariance(accumulator, &resolution)?;
        let null_plan = plan_target_nulls(&NullPlanningInput {
            target_index: index,
            source_ids: &source_ids,
            active_frames: &active_matrix,
            output_frames: &output_frames[index],
            positions_per_frame: &positions,
            max_nulls: parameters.max_nulls,
            min_null_angular_separation_deg: parameters.min_null_angular_separation_deg,
        });
        let postfilter = FloorLimitedWienerPostfilter::new(
            covariance.covariance.clone(),
            geometry.channel_count(),
            parameters.postfilter_floor_db,
            smoothing,
        )?;
        targets.push(TargetState { activity, output_frames: output_frames[index].clone(), covariance, null_plan, postfilter });
    }
    Ok(targets)
}

fn filter_pass(
    request: &ObjectExtractionRequest,
    processor: &WolaProcessor,
    geometry: &ArraySteeringGeometry,
    targets: &mut [TargetState],
    stem_buffers: &mut [Vec<f32>],
) -> Result<(), ObjectRenderError> {
    let parameters: &ObjectExtractionParameters = &request.parameters;
    let grid = processor.grid;
    let bins = grid.bin_count();
    let channels = geometry.channel_count();
    let null_enabled_bins: Vec<bool> =
        geometry.frequencies_hz.iter().map(|&frequency| frequency >= parameters.explicit_null_min_frequency_hz).collect();
    for (first_frame, block_frame_count) in grid.frame_blocks(parameters.frames_per_block) {
        let block = first_frame..first_frame + block_frame_count;
        if !targets.iter().any(|target| target.output_frames[block.clone()].iter().any(|&value| value)) {
            continue;
        }
        let spectra = processor.analyse_frame_block(&request.microphone_signals, first_frame, block_frame_count);
        for (slot, target) in targets.iter_mut().enumerate() {
            let output_mask = &target.output_frames[block.clone()];
            if !output_mask.iter().any(|&value| value) {
                continue;
            }
            let weights = block_weights(request, slot, target, first_frame, output_mask, geometry, &null_enabled_bins)?;
            let mut beamformed = vec![Complex64::new(0.0, 0.0); block_frame_count * bins];
            for frame_offset in 0..block_frame_count {
                for bin in 0..bins {
                    let cell = frame_offset * bins + bin;
                    beamformed[cell] = (0..channels)
                        .map(|channel| {
                            weights[cell * channels + channel].conj()
                                * spectra[(channel * block_frame_count + frame_offset) * bins + bin]
                        })
                        .sum();
                }
            }
            let gains = target.postfilter.gains(&beamformed, &weights, bins, &target.activity.active[block.clone()]);
            for frame_offset in 0..block_frame_count {
                let keep = output_mask[frame_offset];
                for bin in 0..bins {
                    let cell = frame_offset * bins + bin;
                    beamformed[cell] = if keep { beamformed[cell] * gains[cell] } else { Complex64::new(0.0, 0.0) };
                }
            }
            processor.overlap_add_frame_block(&beamformed, 1, first_frame, &mut [stem_buffers[slot].as_mut_slice()], false);
        }
    }
    Ok(())
}

/// Weights (frames x bins x M) for one block; zero outside `output_mask`.
/// Consecutive frames with an identical constraint set (static sources) reuse one solve.
fn block_weights(
    request: &ObjectExtractionRequest,
    target_index: usize,
    target: &TargetState,
    first_frame: usize,
    output_mask: &[bool],
    geometry: &ArraySteeringGeometry,
    null_enabled_bins: &[bool],
) -> Result<Vec<Complex64>, ObjectRenderError> {
    let channels = geometry.channel_count();
    let frame_weight_count = geometry.bin_count() * channels;
    let mut weights = vec![Complex64::new(0.0, 0.0); output_mask.len() * frame_weight_count];
    let mut previous: Option<(Vec<[f64; 3]>, usize)> = None;
    for (frame_offset, &in_output) in output_mask.iter().enumerate() {
        if !in_output {
            continue;
        }
        let frame = first_frame + frame_offset;
        let mut constraint_positions = vec![request.sources[target_index].positions_per_frame[frame]];
        for (column, &interferer) in target.null_plan.ranked_interferer_indices.iter().enumerate() {
            if target.null_plan.is_nulled(frame, column) {
                constraint_positions.push(request.sources[interferer].positions_per_frame[frame]);
            }
        }
        if let Some((previous_positions, previous_offset)) = &previous {
            if *previous_positions == constraint_positions {
                let (head, tail) = weights.split_at_mut(frame_offset * frame_weight_count);
                tail[..frame_weight_count]
                    .copy_from_slice(&head[previous_offset * frame_weight_count..][..frame_weight_count]);
                continue;
            }
        }
        let steering: Vec<Vec<Complex64>> =
            constraint_positions.iter().map(|&position| geometry.steering(position)).collect::<Result<_, _>>()?;
        let steering_slices: Vec<&[Complex64]> = steering.iter().map(Vec::as_slice).collect();
        let frame_weights = lcmv_weights_for_constraints(
            &target.covariance.loaded_inverse,
            &steering_slices,
            null_enabled_bins,
            channels,
        )?;
        weights[frame_offset * frame_weight_count..][..frame_weight_count].copy_from_slice(&frame_weights);
        previous = Some((constraint_positions, frame_offset));
    }
    Ok(weights)
}

fn stem_report(target: &TargetState, source_id: &str, frame_count: usize) -> StemExtractionReport {
    StemExtractionReport {
        source_id: source_id.to_string(),
        covariance_tier: target.covariance.tier,
        target_silent_frame_count: target.covariance.target_silent_frame_count,
        target_active_frame_count: target.activity.active.iter().filter(|&&value| value).count(),
        diagonal_loading_trace_relative: target.covariance.diagonal_loading_trace_relative,
        zero_energy_bin_count: target.covariance.zero_energy_bin_count,
        nulled_source_indices: target.null_plan.nulled_source_indices(frame_count),
        dropped_nulls: target.null_plan.dropped_nulls.clone(),
        postfilter_disabled_reason: target.postfilter.disabled_reason(),
        postfilter_floor_gain: target.postfilter.floor_gain,
        postfilter_floor_limited_cell_count: target.postfilter.floor_limited_cell_count,
        postfilter_evaluated_cell_count: target.postfilter.evaluated_cell_count,
    }
}
