//! Near-field SRP candidate: the grid scan, its refined seeds, and the
//! optional boundary escape.
//!
//! The scan (grid scores, seeds, refinement) does not depend on whether the
//! boundary escape is allowed, so a solve scans once and builds both the
//! plain and the escape candidate from the same [`NearFieldScan`].

use std::cmp::Ordering;

use super::srp_phat_geometry_cache::{SrpGridGeometry, SrpPhatGeometryCache};
use super::{
    add, centroid, is_boundary_clamped, is_well_inside_bounds, magnitude, normalize_or_zero,
    padded_bounds, position_covariance_and_observability, refine_reference_position, residual_rms,
    scale, sub, LocalizationCandidate, PairObservation, ReferenceMeasurement, SrpPhatConfig,
    EPSILON, RANGE_BOUNDARY, RANGE_REFINED,
};
use crate::gcc_phat::GccPhatCorrelation;

const REFINED_SRP_SEED_COUNT: usize = 8;

/// Everything a near-field candidate needs from the grid scan.
#[derive(Clone, Copy, Debug)]
pub(super) struct NearFieldScan {
    /// Grid seed whose refinement fit best.
    best_position_m: [f32; 3],
    refined_position_m: [f32; 3],
    residual_rms_seconds: f32,
    centroid_m: [f32; 3],
    boundary_clamped: bool,
    boundary_radius_m: f32,
    contrast_score: f32,
}

/// One pair's steering curve, with its lag origin and step read once
/// instead of per grid point. Samples exactly as the per-point lookup did
/// (same division, same bounds test), so scores stay bit-identical.
struct PairCurveSampler<'a> {
    first_lag_seconds: f32,
    lag_step_seconds: f32,
    last_position: f32,
    magnitudes: &'a [f32],
}

impl<'a> PairCurveSampler<'a> {
    /// `None` for a curve the lookup reads as zero everywhere.
    fn new(correlation: &'a GccPhatCorrelation) -> Option<Self> {
        if correlation.lags_seconds.len() < 2 || correlation.magnitudes.is_empty() {
            return None;
        }
        let lag_step_seconds = correlation.lags_seconds[1] - correlation.lags_seconds[0];
        if lag_step_seconds <= 0.0 {
            return None;
        }
        Some(Self {
            first_lag_seconds: correlation.lags_seconds[0],
            lag_step_seconds,
            last_position: correlation.magnitudes.len().saturating_sub(1) as f32,
            magnitudes: &correlation.magnitudes,
        })
    }

    #[inline]
    fn sample(&self, tau_seconds: f32) -> f32 {
        // Division, not a precomputed reciprocal: `x * (1 / s)` rounds
        // differently from `x / s` and would move grid scores off parity.
        let position = (tau_seconds - self.first_lag_seconds) / self.lag_step_seconds;
        if !(0.0..=self.last_position).contains(&position) {
            return 0.0;
        }
        let lower_index = position.floor() as usize;
        let upper_index = position.ceil() as usize;
        if lower_index == upper_index {
            return self.magnitudes[lower_index];
        }
        let fraction = position - lower_index as f32;
        let lower_value = self.magnitudes[lower_index];
        let upper_value = self.magnitudes[upper_index];
        lower_value + ((upper_value - lower_value) * fraction)
    }
}

/// Weighted SRP score of every grid point: sum over pairs (in pair order) of
/// the pair curve at the point's predicted delay.
fn grid_scores(
    geometry: &SrpGridGeometry,
    pair_observations: &[PairObservation],
    sound_speed_mps: f32,
) -> Vec<f32> {
    let sound_speed_mps = sound_speed_mps.max(1.0);
    let mut scores = vec![0.0_f32; geometry.grid.len()];
    for pair in pair_observations {
        let weight = pair.weight;
        let Some(sampler) = PairCurveSampler::new(&pair.correlation) else {
            // Kept (not skipped) so a non-unit weight's `w * 0.0` term is
            // added exactly as before.
            scores.iter_mut().for_each(|score| *score += weight * 0.0);
            continue;
        };
        let distances_a_m = geometry.distances_m(pair.ch_a);
        let distances_b_m = geometry.distances_m(pair.ch_b);
        for ((score, distance_a_m), distance_b_m) in
            scores.iter_mut().zip(distances_a_m).zip(distances_b_m)
        {
            let predicted_tau_s = (distance_a_m - distance_b_m) / sound_speed_mps;
            *score += weight * sampler.sample(predicted_tau_s);
        }
    }
    scores
}

/// Indices of the `count` highest scores, highest first, equal scores in
/// index order: the same selection and order as a stable descending sort,
/// in O(P) instead of O(P log P).
fn top_scoring_indices(scores: &[f32], count: usize) -> Vec<usize> {
    let mut ranked: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    if scores.iter().any(|score| score.is_nan()) {
        // NaN makes the comparator inconsistent; keep the original stable
        // sort so even a corrupted window ranks exactly as it always did.
        ranked.sort_by(|(_, left), (_, right)| right.partial_cmp(left).unwrap_or(Ordering::Equal));
        ranked.truncate(count.min(ranked.len()));
        return ranked.into_iter().map(|(index, _)| index).collect();
    }
    let descending_then_index = |left: &(usize, f32), right: &(usize, f32)| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(Ordering::Equal)
            .then(left.0.cmp(&right.0))
    };
    if count == 0 {
        return Vec::new();
    }
    if count < ranked.len() {
        ranked.select_nth_unstable_by(count - 1, descending_then_index);
        ranked.truncate(count);
    }
    ranked.sort_unstable_by(descending_then_index);
    ranked.into_iter().map(|(index, _)| index).collect()
}

/// Median of the grid scores by selection. Scores are sums starting at +0.0,
/// so they are never -0.0 and values that compare equal are bit-identical:
/// selection returns exactly the sorted median.
fn median_score(scores: &[f32]) -> f32 {
    if scores.is_empty() || scores.iter().any(|score| score.is_nan()) {
        return super::median(scores);
    }
    let mut ordered = scores.to_vec();
    let middle = ordered.len() / 2;
    let ascending = |left: &f32, right: &f32| left.partial_cmp(right).unwrap_or(Ordering::Equal);
    let (lower, middle_value, _) = ordered.select_nth_unstable_by(middle, ascending);
    let middle_value = *middle_value;
    if scores.len().is_multiple_of(2) {
        let lower_max = lower
            .iter()
            .copied()
            .max_by(ascending)
            .expect("an even, non-empty slice has a lower half");
        (lower_max + middle_value) * 0.5
    } else {
        middle_value
    }
}

/// Scan the (cached) grid, refine the best seeds and judge the boundary.
#[allow(clippy::too_many_arguments)]
pub(super) fn near_field_scan(
    geometry_cache: &mut SrpPhatGeometryCache,
    active_channels: &[usize],
    pair_observations: &[PairObservation],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sound_speed_mps: f32,
    config: SrpPhatConfig,
) -> Option<NearFieldScan> {
    let geometry = geometry_cache.geometry(active_channels, mic_positions_m, &config);
    if geometry.grid.is_empty() {
        return None;
    }
    let grid = &geometry.grid;
    let scores = grid_scores(geometry, pair_observations, sound_speed_mps);

    let (best_index, best_score) = scores
        .iter()
        .copied()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.partial_cmp(right).unwrap_or(Ordering::Equal))?;
    let centroid_m = centroid(active_channels, mic_positions_m);

    let mut best_position_m = grid[best_index];
    let mut refined_position_m = best_position_m;
    let mut residual_rms_seconds = f32::INFINITY;
    for candidate_index in top_scoring_indices(&scores, REFINED_SRP_SEED_COUNT) {
        let candidate_seed_m = grid[candidate_index];
        let candidate_position_m = refine_reference_position(
            candidate_seed_m,
            reference_channel,
            measurements,
            mic_positions_m,
            sound_speed_mps,
        );
        let candidate_residual_rms_seconds = residual_rms(
            candidate_position_m,
            reference_channel,
            measurements,
            mic_positions_m,
            sound_speed_mps,
        );
        if candidate_residual_rms_seconds < residual_rms_seconds {
            best_position_m = candidate_seed_m;
            refined_position_m = candidate_position_m;
            residual_rms_seconds = candidate_residual_rms_seconds;
        }
    }
    let (mins, maxs) = padded_bounds(
        active_channels,
        mic_positions_m,
        config.search_padding_m,
        config.search_height_above_mics_m,
    );
    let boundary_clamped =
        is_boundary_clamped(best_position_m, mins, maxs, config.grid_resolution_m)
            && !is_well_inside_bounds(refined_position_m, mins, maxs, config.grid_resolution_m);
    let boundary_radius_m =
        magnitude(sub(best_position_m, centroid_m)).max(config.grid_resolution_m.max(0.05));
    Some(NearFieldScan {
        best_position_m,
        refined_position_m,
        residual_rms_seconds,
        centroid_m,
        boundary_clamped,
        boundary_radius_m,
        contrast_score: ((best_score - median_score(&scores)) / (best_score.abs() + EPSILON))
            .clamp(0.0, 1.0),
    })
}

/// The candidate from `scan`; with `allow_boundary_escape`, a boundary-clamped
/// fit may move outward along its bearing to a better-fitting range.
#[allow(clippy::too_many_arguments)]
pub(super) fn near_field_candidate_from_scan(
    scan: NearFieldScan,
    allow_boundary_escape: bool,
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    config: SrpPhatConfig,
) -> LocalizationCandidate {
    let NearFieldScan {
        best_position_m,
        mut refined_position_m,
        mut residual_rms_seconds,
        centroid_m,
        boundary_clamped,
        boundary_radius_m,
        contrast_score,
    } = scan;
    let minimum_std_m = (config.grid_resolution_m * 0.5).max(0.05);
    let timing_resolution_seconds =
        1.0 / (sample_rate_hz.max(1) as f32 * config.interp_factor.max(1) as f32);

    if boundary_clamped && allow_boundary_escape {
        const BOUNDARY_ESCAPE_SEED_SCALES: [f32; 4] = [2.0, 4.0, 8.0, 16.0];
        const MIN_BOUNDARY_ESCAPE_RATIO_FOR_NEAR_UPGRADE: f32 = 4.0;
        let steering_direction = normalize_or_zero(sub(best_position_m, centroid_m));
        if magnitude(steering_direction) > EPSILON {
            for scale_factor in BOUNDARY_ESCAPE_SEED_SCALES {
                let seed_position_m = add(
                    centroid_m,
                    scale(steering_direction, boundary_radius_m * scale_factor),
                );
                let candidate_position_m = refine_reference_position(
                    seed_position_m,
                    reference_channel,
                    measurements,
                    mic_positions_m,
                    sound_speed_mps,
                );
                let candidate_residual_rms_seconds = residual_rms(
                    candidate_position_m,
                    reference_channel,
                    measurements,
                    mic_positions_m,
                    sound_speed_mps,
                );
                let candidate_boundary_escape_ratio =
                    magnitude(sub(candidate_position_m, centroid_m)) / boundary_radius_m;
                if candidate_boundary_escape_ratio >= MIN_BOUNDARY_ESCAPE_RATIO_FOR_NEAR_UPGRADE
                    && candidate_residual_rms_seconds < residual_rms_seconds
                {
                    refined_position_m = candidate_position_m;
                    residual_rms_seconds = candidate_residual_rms_seconds;
                }
            }
        }
    }

    let (position_covariance_m2, range_observability) = position_covariance_and_observability(
        refined_position_m,
        centroid_m,
        reference_channel,
        measurements,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        minimum_std_m,
    );
    LocalizationCandidate {
        position_m: refined_position_m,
        steering_direction: normalize_or_zero(sub(refined_position_m, centroid_m)),
        position_covariance_m2,
        range_observability: Some(if boundary_clamped {
            range_observability.min(0.25)
        } else {
            range_observability
        }),
        range_projection_mode: Some(if boundary_clamped {
            RANGE_BOUNDARY
        } else {
            RANGE_REFINED
        }),
        bearing_cone_covariance: false,
        is_boundary_clamped: boundary_clamped,
        timing_resolution_seconds,
        residual_rms_seconds,
        contrast_score,
    }
}

/// One curve lookup (unit tests).
#[cfg(test)]
pub(super) fn sample_pair_correlation(correlation: &GccPhatCorrelation, tau_seconds: f32) -> f32 {
    PairCurveSampler::new(correlation).map_or(0.0, |sampler| sampler.sample(tau_seconds))
}

/// One-shot scan + candidate with a throwaway cache (unit tests).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn near_field_candidate(
    active_channels: &[usize],
    pair_observations: &[PairObservation],
    reference_channel: usize,
    measurements: &[ReferenceMeasurement],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
    config: SrpPhatConfig,
    allow_boundary_escape: bool,
) -> Option<LocalizationCandidate> {
    let scan = near_field_scan(
        &mut SrpPhatGeometryCache::with_capacity(1),
        active_channels,
        pair_observations,
        reference_channel,
        measurements,
        mic_positions_m,
        sound_speed_mps,
        config,
    )?;
    Some(near_field_candidate_from_scan(
        scan,
        allow_boundary_escape,
        reference_channel,
        measurements,
        mic_positions_m,
        sample_rate_hz,
        sound_speed_mps,
        config,
    ))
}

#[cfg(test)]
#[path = "srp_phat_near_field_tests.rs"]
mod srp_phat_near_field_tests;
