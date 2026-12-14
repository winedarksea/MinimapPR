//! LCMV weights and per-frame null planning for one target.
//!
//! Per frequency bin: `w = Rl^-1 C (C^H Rl^-1 C)^-1 f`, `C = [d_target,
//! d_null_1, ...]`, `f = [1, 0, ...]`, with `Rl` the loaded noise covariance.
//! Below `explicit_null_min_frequency_hz` only the distortionless column is
//! used (MVDR form): a 5 cm aperture cannot separate directions there. Null
//! planning rules (too-close drop, overlap ranking, budget) match the reference
//! Python implementation in the MinimapPR repository and are reported per
//! frame.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use super::complex_linear_algebra::solve_complex_linear_system;
use super::steering_vectors::angular_separation_deg;
use super::ObjectRenderError;

/// Weights (bins x M) for one constraint set.
///
/// `constraint_steering[k]` is the (bins x M) steering of constraint `k`
/// (0 = target, unit response; 1.. = nulls). `loaded_inverse` is bins x M x M.
pub fn lcmv_weights_for_constraints(
    loaded_inverse: &[Complex64],
    constraint_steering: &[&[Complex64]],
    null_enabled_bins: &[bool],
    channel_count: usize,
) -> Result<Vec<Complex64>, ObjectRenderError> {
    let bins = null_enabled_bins.len();
    let mut weights = Vec::with_capacity(bins * channel_count);
    let mut active_constraints: Vec<&[Complex64]> = Vec::with_capacity(constraint_steering.len());
    for bin in 0..bins {
        active_constraints.clear();
        if null_enabled_bins[bin] {
            active_constraints.extend(constraint_steering.iter().copied());
        } else {
            active_constraints.push(constraint_steering[0]);
        }
        let inverse = &loaded_inverse[bin * channel_count * channel_count..][..channel_count * channel_count];
        weights.extend(solve_lcmv_bin(inverse, &active_constraints, bin, channel_count)?);
    }
    Ok(weights)
}

fn solve_lcmv_bin(
    inverse: &[Complex64],
    constraints: &[&[Complex64]],
    bin: usize,
    channels: usize,
) -> Result<Vec<Complex64>, ObjectRenderError> {
    let constraint_count = constraints.len();
    // inverse_times_constraints: M x K (row-major).
    let mut inverse_times_constraints = vec![Complex64::new(0.0, 0.0); channels * constraint_count];
    for row in 0..channels {
        for (column, steering) in constraints.iter().enumerate() {
            let column_values = &steering[bin * channels..][..channels];
            inverse_times_constraints[row * constraint_count + column] =
                (0..channels).map(|inner| inverse[row * channels + inner] * column_values[inner]).sum();
        }
    }
    // gram = C^H Rl^-1 C: K x K.
    let mut gram = vec![Complex64::new(0.0, 0.0); constraint_count * constraint_count];
    for (row, steering) in constraints.iter().enumerate() {
        let row_values = &steering[bin * channels..][..channels];
        for column in 0..constraint_count {
            gram[row * constraint_count + column] = (0..channels)
                .map(|inner| row_values[inner].conj() * inverse_times_constraints[inner * constraint_count + column])
                .sum();
        }
    }
    let mut response = vec![Complex64::new(0.0, 0.0); constraint_count];
    response[0] = Complex64::new(1.0, 0.0);
    let coefficients = solve_complex_linear_system(&gram, &response, constraint_count, 1).map_err(|_| {
        ObjectRenderError::Numerical(
            "LCMV constraint matrix is singular; increase min_null_angular_separation_deg or \
             explicit_null_min_frequency_hz"
                .into(),
        )
    })?;
    Ok((0..channels)
        .map(|row| {
            (0..constraint_count).map(|column| inverse_times_constraints[row * constraint_count + column] * coefficients[column]).sum()
        })
        .collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DroppedNullReason {
    NullBudgetExceeded,
    TooCloseToTarget,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DroppedNull {
    pub interferer_index: usize,
    pub reason: DroppedNullReason,
    /// Median target/interferer separation over the affected target-active frames.
    pub angular_separation_deg: f64,
    pub affected_frame_count: usize,
}

/// Which interferers are nulled in which frames for one target.
#[derive(Debug, Clone)]
pub struct TargetNullPlan {
    pub ranked_interferer_indices: Vec<usize>,
    /// frames x ranked, row-major: true where that interferer is nulled.
    pub nulled_frames: Vec<bool>,
    pub dropped_nulls: Vec<DroppedNull>,
}

impl TargetNullPlan {
    pub fn is_nulled(&self, frame: usize, column: usize) -> bool {
        self.nulled_frames[frame * self.ranked_interferer_indices.len() + column]
    }

    /// Interferers nulled in at least one frame, in rank order.
    pub fn nulled_source_indices(&self, frame_count: usize) -> Vec<usize> {
        self.ranked_interferer_indices
            .iter()
            .enumerate()
            .filter(|&(column, _)| (0..frame_count).any(|frame| self.is_nulled(frame, column)))
            .map(|(_, &index)| index)
            .collect()
    }
}

pub struct NullPlanningInput<'a> {
    pub target_index: usize,
    pub source_ids: &'a [String],
    /// Per source, per frame activity.
    pub active_frames: &'a [Vec<bool>],
    /// Frames the target stem is computed in.
    pub output_frames: &'a [bool],
    /// Per source, per frame centroid-relative position.
    pub positions_per_frame: &'a [Vec<[f64; 3]>],
    pub max_nulls: usize,
    pub min_null_angular_separation_deg: f64,
}

/// `np.median` of a non-empty slice.
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        0.5 * (values[middle - 1] + values[middle])
    }
}

pub fn plan_target_nulls(input: &NullPlanningInput<'_>) -> TargetNullPlan {
    let target_active = &input.active_frames[input.target_index];
    let frame_count = target_active.len();
    let overlap_count = |index: usize| {
        input.active_frames[index].iter().zip(target_active).filter(|&(&first, &second)| first && second).count()
    };
    let mut ranked: Vec<usize> = (0..input.source_ids.len()).filter(|&index| index != input.target_index).collect();
    ranked.sort_by(|&first, &second| {
        overlap_count(second).cmp(&overlap_count(first)).then_with(|| input.source_ids[first].cmp(&input.source_ids[second]))
    });
    let columns = ranked.len();
    let mut nulled = vec![false; frame_count * columns];
    let mut too_close = vec![false; frame_count * columns];
    let mut over_budget = vec![false; frame_count * columns];
    let mut separation = vec![0.0f64; frame_count * columns];
    for frame in 0..frame_count {
        let mut eligible_so_far = 0usize;
        for (column, &index) in ranked.iter().enumerate() {
            let cell = frame * columns + column;
            separation[cell] = angular_separation_deg(
                input.positions_per_frame[input.target_index][frame],
                input.positions_per_frame[index][frame],
            );
            if !(input.active_frames[index][frame] && input.output_frames[frame]) {
                continue;
            }
            if separation[cell] < input.min_null_angular_separation_deg {
                too_close[cell] = true;
                continue;
            }
            eligible_so_far += 1;
            if eligible_so_far <= input.max_nulls {
                nulled[cell] = true;
            } else {
                over_budget[cell] = true;
            }
        }
    }
    let mut dropped_nulls = Vec::new();
    for (column, &index) in ranked.iter().enumerate() {
        for (reason, mask) in [
            (DroppedNullReason::TooCloseToTarget, &too_close),
            (DroppedNullReason::NullBudgetExceeded, &over_budget),
        ] {
            let mut affected: Vec<f64> = (0..frame_count)
                .filter(|&frame| mask[frame * columns + column] && target_active[frame])
                .map(|frame| separation[frame * columns + column])
                .collect();
            if affected.is_empty() {
                continue;
            }
            let affected_frame_count = affected.len();
            dropped_nulls.push(DroppedNull {
                interferer_index: index,
                reason,
                angular_separation_deg: median(&mut affected),
                affected_frame_count,
            });
        }
    }
    TargetNullPlan { ranked_interferer_indices: ranked, nulled_frames: nulled, dropped_nulls }
}
