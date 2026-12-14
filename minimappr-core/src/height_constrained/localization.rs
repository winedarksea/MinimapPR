//! Pair TDOAs of three single-microphone nodes -> an `SrpPhatLocalization`.
//!
//! The SRP-PHAT solve degrades below four channels
//! (`srp_phat_degraded_partial_array`) but still publishes the admitted pair
//! TDOAs; this turns them into the height-constrained outcome. Port of the
//! adapter in the reference Python implementation in the MinimapPR repository: the same
//! per-node noise inputs (stated clock sigmas, else the pair-derived split;
//! a missing surveyed std or clock is an error, never zero), the same
//! range-mode mapping, haircut and GDOP, and no residual (Python publishes
//! None; `f32::INFINITY` goes on the wire as null). A `heard` outcome keeps no
//! position, like a degraded solve, but says why in `resolved_algorithm`.

use std::collections::BTreeMap;

use crate::gcc_phat::PairTdoa;
use crate::range_projection::{
    confidence_cap_for_mode, range_observability_cap_for_mode, RANGE_BEARING_PROJECTED, RANGE_REFINED,
};
use crate::srp_phat::SrpPhatLocalization;
use crate::tdoa_solver::measurement_types::normalized_pair_quality;

use super::geometry::{HeightConstrainedSolverConfig, PointNodePairTdoa, PointNodeSensor};
use super::solve::{
    solve_height_constrained_horizontal, HeightConstrainedHorizontalOutcome, HeightConstrainedInputError,
    HorizontalOutcomeKind,
};

pub const HEIGHT_CONSTRAINED_ALGORITHM: &str = "height_constrained_tdoa";
/// `resolved_algorithm` of a heard outcome (no position published).
pub const HEIGHT_CONSTRAINED_HEARD_ALGORITHM: &str = "height_constrained_tdoa_heard";
/// `pair_timing_uncertainty.py::MINIMUM_PAIR_MEASUREMENT_QUALITY`.
const MINIMUM_PAIR_MEASUREMENT_QUALITY: f64 = 0.01;
const TRIANGLE_PAIR_COUNT: usize = 3;
/// Python `PAIR_CLOCK_VARIANCE_RELATIVE_TOLERANCE`: f32 wire rounding of the
/// pair sigmas, not an inconsistent statement.
const PAIR_CLOCK_VARIANCE_RELATIVE_TOLERANCE: f64 = 1.0e-5;

/// Per buffer channel: the three solve channels' node error statements.
pub struct PointNodeChannels<'a> {
    /// The three solve channels, each on its own node, in solve order.
    pub solve_channels: &'a [usize],
    pub positions_m: &'a [[f32; 3]],
    /// Node clock 1-sigma (s), indexed by buffer channel; any None for a solve
    /// channel -> every node's variance comes from the pair clock sigmas.
    pub clock_offset_std_s: &'a [Option<f64>],
    /// Surveyed node position 1-sigma (m), indexed by buffer channel; None errors.
    pub position_std_m: &'a [Option<f64>],
    /// A pair's clock 1-sigma (`hypot` of its nodes'), by buffer channels.
    pub pair_clock_offset_std_s: &'a dyn Fn(usize, usize) -> Option<f64>,
}

pub struct HeightConstrainedLocalization {
    pub localization: SrpPhatLocalization,
    pub outcome: HeightConstrainedHorizontalOutcome,
    /// sqrt(horizontal trace) / (c x reference timing std); None for heard.
    pub gdop: Option<f64>,
}

/// Per-node clock variance from pair `hypot(sigma_a, sigma_b)` values (see
/// Python `clock_variances_from_pair_uncertainties`): three pairs determine
/// it, two pairs give each node its largest pair's full variance.
pub fn clock_variances_from_pair_uncertainties(
    pair_clock_std_s: &BTreeMap<(usize, usize), f64>,
) -> Result<[f64; 3], HeightConstrainedInputError> {
    let pair_variance: BTreeMap<(usize, usize), f64> =
        pair_clock_std_s.iter().map(|(&(a, b), std_s)| ((a.min(b), a.max(b)), std_s * std_s)).collect();
    let mut variances = [0.0_f64; 3];
    if pair_variance.len() == TRIANGLE_PAIR_COUNT {
        let tolerance_s2 = PAIR_CLOCK_VARIANCE_RELATIVE_TOLERANCE * pair_variance.values().copied().fold(0.0, f64::max);
        let variance_of = |a: usize, b: usize| pair_variance[&(a.min(b), a.max(b))];
        for node in 0..3 {
            let (first, second) = match node {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let variance = 0.5 * (variance_of(node, first) + variance_of(node, second) - variance_of(first, second));
            if variance < -tolerance_s2 {
                return Err(HeightConstrainedInputError::InconsistentPairClockUncertainty);
            }
            variances[node] = variance.max(0.0);
        }
        return Ok(variances);
    }
    for (&(node_a, node_b), &variance) in &pair_variance {
        variances[node_a] = variances[node_a].max(variance);
        variances[node_b] = variances[node_b].max(variance);
    }
    Ok(variances)
}

/// Solve inputs plus the mean normalized pair quality. Pairs whose channels are
/// not solve channels are skipped (they cannot belong to this solve).
pub fn point_node_inputs(
    pair_tdoas: &[PairTdoa],
    channels: &PointNodeChannels<'_>,
    reference_time_std_s: f64,
) -> Result<(Vec<PointNodeSensor>, Vec<PointNodePairTdoa>, f64), HeightConstrainedInputError> {
    let solve_index = |channel: usize| channels.solve_channels.iter().position(|solve_channel| *solve_channel == channel);
    let mut pairs = Vec::new();
    let mut quality_sum = 0.0;
    let mut pair_clock_std_s: BTreeMap<(usize, usize), Option<f64>> = BTreeMap::new();
    for pair in pair_tdoas {
        let (Some(index_a), Some(index_b)) = (solve_index(pair.ch_a), solve_index(pair.ch_b)) else {
            continue;
        };
        let lag_s = f64::from(pair.tdoa.lag_seconds);
        if index_a == index_b || !lag_s.is_finite() {
            continue;
        }
        let quality = normalized_pair_quality(f64::from(pair.tdoa.confidence)).max(MINIMUM_PAIR_MEASUREMENT_QUALITY);
        quality_sum += quality;
        // The re-solve's weight model: variance = reference^2 / quality.
        pairs.push(PointNodePairTdoa {
            sensor_index_a: index_a,
            sensor_index_b: index_b,
            arrival_difference_s: lag_s,
            measurement_std_s: reference_time_std_s / quality.sqrt(),
        });
        pair_clock_std_s.insert((index_a, index_b), (channels.pair_clock_offset_std_s)(pair.ch_a, pair.ch_b));
    }
    let stated_clock: Option<Vec<f64>> =
        channels.solve_channels.iter().map(|&channel| channels.clock_offset_std_s[channel]).collect();
    let clock_variances: Vec<f64> = match stated_clock {
        Some(stated) => stated.iter().map(|std_s| std_s * std_s).collect(),
        None => {
            let pair_clock: Option<BTreeMap<(usize, usize), f64>> =
                pair_clock_std_s.into_iter().map(|(pair, std_s)| std_s.map(|std_s| (pair, std_s))).collect();
            clock_variances_from_pair_uncertainties(&pair_clock.ok_or(HeightConstrainedInputError::MissingUncertainty)?)?
                .to_vec()
        }
    };
    let sensors = channels
        .solve_channels
        .iter()
        .zip(clock_variances)
        .map(|(&channel, clock_offset_variance_s2)| {
            Ok(PointNodeSensor {
                position_m: channels.positions_m[channel].map(f64::from),
                position_std_m: channels.position_std_m[channel].ok_or(HeightConstrainedInputError::MissingUncertainty)?,
                clock_offset_variance_s2,
            })
        })
        .collect::<Result<Vec<_>, HeightConstrainedInputError>>()?;
    let mean_quality = if pairs.is_empty() { 0.0 } else { quality_sum / pairs.len() as f64 };
    Ok((sensors, pairs, mean_quality))
}

/// The height-constrained localization of three point-node channels.
pub fn height_constrained_localization(
    pair_tdoas: &[PairTdoa],
    channels: &PointNodeChannels<'_>,
    reference_time_std_s: f64,
    sound_speed_mps: f32,
    config: &HeightConstrainedSolverConfig,
) -> Result<HeightConstrainedLocalization, HeightConstrainedInputError> {
    let (sensors, pairs, mean_quality) = point_node_inputs(pair_tdoas, channels, reference_time_std_s)?;
    let outcome = solve_height_constrained_horizontal(&sensors, &pairs, f64::from(sound_speed_mps), config)?;
    let timing_std_m = f64::from(sound_speed_mps) * reference_time_std_s;
    let gdop = match (&range_mode_of(outcome.kind), outcome.horizontal_covariance_m2) {
        (Some(_), Some(horizontal)) => Some((horizontal[0][0] + horizontal[1][1]).max(0.0).sqrt() / timing_std_m),
        _ => None,
    };
    let range_mode = range_mode_of(outcome.kind);
    let localization = match (range_mode, outcome.position_m, outcome.position_covariance_m2(config.vertical_variance_m2())) {
        (Some(mode), Some(position_m), Some(covariance_m2)) => {
            let range_observability = match (outcome.radial_std_m, outcome.range_m) {
                (Some(radial_std_m), Some(range_m)) if range_m > 0.0 => (1.0 - radial_std_m / range_m.max(radial_std_m)).clamp(0.0, 1.0),
                _ => 0.0,
            } as f32;
            let confidence = mean_quality.clamp(0.0, 1.0) as f32;
            SrpPhatLocalization {
                attempted_algorithm: HEIGHT_CONSTRAINED_ALGORITHM.to_string(),
                resolved_algorithm: HEIGHT_CONSTRAINED_ALGORITHM.to_string(),
                steering_direction: horizontal_unit_toward(outcome.centroid_xy_m, position_m),
                position_m: Some(position_m.map(|value| value as f32)),
                position_covariance_m2: Some(covariance_m2.map(|row| row.map(|value| value as f32))),
                range_observability: Some(range_observability_cap_for_mode(Some(mode)).map_or(range_observability, |cap| range_observability.min(cap))),
                range_projection_mode: Some(mode.to_string()),
                confidence: confidence_cap_for_mode(Some(mode)).map_or(confidence, |cap| confidence.min(cap)),
                residual_rms_seconds: f32::INFINITY,
                sound_speed_mps,
                dominant_frequency_hz: None,
            }
        }
        _ => SrpPhatLocalization {
            attempted_algorithm: HEIGHT_CONSTRAINED_ALGORITHM.to_string(),
            resolved_algorithm: HEIGHT_CONSTRAINED_HEARD_ALGORITHM.to_string(),
            steering_direction: [0.0, 0.0, 0.0],
            position_m: None,
            position_covariance_m2: None,
            range_observability: None,
            range_projection_mode: None,
            confidence: 0.0,
            residual_rms_seconds: f32::INFINITY,
            sound_speed_mps,
            dominant_frequency_hz: None,
        },
    };
    Ok(HeightConstrainedLocalization { localization, outcome, gdop })
}

fn horizontal_unit_toward(centroid_xy_m: [f64; 2], position_m: [f64; 3]) -> [f32; 3] {
    let offset = [position_m[0] - centroid_xy_m[0], position_m[1] - centroid_xy_m[1]];
    let norm = offset[0].hypot(offset[1]);
    if !(norm > 0.0) {
        return [0.0, 0.0, 0.0];
    }
    [(offset[0] / norm) as f32, (offset[1] / norm) as f32, 0.0]
}

fn range_mode_of(kind: HorizontalOutcomeKind) -> Option<&'static str> {
    match kind {
        HorizontalOutcomeKind::HorizontalPosition => Some(RANGE_REFINED),
        HorizontalOutcomeKind::Bearing => Some(RANGE_BEARING_PROJECTED),
        HorizontalOutcomeKind::Heard => None,
    }
}
