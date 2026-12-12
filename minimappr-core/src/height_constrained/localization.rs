//! Sidecar pair TDOAs of three point nodes -> an `SrpPhatLocalization`.
//!
//! The SRP-PHAT solve degrades below four channels
//! (`srp_phat_degraded_partial_array`) but still publishes the admitted pair
//! TDOAs; this turns them into the height-constrained outcome, mirroring the
//! Python adapter `minimappr/core/height_constrained_localization.py` (same
//! noise inputs, same range-mode mapping and haircut). A `heard` outcome keeps
//! no position, like a degraded solve, but says why in `resolved_algorithm`.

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

/// Per buffer channel: the three solve channels' node error statements.
pub struct PointNodeChannels<'a> {
    /// The three solve channels, each on its own node, in solve order.
    pub solve_channels: &'a [usize],
    pub positions_m: &'a [[f32; 3]],
    /// Node clock 1-sigma (s), indexed by buffer channel.
    pub clock_offset_std_s: &'a [f64],
    /// Surveyed node position 1-sigma (m), indexed by buffer channel.
    pub position_std_m: &'a [f64],
}

pub struct HeightConstrainedLocalization {
    pub localization: SrpPhatLocalization,
    pub outcome: HeightConstrainedHorizontalOutcome,
}

/// Solve inputs plus the mean normalized pair quality. Pairs whose channels are
/// not solve channels are skipped (they cannot belong to this solve).
pub fn point_node_inputs(
    pair_tdoas: &[PairTdoa],
    channels: &PointNodeChannels<'_>,
    reference_time_std_s: f64,
) -> (Vec<PointNodeSensor>, Vec<PointNodePairTdoa>, f64) {
    let solve_index = |channel: usize| channels.solve_channels.iter().position(|solve_channel| *solve_channel == channel);
    let mut pairs = Vec::new();
    let mut quality_sum = 0.0;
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
    }
    let sensors = channels
        .solve_channels
        .iter()
        .map(|&channel| PointNodeSensor {
            position_m: channels.positions_m[channel].map(f64::from),
            position_std_m: channels.position_std_m[channel],
            clock_offset_variance_s2: channels.clock_offset_std_s[channel].powi(2),
        })
        .collect();
    let mean_quality = if pairs.is_empty() { 0.0 } else { quality_sum / pairs.len() as f64 };
    (sensors, pairs, mean_quality)
}

/// The height-constrained localization of three point-node channels.
pub fn height_constrained_localization(
    pair_tdoas: &[PairTdoa],
    channels: &PointNodeChannels<'_>,
    reference_time_std_s: f64,
    sound_speed_mps: f32,
    config: &HeightConstrainedSolverConfig,
) -> Result<HeightConstrainedLocalization, HeightConstrainedInputError> {
    let (sensors, pairs, mean_quality) = point_node_inputs(pair_tdoas, channels, reference_time_std_s);
    let outcome = solve_height_constrained_horizontal(&sensors, &pairs, f64::from(sound_speed_mps), config)?;
    let range_mode = match outcome.kind {
        HorizontalOutcomeKind::HorizontalPosition => Some(RANGE_REFINED),
        HorizontalOutcomeKind::Bearing => Some(RANGE_BEARING_PROJECTED),
        HorizontalOutcomeKind::Heard => None,
    };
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
                residual_rms_seconds: residual_rms_seconds(&sensors, &pairs, position_m, f64::from(sound_speed_mps)) as f32,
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
    Ok(HeightConstrainedLocalization { localization, outcome })
}

fn horizontal_unit_toward(centroid_xy_m: [f64; 2], position_m: [f64; 3]) -> [f32; 3] {
    let offset = [position_m[0] - centroid_xy_m[0], position_m[1] - centroid_xy_m[1]];
    let norm = offset[0].hypot(offset[1]);
    if !(norm > 0.0) {
        return [0.0, 0.0, 0.0];
    }
    [(offset[0] / norm) as f32, (offset[1] / norm) as f32, 0.0]
}

fn residual_rms_seconds(sensors: &[PointNodeSensor], pairs: &[PointNodePairTdoa], position_m: [f64; 3], sound_speed_mps: f64) -> f64 {
    let distance = |index: usize| {
        let sensor = sensors[index].position_m;
        ((position_m[0] - sensor[0]).powi(2) + (position_m[1] - sensor[1]).powi(2) + (position_m[2] - sensor[2]).powi(2)).sqrt()
    };
    let squared_sum = pairs
        .iter()
        .map(|pair| (pair.arrival_difference_s - (distance(pair.sensor_index_a) - distance(pair.sensor_index_b)) / sound_speed_mps).powi(2))
        .sum::<f64>();
    (squared_sum / pairs.len().max(1) as f64).sqrt()
}
