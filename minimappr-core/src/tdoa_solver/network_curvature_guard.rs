//! Network curvature guard (plan 2.5, default off): the compact-array
//! collapse question asked of a multi-node solve with the network's own
//! noise model. Mirror of `network_far_field_alternative_if_curvature_unsupported`
//! in the Python `core/far_field_model_selection.py`.
//!
//! Why: a near-field point can fit the nodes' declared clock and position
//! errors instead of wavefront curvature. Linearised there, the covariance is
//! small: an NTP four-tetra cluster (E5 range matrix) stated 4 m std for a
//! fix ~20 m out while the source was 100 m / 1 km away. The fix is kept only
//! when the plane wave's misfit exceeds the near fix's by a chi-square
//! (1 dof, 0.999) in which the cross-node pairs of one node pair count once:
//! they share both nodes' clock and position errors, so counting a 4-tetra
//! pair's 16 sensor pairs would read one clock offset as 16 dof of curvature.

use std::collections::BTreeMap;

use nalgebra::Vector3;

use super::far_field_model_selection::{FarFieldAlternative, COMPACT_ARRAY_MAX_APERTURE_M};
use super::measurement_types::{PairTdoaMeasurement, SensorPositions};
use super::spatial_constraint_terms::EPSILON;

/// Chi-square (1 dof, 0.999) the plane wave's misfit must exceed the near
/// fix's by: one extra parameter (range) separates the two models.
pub const NETWORK_CURVATURE_EVIDENCE_CHI_SQUARE: f64 = 10.83;
/// The plane-wave alternative is evaluated this many apertures out (a 50 m
/// projection is not a plane wave for a 10 m cluster).
pub const NETWORK_PLANE_WAVE_EVALUATION_APERTURES: f64 = 1_000.0;

/// Inputs of the network guard.
pub struct NetworkCurvatureGuardInputs<'a> {
    pub centroid_m: Vector3<f64>,
    pub near_field_position_m: Vector3<f64>,
    pub plane_wave_direction: Option<Vector3<f64>>,
    pub sensor_positions: &'a SensorPositions,
    pub measurements: &'a [PairTdoaMeasurement],
    pub sensor_node_ids: &'a BTreeMap<String, String>,
    pub sound_speed_mps: f64,
    /// Solver timing unit the pair weights are relative to.
    pub reference_time_std_s: f64,
    /// GCC jitter floor (the weights carry only peak quality for same-clock pairs).
    pub timing_floor_s: f64,
    pub array_aperture_m: f64,
    /// Where a demoted fix is placed along the chosen bearing.
    pub placeholder_range_m: f64,
}

/// `sqrt(w) * (predicted - measured)` per measurement, as the solve weighs it.
fn weighted_tdoa_residuals_s(inputs: &NetworkCurvatureGuardInputs<'_>, position_m: &Vector3<f64>) -> Vec<f64> {
    inputs
        .measurements
        .iter()
        .map(|measurement| {
            let distance_a_m = (position_m - inputs.sensor_positions[&measurement.sensor_a]).norm();
            let distance_b_m = (position_m - inputs.sensor_positions[&measurement.sensor_b]).norm();
            let predicted_s = (distance_a_m - distance_b_m) / inputs.sound_speed_mps;
            measurement.weight.sqrt() * (predicted_s - measurement.tdoa_seconds)
        })
        .collect()
}

/// Unordered node pair of a cross-node measurement; `None` within one node
/// (a sensor missing from the map is its own node).
fn cross_node_pair_key<'a>(
    measurement: &'a PairTdoaMeasurement,
    sensor_node_ids: &'a BTreeMap<String, String>,
) -> Option<(&'a str, &'a str)> {
    let node_a = sensor_node_ids.get(&measurement.sensor_a).unwrap_or(&measurement.sensor_a).as_str();
    let node_b = sensor_node_ids.get(&measurement.sensor_b).unwrap_or(&measurement.sensor_b).as_str();
    (node_a != node_b).then(|| (node_a.min(node_b), node_a.max(node_b)))
}

/// Chi-square by which the near fix beats the plane wave (shared errors counted once).
pub fn network_curvature_evidence_chi_square(
    inputs: &NetworkCurvatureGuardInputs<'_>,
    near_weighted_residual_s: &[f64],
    far_weighted_residual_s: &[f64],
) -> f64 {
    let mut total = 0.0;
    // Node pair -> (sum, count); BTreeMap so the summation order is fixed.
    let mut grouped: BTreeMap<(&str, &str), (f64, usize)> = BTreeMap::new();
    for ((measurement, near_s), far_s) in inputs
        .measurements
        .iter()
        .zip(near_weighted_residual_s)
        .zip(far_weighted_residual_s)
    {
        let weight = measurement.weight.max(0.0);
        let noise_variance_s2 =
            inputs.reference_time_std_s.powi(2) + weight * inputs.timing_floor_s.powi(2);
        let gain = (far_s * far_s - near_s * near_s) / noise_variance_s2;
        match cross_node_pair_key(measurement, inputs.sensor_node_ids) {
            None => total += gain,
            Some(key) => {
                let entry = grouped.entry(key).or_insert((0.0, 0));
                entry.0 += gain;
                entry.1 += 1;
            }
        }
    }
    total + grouped.values().map(|(sum, count)| sum / *count as f64).sum::<f64>()
}

/// `Some` = demote the solve to this bearing placeholder; `None` = keep it
/// (compact array, no cross-node pair, or curvature evidence beats the noise).
pub fn network_far_field_alternative_if_curvature_unsupported(
    inputs: &NetworkCurvatureGuardInputs<'_>,
) -> Option<FarFieldAlternative> {
    if !(inputs.array_aperture_m > COMPACT_ARRAY_MAX_APERTURE_M) {
        return None;
    }
    if !inputs
        .measurements
        .iter()
        .any(|measurement| cross_node_pair_key(measurement, inputs.sensor_node_ids).is_some())
    {
        return None;
    }
    let near_offset = inputs.near_field_position_m - inputs.centroid_m;
    let near_residual_s = weighted_tdoa_residuals_s(inputs, &inputs.near_field_position_m);
    let evaluation_radius_m = NETWORK_PLANE_WAVE_EVALUATION_APERTURES * inputs.array_aperture_m;
    let unit = |vector: Vector3<f64>| {
        let norm = vector.norm();
        (norm > EPSILON).then(|| vector / norm)
    };
    let mut best: Option<(Vector3<f64>, f64)> = None;
    // Near-offset direction first, as in Python (exact ties keep it).
    for direction in [unit(near_offset), inputs.plane_wave_direction.and_then(unit)].into_iter().flatten() {
        let far_residual_s =
            weighted_tdoa_residuals_s(inputs, &(inputs.centroid_m + direction * evaluation_radius_m));
        let evidence = network_curvature_evidence_chi_square(inputs, &near_residual_s, &far_residual_s);
        if evidence.is_finite() && best.is_none_or(|(_, best_evidence)| evidence < best_evidence) {
            best = Some((direction, evidence));
        }
    }
    let (direction, evidence) = best?;
    if evidence > NETWORK_CURVATURE_EVIDENCE_CHI_SQUARE {
        return None;
    }
    let position_m =
        inputs.centroid_m + direction * inputs.placeholder_range_m.max(inputs.array_aperture_m);
    let residual_s = weighted_tdoa_residuals_s(inputs, &position_m);
    let residual_rms_seconds = if residual_s.is_empty() {
        0.0
    } else {
        (residual_s.iter().map(|value| value * value).sum::<f64>() / residual_s.len() as f64).sqrt()
    };
    Some(FarFieldAlternative { position_m, residual_rms_seconds })
}
