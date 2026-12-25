//! Covariance terms a Cartesian pair-TDOA solve adds after its observability.
//!
//! Added last, as the node-position term is: they widen the stated error but
//! carry no range evidence, so they must not move the eigenvalue-ratio
//! observability, the range mode or the confidence.
//!
//! - Shared clocks (`tdoa_clock_correlation_covariance`): the cross-pair
//!   correlation of one node's clock offset, which independent pair weights miss.
//! - Plane mirror (`tdoa_plane_mirror_covariance`): the second solution a flat
//!   layout cannot rule out, weighed by the arrivals' stated noise.
//!
//! Mirrors the reference Python implementation in the MinimapPR repository.

use std::collections::BTreeSet;

use nalgebra::Matrix3;

use super::cartesian_solve_quality::CartesianFinalizationInputs;
use crate::tdoa_clock_correlation_covariance::{clock_correlation_covariance_m2, SensorClockOffsetStd};
use crate::tdoa_node_position_covariance::WeightedTdoaRow;
use crate::tdoa_plane_mirror_covariance::{common_arrival_offsets, plane_mirror_covariance_m2};

fn constraint_normal_matrix(inputs: &CartesianFinalizationInputs<'_>) -> [[f64; 3]; 3] {
    let mut normal_matrix = [[0.0_f64; 3]; 3];
    let jacobian = &inputs.final_jacobian;
    for row in inputs.informative_request.measurements.len()..jacobian.nrows() {
        for out_axis in 0..3 {
            for in_axis in 0..3 {
                normal_matrix[out_axis][in_axis] += jacobian[(row, out_axis)] * jacobian[(row, in_axis)];
            }
        }
    }
    normal_matrix
}

/// Python `pair_measurement_clock_correlation_covariance_m2`.
fn clock_correlation_term_m2(inputs: &CartesianFinalizationInputs<'_>) -> Option<Matrix3<f64>> {
    let request = inputs.informative_request;
    let uncertainty = request.clock_offset_uncertainty.as_ref()?;
    let sensor_ids: Vec<&String> = request.sensor_positions.keys().collect();
    let sensor_index = |sensor_id: &str| sensor_ids.iter().position(|id| id.as_str() == sensor_id);
    let clock_ids: Vec<&String> = uncertainty.clock_offset_std_s.keys().collect();
    // A sensor on a clock with no stated offset gets its own index past the
    // stated clocks, so two such sensors never read as sharing a clock.
    let clock_index_by_sensor: Vec<usize> = sensor_ids
        .iter()
        .enumerate()
        .map(|(index, sensor_id)| {
            uncertainty
                .sensor_clock_ids
                .get(sensor_id.as_str())
                .and_then(|clock_id| clock_ids.iter().position(|id| *id == clock_id))
                .unwrap_or(clock_ids.len() + index)
        })
        .collect();
    let rows: Vec<WeightedTdoaRow> = request
        .measurements
        .iter()
        .map(|measurement| {
            Some(WeightedTdoaRow {
                sensor_a: sensor_index(&measurement.sensor_a)?,
                sensor_b: sensor_index(&measurement.sensor_b)?,
                weight: measurement.weight,
            })
        })
        .collect::<Option<_>>()?;
    let sensor_positions_m: Vec<[f64; 3]> =
        request.sensor_positions.values().map(|position| [position.x, position.y, position.z]).collect();
    let clock_offset_std_s: Vec<f64> = clock_ids.iter().map(|clock_id| uncertainty.clock_offset_std_s[*clock_id]).collect();
    let position = inputs.best_position_m;
    clock_correlation_covariance_m2(
        [position.x, position.y, position.z],
        &sensor_positions_m,
        &rows,
        constraint_normal_matrix(inputs),
        request.sound_speed_mps,
        inputs.sample_time_std_s,
        inputs.effective_time_std_s,
        SensorClockOffsetStd { clock_index_by_sensor: &clock_index_by_sensor, clock_offset_std_s: &clock_offset_std_s },
    )
    .map(|covariance| Matrix3::from_fn(|row, column| covariance[row][column]))
}

/// Python `solve_plane_mirror_covariance_m2`: over the sensors the pairs use,
/// each node's clock and position (over `c`) an offset shared by its sensors' arrivals.
fn plane_mirror_term_m2(inputs: &CartesianFinalizationInputs<'_>) -> Option<Matrix3<f64>> {
    let request = inputs.informative_request;
    let used_sensor_ids: Vec<&String> = request
        .measurements
        .iter()
        .flat_map(|measurement| [&measurement.sensor_a, &measurement.sensor_b])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut sensor_positions_m = Vec::with_capacity(used_sensor_ids.len());
    let mut relative_arrival_s = Vec::with_capacity(used_sensor_ids.len());
    for sensor_id in &used_sensor_ids {
        let arrival_s = if **sensor_id == request.reference_sensor { 0.0 } else { *request.reference_tdoa_s.get(*sensor_id)? };
        sensor_positions_m.push(*request.sensor_positions.get(*sensor_id)?);
        relative_arrival_s.push(arrival_s);
    }
    let mut common_offsets = Vec::new();
    if let Some(uncertainty) = request.clock_offset_uncertainty.as_ref() {
        common_offsets.extend(common_arrival_offsets(
            used_sensor_ids.len(),
            |sensor| {
                let clock_id = uncertainty.sensor_clock_ids.get(used_sensor_ids[sensor])?;
                Some((clock_id.clone(), *uncertainty.clock_offset_std_s.get(clock_id)?))
            },
            1.0,
        ));
    }
    if let Some(uncertainty) = request.node_position_uncertainty.as_ref() {
        common_offsets.extend(common_arrival_offsets(
            used_sensor_ids.len(),
            |sensor| {
                let node_id = uncertainty.sensor_node_ids.get(used_sensor_ids[sensor])?;
                Some((node_id.clone(), *uncertainty.node_position_std_m.get(node_id)?))
            },
            1.0 / request.sound_speed_mps,
        ));
    }
    plane_mirror_covariance_m2(
        inputs.best_position_m,
        &sensor_positions_m,
        &relative_arrival_s,
        inputs.effective_time_std_s,
        &common_offsets,
        request.sound_speed_mps,
    )
}

/// Sum of the enabled terms (m^2), or `None` when none applies. The clock term subtracts
/// the pair clock variance the base covariance holds, so alone it is indefinite: disable
/// it where the base is not the pairs' own covariance.
pub fn cartesian_supplementary_covariance_m2(
    inputs: &CartesianFinalizationInputs<'_>,
    clock_correlation_enabled: bool,
) -> Option<Matrix3<f64>> {
    if inputs.informative_request.measurements.is_empty() {
        return None;
    }
    let clock_term = if clock_correlation_enabled { clock_correlation_term_m2(inputs) } else { None };
    let mirror_term = if inputs.informative_request.plane_mirror_covariance_enabled { plane_mirror_term_m2(inputs) } else { None };
    match (clock_term, mirror_term) {
        (None, None) => None,
        (clock, mirror) => Some(clock.unwrap_or_else(Matrix3::zeros) + mirror.unwrap_or_else(Matrix3::zeros)),
    }
}
