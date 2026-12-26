//! Delays relative to one reference sensor, from pairwise delays.

use std::collections::BTreeMap;

use nalgebra::{DMatrix, DVector};

use super::measurement_types::PairTdoaMeasurement;
use super::robust_linear_algebra::minimum_norm_least_squares;

/// Least-squares reference-relative delays from pairwise TDOAs (`solve_reference_tdoas`).
pub fn solve_reference_tdoas(
    measurements: &[PairTdoaMeasurement],
    sensor_ids: &[String],
    reference_sensor: &str,
) -> BTreeMap<String, f64> {
    let measured: Vec<&String> = sensor_ids
        .iter()
        .filter(|id| id.as_str() != reference_sensor)
        .collect();
    if measurements.is_empty() {
        return BTreeMap::new();
    }
    let column_of = |id: &str| {
        measured
            .iter()
            .position(|candidate| candidate.as_str() == id)
    };
    let mut matrix = DMatrix::zeros(measurements.len(), measured.len());
    let mut target = DVector::zeros(measurements.len());
    for (row, measurement) in measurements.iter().enumerate() {
        let weight = measurement.weight.sqrt();
        if let Some(column) = column_of(&measurement.sensor_a) {
            matrix[(row, column)] = weight;
        }
        if let Some(column) = column_of(&measurement.sensor_b) {
            matrix[(row, column)] = -weight;
        }
        target[row] = measurement.tdoa_seconds * weight;
    }
    match minimum_norm_least_squares(&matrix, &target) {
        Ok(solution) => measured
            .iter()
            .enumerate()
            .map(|(column, id)| ((*id).clone(), solution[column]))
            .collect(),
        Err(_) => BTreeMap::new(),
    }
}
