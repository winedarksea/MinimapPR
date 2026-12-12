//! Shared-clock correlation term of a pair-TDOA fix's covariance.
//!
//! The Cartesian solve weights each pair by inverse variance, the pair's clock
//! uncertainty included, so its covariance `sigma_ref^2 (J^T W J)^-1` already
//! holds every pair's clock variance, but as if each pair's clock error were
//! independent. It is not: one node's clock offset moves every pair that node
//! is in by the same amount. With all `N (N - 1) / 2` pairs of `N` equally
//! uncertain nodes the independent reading counts the clock information
//! `N / 2` times over (std short by `sqrt(N / 2)`).
//!
//! This term adds what the independent reading leaves out, the cross-pair
//! correlation, through the solve's own sensitivity `G = (J^T W J)^-1 J^T W`:
//! `G K G^T - G diag(k) G^T`. `K` is the pair clock covariance
//! (`K_rs = sum_k sigma_k^2 a_rk a_sk`, `a_rk = [clock(a_r) = k] - [clock(b_r) = k]`)
//! and `k_r` the clock variance pair `r`'s weight already holds: `K_rr`, but
//! never more than the whole variance the weight states (`sigma_ref^2 / w_r`),
//! so a caller whose weights omit the clock gets the full `G K G^T` and the
//! total stays positive semi-definite either way.
//!
//! Fit scale: the base covariance is `sigma_eff^2 (J^T W J)^-1` with
//! `sigma_eff = max(weighted residual rms, sigma_ref)`, the whole stated error
//! model inflated by `(sigma_eff / sigma_ref)^2` when the fit is worse than
//! stated. The term is in that same unit (multiplied by the same factor), so
//! the clock part it subtracts is exactly the part the base holds and the
//! correlation it adds is inflated alike.
//!
//! Line-for-line mirror of Python `minimappr/core/clock_correlation_covariance.py`;
//! `tests/fixtures/clock_correlation_covariance_parity_cases.json` pins the two.

use crate::tdoa_node_position_covariance::{
    invert_symmetric_3x3, WeightedTdoaRow, RELATIVE_NORMAL_MATRIX_RIDGE,
};

/// Matches the Python solver's Jacobian distance epsilon.
const DISTANCE_EPSILON_M: f64 = 1.0e-12;

/// Which clock stamps each sensor and every clock's 1-sigma offset (s). A
/// sensor whose index is past `clock_offset_std_s` is on a clock with no
/// stated offset.
#[derive(Clone, Copy, Debug)]
pub struct SensorClockOffsetStd<'a> {
    pub clock_index_by_sensor: &'a [usize],
    pub clock_offset_std_s: &'a [f64],
}

/// Covariance (m^2) the shared clocks add beyond independent pairs, or `None`
/// when no row spans two clocks with a stated offset or the geometry cannot
/// be inverted. `reference_time_std_s` is the timing unit the weights are
/// relative to, `measurement_time_std_s` the fit-scaled std the base
/// covariance uses; `additional_normal_matrix` is `J^T J` of the non-TDOA rows.
pub fn clock_correlation_covariance_m2(
    position_m: [f64; 3],
    sensor_positions_m: &[[f64; 3]],
    tdoa_rows: &[WeightedTdoaRow],
    additional_normal_matrix: [[f64; 3]; 3],
    sound_speed_mps: f64,
    reference_time_std_s: f64,
    measurement_time_std_s: f64,
    clocks: SensorClockOffsetStd<'_>,
) -> Option<[[f64; 3]; 3]> {
    if !(sound_speed_mps > 0.0) || !(reference_time_std_s > 0.0) || !(measurement_time_std_s > 0.0) {
        return None;
    }
    let clock_count = clocks.clock_offset_std_s.len();
    // shift[r][k] = [clock(a_r) = k] - [clock(b_r) = k].
    let mut shifts: Vec<Vec<f64>> = Vec::with_capacity(tdoa_rows.len());
    let mut pair_clock_variance_s2: Vec<f64> = Vec::with_capacity(tdoa_rows.len());
    for row in tdoa_rows {
        let clock_a = *clocks.clock_index_by_sensor.get(row.sensor_a)?;
        let clock_b = *clocks.clock_index_by_sensor.get(row.sensor_b)?;
        let mut shift = vec![0.0_f64; clock_count];
        if clock_a != clock_b {
            if clock_a < clock_count {
                shift[clock_a] += 1.0;
            }
            if clock_b < clock_count {
                shift[clock_b] -= 1.0;
            }
        }
        pair_clock_variance_s2.push(
            shift
                .iter()
                .zip(clocks.clock_offset_std_s)
                .map(|(value, std_s)| value * value * std_s * std_s)
                .sum(),
        );
        shifts.push(shift);
    }
    if !pair_clock_variance_s2.iter().any(|variance| *variance > 0.0) {
        return None;
    }

    let unit_toward_source = |sensor: usize| -> Option<[f64; 3]> {
        let sensor_position_m = sensor_positions_m.get(sensor)?;
        let offset_m = [0, 1, 2].map(|axis| position_m[axis] - sensor_position_m[axis]);
        let distance_m = (offset_m[0] * offset_m[0] + offset_m[1] * offset_m[1] + offset_m[2] * offset_m[2]).sqrt()
            + DISTANCE_EPSILON_M;
        Some(offset_m.map(|axis| axis / distance_m))
    };
    let mut jacobian_rows = Vec::with_capacity(tdoa_rows.len());
    let mut normal_matrix = additional_normal_matrix;
    for row in tdoa_rows {
        let unit_a = unit_toward_source(row.sensor_a)?;
        let unit_b = unit_toward_source(row.sensor_b)?;
        let row_scale = row.weight.max(0.0).sqrt() / sound_speed_mps;
        let jacobian_row = [0, 1, 2].map(|axis| (unit_a[axis] - unit_b[axis]) * row_scale);
        for out_axis in 0..3 {
            for in_axis in 0..3 {
                normal_matrix[out_axis][in_axis] += jacobian_row[out_axis] * jacobian_row[in_axis];
            }
        }
        jacobian_rows.push(jacobian_row);
    }
    let trace = normal_matrix[0][0] + normal_matrix[1][1] + normal_matrix[2][2];
    if !(trace.is_finite() && trace > 0.0) {
        return None;
    }
    for (axis, matrix_row) in normal_matrix.iter_mut().enumerate() {
        matrix_row[axis] += trace * RELATIVE_NORMAL_MATRIX_RIDGE;
    }
    let normal_inverse = invert_symmetric_3x3(normal_matrix)?;

    // h_r = N^-1 J_r: row r's position sensitivity per second of weighted residual.
    let row_sensitivity: Vec<[f64; 3]> = jacobian_rows
        .iter()
        .map(|jacobian_row| {
            normal_inverse.map(|inverse_row| {
                inverse_row[0] * jacobian_row[0] + inverse_row[1] * jacobian_row[1] + inverse_row[2] * jacobian_row[2]
            })
        })
        .collect();
    let mut covariance_m2 = [[0.0_f64; 3]; 3];
    for (clock, &offset_std_s) in clocks.clock_offset_std_s.iter().enumerate() {
        let mut sensitivity = [0.0_f64; 3];
        for ((row, shift), row_sensitivity) in tdoa_rows.iter().zip(&shifts).zip(&row_sensitivity) {
            let weighted_shift = shift[clock] * row.weight.max(0.0).sqrt();
            for axis in 0..3 {
                sensitivity[axis] += row_sensitivity[axis] * weighted_shift;
            }
        }
        let offset_variance_s2 = offset_std_s * offset_std_s;
        for out_row in 0..3 {
            for out_column in 0..3 {
                covariance_m2[out_row][out_column] += offset_variance_s2 * sensitivity[out_row] * sensitivity[out_column];
            }
        }
    }
    // Subtract the per-pair clock variance the independent reading already counts.
    for ((row, clock_variance_s2), row_sensitivity) in tdoa_rows.iter().zip(&pair_clock_variance_s2).zip(&row_sensitivity) {
        let weight = row.weight.max(0.0);
        let stated_variance_s2 = reference_time_std_s * reference_time_std_s / weight.max(f64::MIN_POSITIVE);
        let counted_variance = weight * clock_variance_s2.min(stated_variance_s2);
        for out_row in 0..3 {
            for out_column in 0..3 {
                covariance_m2[out_row][out_column] -= counted_variance * row_sensitivity[out_row] * row_sensitivity[out_column];
            }
        }
    }
    let fit_scale = (measurement_time_std_s / reference_time_std_s).powi(2);
    for out_row in 0..3 {
        for out_column in 0..3 {
            covariance_m2[out_row][out_column] *= fit_scale;
        }
    }
    for out_row in 0..3 {
        for out_column in (out_row + 1)..3 {
            let symmetric = 0.5 * (covariance_m2[out_row][out_column] + covariance_m2[out_column][out_row]);
            covariance_m2[out_row][out_column] = symmetric;
            covariance_m2[out_column][out_row] = symmetric;
        }
    }
    covariance_m2
        .iter()
        .flatten()
        .all(|value| value.is_finite())
        .then_some(covariance_m2)
}

#[cfg(test)]
#[path = "tdoa_clock_correlation_covariance_tests.rs"]
mod tdoa_clock_correlation_covariance_tests;
