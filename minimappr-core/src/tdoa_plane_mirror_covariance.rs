//! Mirror-ambiguity term of a TDOA fix's covariance (honest height on flat layouts).
//!
//! Sensors on a plane hear a source and its reflection through that plane at
//! exactly the same TDOAs, so the data leave two candidate positions. A
//! coplanar point network (nodes at 1-2 m, birds at 2-15 m) is that case: most
//! of E8's vertical misses were fixes on the mirror below the nodes, while the
//! linearised covariance, built in the chosen basin alone, stated a vertical
//! std of ~1 m. No local term can see the other basin.
//!
//! The term weighs the published point `p` against its mirror `m` (through the
//! sensors' best-fit plane) by their likelihood ratio on the per-sensor arrival
//! times the solve used (reference TDOAs, one shared emission time profiled
//! out), with each arrival's stated noise: the solve's timing std, the node's
//! clock offset and its position accuracy. It adds the two-point mixture's
//! spread about `p`: `w (m - p)(m - p)^T`, `w` the mirror's posterior weight
//! (0.5 when the data cannot tell them apart, more when they prefer the
//! mirror). A volumetric layout sees the mirror's misfit, `w` falls to ~0 and
//! nothing is added, so no layout-shape threshold is used.
//!
//! Only TDOAs are evidence: a bearing prior here comes from the same pairs,
//! so it carries no independent sight of the mirror. For a collinear layout
//! (no unique plane) the mirror is the half turn about the sensors' line.
//!
//! Line-for-line mirror of Python `minimappr/core/plane_mirror_covariance.py`;
//! `tests/fixtures/plane_mirror_covariance_parity_cases.json` pins the two.

use nalgebra::{Matrix3, Vector3};

/// Second-smallest over largest scatter eigenvalue at or below which the
/// layout is a line (no unique plane): roundoff of an exactly collinear layout.
pub const COLLINEAR_SCATTER_EIGENVALUE_RATIO: f64 = 1.0e-12;
/// Caps the log-likelihood ratio so `exp` cannot overflow (the weight is 0 long before).
const MAXIMUM_LOG_LIKELIHOOD_RATIO: f64 = 700.0;

/// Reflection of `position_m` through the sensors' best-fit plane (or line).
pub fn mirror_position_m(position_m: Vector3<f64>, sensor_positions_m: &[Vector3<f64>]) -> Option<Vector3<f64>> {
    if sensor_positions_m.len() < 2 {
        return None;
    }
    let centroid_m = sensor_positions_m.iter().fold(Vector3::zeros(), |sum, sensor| sum + sensor) / sensor_positions_m.len() as f64;
    let scatter = sensor_positions_m.iter().fold(Matrix3::zeros(), |sum, sensor| {
        let centered = sensor - centroid_m;
        sum + centered * centered.transpose()
    });
    let eigen = scatter.symmetric_eigen();
    let mut order = [0_usize, 1, 2];
    order.sort_by(|a, b| eigen.eigenvalues[*a].total_cmp(&eigen.eigenvalues[*b]));
    let [smallest, middle, largest] = order;
    if !(eigen.eigenvalues[largest] > 0.0) {
        return None;
    }
    let offset_m = position_m - centroid_m;
    if eigen.eigenvalues[middle] <= COLLINEAR_SCATTER_EIGENVALUE_RATIO * eigen.eigenvalues[largest] {
        let line_direction = eigen.eigenvectors.column(largest).into_owned();
        return Some(centroid_m + line_direction * (2.0 * offset_m.dot(&line_direction)) - offset_m);
    }
    let normal = eigen.eigenvectors.column(smallest).into_owned();
    Some(position_m - normal * (2.0 * offset_m.dot(&normal)))
}

/// `min_t0 sum_i (y_i - |x - s_i| / c - t0)^2 / var_i`: the emission time is a nuisance.
fn arrival_misfit(
    position_m: &Vector3<f64>,
    sensor_positions_m: &[Vector3<f64>],
    relative_arrival_s: &[f64],
    arrival_variance_s2: &[f64],
    sound_speed_mps: f64,
) -> f64 {
    let residuals_s: Vec<f64> = sensor_positions_m
        .iter()
        .zip(relative_arrival_s)
        .map(|(sensor, arrival_s)| arrival_s - (position_m - sensor).norm() / sound_speed_mps)
        .collect();
    let inverse_variance_sum: f64 = arrival_variance_s2.iter().map(|variance| 1.0 / variance).sum();
    let emission_offset_s =
        residuals_s.iter().zip(arrival_variance_s2).map(|(residual, variance)| residual / variance).sum::<f64>() / inverse_variance_sum;
    residuals_s
        .iter()
        .zip(arrival_variance_s2)
        .map(|(residual, variance)| (residual - emission_offset_s).powi(2) / variance)
        .sum()
}

/// The mirror term (m^2), or `None` when fewer than two sensors, no plane,
/// mismatched lengths or a non-positive std. `relative_arrival_s[i]` is
/// sensor `i`'s arrival relative to any common time (a reference TDOA, 0 for
/// the reference); `arrival_std_s[i]` its 1-sigma noise.
pub fn plane_mirror_covariance_m2(
    position_m: Vector3<f64>,
    sensor_positions_m: &[Vector3<f64>],
    relative_arrival_s: &[f64],
    arrival_std_s: &[f64],
    sound_speed_mps: f64,
) -> Option<Matrix3<f64>> {
    let sensor_count = sensor_positions_m.len();
    if sensor_count < 2
        || relative_arrival_s.len() != sensor_count
        || arrival_std_s.len() != sensor_count
        || !(sound_speed_mps > 0.0)
        || !arrival_std_s.iter().all(|std_s| *std_s > 0.0)
    {
        return None;
    }
    let mirror_m = mirror_position_m(position_m, sensor_positions_m)?;
    let variances_s2: Vec<f64> = arrival_std_s.iter().map(|std_s| std_s * std_s).collect();
    let misfit_difference = arrival_misfit(&mirror_m, sensor_positions_m, relative_arrival_s, &variances_s2, sound_speed_mps)
        - arrival_misfit(&position_m, sensor_positions_m, relative_arrival_s, &variances_s2, sound_speed_mps);
    let log_likelihood_ratio = (0.5 * misfit_difference).min(MAXIMUM_LOG_LIKELIHOOD_RATIO);
    let mirror_weight = 1.0 / (1.0 + log_likelihood_ratio.exp());
    let separation_m = mirror_m - position_m;
    let covariance_m2 = separation_m * separation_m.transpose() * mirror_weight;
    covariance_m2.iter().all(|value| value.is_finite()).then_some(covariance_m2)
}

#[cfg(test)]
#[path = "tdoa_plane_mirror_covariance_tests.rs"]
mod tdoa_plane_mirror_covariance_tests;
