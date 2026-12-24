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
//! times the solve used (reference TDOAs). The emission time is a flat
//! nuisance; each node's clock offset and its position accuracy over `c` are
//! Gaussian nuisances shared by that node's arrivals (a rigid node shift moves
//! all its sensors' arrivals alike, exactly so in the far field), on top of
//! the solve's independent timing std. It adds the two-point mixture's spread
//! about `p`: `w (m - p)(m - p)^T`, `w` the mirror's posterior weight (0.5
//! when the data cannot tell them apart). A volumetric layout sees the
//! mirror's misfit, `w` falls to ~0 and nothing is added, so no planarity
//! threshold is used. `(m - p)` lies along the plane normal: height for a
//! level layout, tilted with a tilted one.
//!
//! Layout shape is judged in metres against the length the timing itself
//! resolves, `c` times the independent timing std. All three axes no wider
//! (coincident or duplicate sensors): `None`. Only the widest axis wider: a
//! line, whose ambiguity is the whole ring of points at `p`'s distance from
//! the line, all hearing the same TDOAs; the term is the ring's second moment
//! about `p`, `rho^2 (3/2 r r^T + 1/2 t t^T)`.
//!
//! Only TDOAs are evidence: a bearing prior here comes from the same pairs,
//! so it carries no independent sight of the mirror.
//!
//! Line-for-line mirror of Python `minimappr/core/plane_mirror_covariance.py`;
//! `tests/fixtures/supplementary_covariance_parity_cases.json` pins the two.

use nalgebra::{DMatrix, DVector, Matrix3, Vector3};

/// Caps the log-likelihood ratio so `exp` cannot overflow (the weight is 0 long before).
const MAXIMUM_LOG_LIKELIHOOD_RATIO: f64 = 700.0;
/// Ring point at angle `a` from `p`: `rho ((cos a - 1) r + sin a t)`, `a`
/// uniform: `E[(cos a - 1)^2] = 3/2`, `E[sin^2 a] = 1/2`, the cross term 0.
const RING_RADIAL_SECOND_MOMENT: f64 = 1.5;
const RING_TANGENTIAL_SECOND_MOMENT: f64 = 0.5;

/// One error shared by a group of arrivals (a node's clock, or its position over `c`).
#[derive(Clone, Debug, PartialEq)]
pub struct CommonArrivalOffset {
    pub sensor_indices: Vec<usize>,
    pub std_s: f64,
}

/// One offset per stated group (ascending group key), std times `std_scale`.
/// `group_of(i)` is sensor `i`'s group and its std, `None` when unstated.
pub fn common_arrival_offsets<K: Ord>(
    sensor_count: usize,
    group_of: impl Fn(usize) -> Option<(K, f64)>,
    std_scale: f64,
) -> Vec<CommonArrivalOffset> {
    let mut members: std::collections::BTreeMap<K, (Vec<usize>, f64)> = std::collections::BTreeMap::new();
    for sensor in 0..sensor_count {
        if let Some((group, std_s)) = group_of(sensor) {
            if std_s > 0.0 {
                members.entry(group).or_insert_with(|| (Vec::new(), std_s)).0.push(sensor);
            }
        }
    }
    members
        .into_values()
        .map(|(sensor_indices, std_s)| CommonArrivalOffset { sensor_indices, std_s: std_s * std_scale })
        .collect()
}

/// The sensors' principal axes, narrowest first, and the RMS spread (m) along each.
pub(crate) struct LayoutAxes {
    pub(crate) centroid_m: Vector3<f64>,
    rms_spread_m: [f64; 3],
    pub(crate) axes: [Vector3<f64>; 3],
}

pub(crate) fn layout_axes(sensor_positions_m: &[Vector3<f64>]) -> LayoutAxes {
    let count = sensor_positions_m.len() as f64;
    let centroid_m = sensor_positions_m.iter().fold(Vector3::zeros(), |sum, sensor| sum + sensor) / count;
    let scatter = sensor_positions_m.iter().fold(Matrix3::zeros(), |sum, sensor| {
        let centered = sensor - centroid_m;
        sum + centered * centered.transpose()
    });
    let eigen = scatter.symmetric_eigen();
    let mut order = [0_usize, 1, 2];
    order.sort_by(|a, b| eigen.eigenvalues[*a].total_cmp(&eigen.eigenvalues[*b]));
    LayoutAxes {
        centroid_m,
        rms_spread_m: order.map(|index| (eigen.eigenvalues[index].max(0.0) / count).sqrt()),
        axes: order.map(|index| eigen.eigenvectors.column(index).into_owned()),
    }
}

/// Second moment about `p` of the ring of points sharing `p`'s TDOAs about a line layout.
fn collinear_ring_covariance_m2(position_m: Vector3<f64>, layout: &LayoutAxes) -> Matrix3<f64> {
    let line_direction = layout.axes[2];
    let offset_m = position_m - layout.centroid_m;
    let radial_m = offset_m - line_direction * offset_m.dot(&line_direction);
    let ring_radius_m = radial_m.norm();
    if ring_radius_m == 0.0 {
        return Matrix3::zeros();
    }
    let radial = radial_m / ring_radius_m;
    let tangent = line_direction.cross(&radial);
    (radial * radial.transpose() * RING_RADIAL_SECOND_MOMENT + tangent * tangent.transpose() * RING_TANGENTIAL_SECOND_MOMENT)
        * (ring_radius_m * ring_radius_m)
}

/// `r^T S^-1 r` minimised over the emission time, `S = sigma^2 I + sum_g sigma_g^2 1_g 1_g^T`:
/// least squares over the emission time (flat) and one offset per group
/// (prior `sigma_g`) in units of `sigma`, `(r^T r - b^T M^-1 b) / sigma^2`.
fn arrival_misfit(
    position_m: &Vector3<f64>,
    sensor_positions_m: &[Vector3<f64>],
    relative_arrival_s: &[f64],
    measurement_time_std_s: f64,
    common_offsets: &[CommonArrivalOffset],
    sound_speed_mps: f64,
) -> Option<f64> {
    let residual_s = DVector::from_iterator(
        sensor_positions_m.len(),
        sensor_positions_m
            .iter()
            .zip(relative_arrival_s)
            .map(|(sensor, arrival_s)| arrival_s - (position_m - sensor).norm() / sound_speed_mps),
    );
    let mut design = DMatrix::<f64>::zeros(sensor_positions_m.len(), 1 + common_offsets.len());
    let mut normal_matrix = DMatrix::<f64>::zeros(1 + common_offsets.len(), 1 + common_offsets.len());
    design.column_mut(0).fill(1.0);
    for (offset_index, offset) in common_offsets.iter().enumerate() {
        for sensor in &offset.sensor_indices {
            *design.get_mut((*sensor, offset_index + 1))? = 1.0;
        }
        normal_matrix[(offset_index + 1, offset_index + 1)] = (measurement_time_std_s / offset.std_s).powi(2);
    }
    normal_matrix += design.transpose() * &design;
    let projection = design.transpose() * &residual_s;
    let solved = normal_matrix.lu().solve(&projection)?;
    Some((residual_s.dot(&residual_s) - projection.dot(&solved)) / (measurement_time_std_s * measurement_time_std_s))
}

/// The term (m^2), or `None` when fewer than two sensors, coincident sensors
/// (see the module note), mismatched lengths or a non-positive std.
/// `relative_arrival_s[i]` is sensor `i`'s arrival relative to any common time
/// (a reference TDOA, 0 for the reference).
pub fn plane_mirror_covariance_m2(
    position_m: Vector3<f64>,
    sensor_positions_m: &[Vector3<f64>],
    relative_arrival_s: &[f64],
    measurement_time_std_s: f64,
    common_offsets: &[CommonArrivalOffset],
    sound_speed_mps: f64,
) -> Option<Matrix3<f64>> {
    let sensor_count = sensor_positions_m.len();
    if sensor_count < 2
        || relative_arrival_s.len() != sensor_count
        || !(sound_speed_mps > 0.0)
        || !(measurement_time_std_s > 0.0)
        || !common_offsets.iter().all(|offset| offset.std_s > 0.0)
    {
        return None;
    }
    let layout = layout_axes(sensor_positions_m);
    let resolvable_spread_m = sound_speed_mps * measurement_time_std_s;
    if layout.rms_spread_m[2] <= resolvable_spread_m {
        return None;
    }
    if layout.rms_spread_m[1] <= resolvable_spread_m {
        return Some(collinear_ring_covariance_m2(position_m, &layout));
    }
    let normal = layout.axes[0];
    let mirror_m = position_m - normal * (2.0 * (position_m - layout.centroid_m).dot(&normal));
    let misfit = |point: &Vector3<f64>| {
        arrival_misfit(point, sensor_positions_m, relative_arrival_s, measurement_time_std_s, common_offsets, sound_speed_mps)
    };
    let misfit_difference = misfit(&mirror_m)? - misfit(&position_m)?;
    let log_likelihood_ratio = (0.5 * misfit_difference).min(MAXIMUM_LOG_LIKELIHOOD_RATIO);
    let mirror_weight = 1.0 / (1.0 + log_likelihood_ratio.exp());
    let separation_m = mirror_m - position_m;
    let covariance_m2 = separation_m * separation_m.transpose() * mirror_weight;
    covariance_m2.iter().all(|value| value.is_finite()).then_some(covariance_m2)
}

#[cfg(test)]
#[path = "tdoa_plane_mirror_covariance_tests.rs"]
mod tdoa_plane_mirror_covariance_tests;
