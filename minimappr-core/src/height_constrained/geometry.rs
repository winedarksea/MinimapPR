//! Measurement model and local solvers of the three-point-node horizontal
//! solve: TDOAs of a source on an assumed height plane (site frame, metres,
//! seconds), their residuals and xy Jacobian, and a local weighted least
//! squares per plane. Line-for-line port of the reference Python implementation
//! in the MinimapPR repository (outputs checked against it by shared test
//! vectors); its module documentation explains the noise model.

/// A 2x2 normal matrix whose determinant falls below this fraction of its
/// squared trace carries no information along one axis.
const SINGULAR_NORMAL_MATRIX_RELATIVE_DETERMINANT: f64 = 1.0e-12;
/// Floor of a Marquardt diagonal entry, relative to the normal-matrix trace.
const MARQUARDT_DIAGONAL_RELATIVE_FLOOR: f64 = 1.0e-12;
const MINIMUM_SOURCE_DISTANCE_M: f64 = 1.0e-9;

/// Operator-facing defaults of the reference Python settings
/// (`localization_height_constrained_*`, far-field range and projection).
pub const DEFAULT_HEIGHT_CONSTRAINED_SOURCE_Z_MIN_M: f64 = 0.0;
pub const DEFAULT_HEIGHT_CONSTRAINED_SOURCE_Z_MAX_M: f64 = 10.0;
pub const DEFAULT_HEIGHT_CONSTRAINED_MAX_RADIAL_STD_FRACTION: f64 = 0.25;
pub const DEFAULT_HEIGHT_CONSTRAINED_MAX_BEARING_STD_DEG: f64 = 10.0;
pub const DEFAULT_HEIGHT_CONSTRAINED_MAX_RANGE_M: f64 = 5_000.0;
pub const DEFAULT_HEIGHT_CONSTRAINED_BEARING_PROJECTION_RANGE_M: f64 =
    crate::tdoa_solver::cartesian_tdoa_solve::DEFAULT_FAR_FIELD_INITIAL_RANGE_M;

/// Every number the height-constrained solve uses (same defaults as the
/// reference Python implementation, via `with_defaults`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeightConstrainedSolverConfig {
    /// Assumed source height band, site-frame z (m); min == max is a known plane.
    pub source_z_min_m: f64,
    pub source_z_max_m: f64,
    /// Range is claimed only below this radial 1-sigma / max(range, aperture).
    pub max_radial_std_fraction: f64,
    /// Bearing from the node centroid is claimed only below this 1-sigma.
    pub max_bearing_std_rad: f64,
    /// Search ceiling from the node centroid (`localization_far_field_max_range_m`).
    pub max_range_m: f64,
    /// Projection distance of a plane-wave bearing.
    pub bearing_projection_range_m: f64,
    pub minimum_vertical_std_m: f64,
    pub seed_ring_aperture_multiples: Vec<f64>,
    pub seed_directions_per_ring: usize,
    pub levenberg_marquardt_max_iterations: usize,
    pub levenberg_marquardt_initial_damping: f64,
    pub levenberg_marquardt_max_damping: f64,
    pub levenberg_marquardt_damping_factor: f64,
    pub convergence_step_m: f64,
    pub duplicate_minimum_distance_m: f64,
    pub duplicate_minimum_range_fraction: f64,
    pub closure_chi2_gate: f64,
    pub equal_cost_tolerance: f64,
    pub distinct_alternative_chi2: f64,
    pub radial_interval_sigma_multiplier: f64,
    pub far_alternative_search_range_multiple: f64,
}

impl HeightConstrainedSolverConfig {
    /// The operator-facing values; every algorithm constant at the shared default.
    pub fn with_defaults(
        source_z_min_m: f64,
        source_z_max_m: f64,
        max_radial_std_fraction: f64,
        max_bearing_std_rad: f64,
        max_range_m: f64,
        bearing_projection_range_m: f64,
    ) -> Self {
        Self {
            source_z_min_m,
            source_z_max_m,
            max_radial_std_fraction,
            max_bearing_std_rad,
            max_range_m,
            bearing_projection_range_m,
            minimum_vertical_std_m: 0.1,
            seed_ring_aperture_multiples: vec![0.5, 1.5, 4.0, 12.0, 40.0],
            seed_directions_per_ring: 8,
            levenberg_marquardt_max_iterations: 200,
            levenberg_marquardt_initial_damping: 1.0e-3,
            levenberg_marquardt_max_damping: 1.0e12,
            levenberg_marquardt_damping_factor: 10.0,
            convergence_step_m: 1.0e-5,
            duplicate_minimum_distance_m: 0.5,
            duplicate_minimum_range_fraction: 0.01,
            closure_chi2_gate: 6.635,
            equal_cost_tolerance: 1.0e-6,
            distinct_alternative_chi2: 5.991,
            radial_interval_sigma_multiplier: 2.0,
            far_alternative_search_range_multiple: 1000.0,
        }
    }

    pub fn plane_z_m(&self) -> f64 {
        0.5 * (self.source_z_min_m + self.source_z_max_m)
    }

    /// Uniform band variance, floored for a known plane.
    pub fn vertical_variance_m2(&self) -> f64 {
        let band_width_m = self.source_z_max_m - self.source_z_min_m;
        (band_width_m * band_width_m / 12.0).max(self.minimum_vertical_std_m.powi(2))
    }
}

impl Default for HeightConstrainedSolverConfig {
    /// `with_defaults` at the `DEFAULT_HEIGHT_CONSTRAINED_*` operator values.
    fn default() -> Self {
        Self::with_defaults(
            DEFAULT_HEIGHT_CONSTRAINED_SOURCE_Z_MIN_M,
            DEFAULT_HEIGHT_CONSTRAINED_SOURCE_Z_MAX_M,
            DEFAULT_HEIGHT_CONSTRAINED_MAX_RADIAL_STD_FRACTION,
            DEFAULT_HEIGHT_CONSTRAINED_MAX_BEARING_STD_DEG.to_radians(),
            DEFAULT_HEIGHT_CONSTRAINED_MAX_RANGE_M,
            DEFAULT_HEIGHT_CONSTRAINED_BEARING_PROJECTION_RANGE_M,
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PointNodeSensor {
    pub position_m: [f64; 3],
    /// Surveyed node position error, per axis 1-sigma (m).
    pub position_std_m: f64,
    /// The node clock's offset variance (s^2).
    pub clock_offset_variance_s2: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PointNodePairTdoa {
    pub sensor_index_a: usize,
    pub sensor_index_b: usize,
    /// arrival(a) - arrival(b), seconds.
    pub arrival_difference_s: f64,
    /// Correlation (lag-estimation) 1-sigma, excluding clocks (s).
    pub measurement_std_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneSolve {
    pub xy_m: [f64; 2],
    pub cost: f64,
    pub converged: bool,
    /// Left the search radius (still descending outward).
    pub diverged: bool,
}

pub type Matrix2 = [[f64; 2]; 2];

pub fn pair_noise_covariance_s2(sensors: &[PointNodeSensor], pairs: &[PointNodePairTdoa], sound_speed_mps: f64) -> Vec<Vec<f64>> {
    let sensor_variance: Vec<f64> = sensors
        .iter()
        .map(|sensor| sensor.clock_offset_variance_s2 + (sensor.position_std_m / sound_speed_mps).powi(2))
        .collect();
    let incidence: Vec<Vec<f64>> = pairs
        .iter()
        .map(|pair| {
            let mut row = vec![0.0; sensors.len()];
            row[pair.sensor_index_a] += 1.0;
            row[pair.sensor_index_b] -= 1.0;
            row
        })
        .collect();
    let mut covariance = vec![vec![0.0; pairs.len()]; pairs.len()];
    for row in 0..pairs.len() {
        for column in 0..pairs.len() {
            covariance[row][column] = (0..sensors.len())
                .map(|sensor| incidence[row][sensor] * sensor_variance[sensor] * incidence[column][sensor])
                .sum::<f64>();
        }
        covariance[row][row] += pairs[row].measurement_std_s.powi(2);
    }
    covariance
}

/// `covariance^-1` via Cholesky; `None` when not positive definite.
pub fn information_matrix(covariance: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let size = covariance.len();
    let mut factor = vec![vec![0.0; size]; size];
    for row in 0..size {
        for column in 0..=row {
            let partial = (0..column).map(|k| factor[row][k] * factor[column][k]).sum::<f64>();
            if row == column {
                let diagonal = covariance[row][row] - partial;
                if !(diagonal > 0.0) {
                    return None;
                }
                factor[row][row] = diagonal.sqrt();
            } else {
                factor[row][column] = (covariance[row][column] - partial) / factor[column][column];
            }
        }
    }
    // Forward substitution of L X = I, then (L^-1)^T L^-1.
    let mut inverse_factor = vec![vec![0.0; size]; size];
    for column in 0..size {
        for row in 0..size {
            let identity = if row == column { 1.0 } else { 0.0 };
            let partial = (0..row).map(|k| factor[row][k] * inverse_factor[k][column]).sum::<f64>();
            inverse_factor[row][column] = (identity - partial) / factor[row][row];
        }
    }
    Some(
        (0..size)
            .map(|row| (0..size).map(|column| (0..size).map(|k| inverse_factor[k][row] * inverse_factor[k][column]).sum()).collect())
            .collect(),
    )
}

/// TDOAs of a source on the plane `z`, residuals and their xy Jacobian.
pub struct PlaneMeasurementModel<'a> {
    sensor_positions_m: Vec<[f64; 3]>,
    pairs: &'a [PointNodePairTdoa],
    sound_speed_mps: f64,
    pub information: Vec<Vec<f64>>,
}

impl<'a> PlaneMeasurementModel<'a> {
    pub fn new(sensors: &[PointNodeSensor], pairs: &'a [PointNodePairTdoa], sound_speed_mps: f64, information: Vec<Vec<f64>>) -> Self {
        Self { sensor_positions_m: sensors.iter().map(|sensor| sensor.position_m).collect(), pairs, sound_speed_mps, information }
    }

    /// `measured - predicted` and `d predicted / d (x, y)`.
    pub fn residual_and_jacobian(&self, xy_m: [f64; 2], plane_z_m: f64) -> (Vec<f64>, Vec<[f64; 2]>) {
        let source_m = [xy_m[0], xy_m[1], plane_z_m];
        let geometry: Vec<([f64; 3], f64)> = self
            .sensor_positions_m
            .iter()
            .map(|position| {
                let offset = [source_m[0] - position[0], source_m[1] - position[1], source_m[2] - position[2]];
                let distance = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt().max(MINIMUM_SOURCE_DISTANCE_M);
                ([offset[0] / distance, offset[1] / distance, offset[2] / distance], distance)
            })
            .collect();
        let mut residual = Vec::with_capacity(self.pairs.len());
        let mut jacobian = Vec::with_capacity(self.pairs.len());
        for pair in self.pairs {
            let (unit_a, distance_a) = geometry[pair.sensor_index_a];
            let (unit_b, distance_b) = geometry[pair.sensor_index_b];
            residual.push(pair.arrival_difference_s - (distance_a - distance_b) / self.sound_speed_mps);
            jacobian.push([(unit_a[0] - unit_b[0]) / self.sound_speed_mps, (unit_a[1] - unit_b[1]) / self.sound_speed_mps]);
        }
        (residual, jacobian)
    }

    pub fn cost(&self, xy_m: [f64; 2], plane_z_m: f64) -> f64 {
        let (residual, _jacobian) = self.residual_and_jacobian(xy_m, plane_z_m);
        quadratic_form(&self.information, &residual)
    }

    pub fn normal_and_gradient(&self, xy_m: [f64; 2], plane_z_m: f64) -> (Matrix2, [f64; 2]) {
        let (residual, jacobian) = self.residual_and_jacobian(xy_m, plane_z_m);
        let size = residual.len();
        let mut normal = [[0.0; 2]; 2];
        let mut gradient = [0.0; 2];
        for axis_row in 0..2 {
            // (J^T W) row, then times J / r, the order numpy evaluates.
            let weighted: Vec<f64> = (0..size).map(|column| (0..size).map(|k| jacobian[k][axis_row] * self.information[k][column]).sum()).collect();
            for axis_column in 0..2 {
                normal[axis_row][axis_column] = (0..size).map(|k| weighted[k] * jacobian[k][axis_column]).sum();
            }
            gradient[axis_row] = (0..size).map(|k| weighted[k] * residual[k]).sum();
        }
        (normal, gradient)
    }
}

fn quadratic_form(matrix: &[Vec<f64>], vector: &[f64]) -> f64 {
    let size = vector.len();
    let left: Vec<f64> = (0..size).map(|column| (0..size).map(|k| vector[k] * matrix[k][column]).sum()).collect();
    (0..size).map(|k| left[k] * vector[k]).sum()
}

/// Explicit 2x2 solve (identical in Python); `None` when singular.
pub fn solve_2x2(matrix: Matrix2, vector: [f64; 2]) -> Option<[f64; 2]> {
    let determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
    let scale = (matrix[0][0] + matrix[1][1]).powi(2);
    if !determinant.is_finite() || determinant <= SINGULAR_NORMAL_MATRIX_RELATIVE_DETERMINANT * scale {
        return None;
    }
    Some([
        (matrix[1][1] * vector[0] - matrix[0][1] * vector[1]) / determinant,
        (matrix[0][0] * vector[1] - matrix[1][0] * vector[0]) / determinant,
    ])
}

pub fn inverse_2x2(matrix: Matrix2) -> Option<Matrix2> {
    let first = solve_2x2(matrix, [1.0, 0.0])?;
    let second = solve_2x2(matrix, [0.0, 1.0])?;
    Some([[first[0], second[0]], [first[1], second[1]]])
}

pub fn distance_xy_m(left: [f64; 2], right: [f64; 2]) -> f64 {
    (left[0] - right[0]).hypot(left[1] - right[1])
}

/// Local weighted least squares on one height plane; diverged past `divergence_range_m`.
pub fn levenberg_marquardt_on_plane(
    model: &PlaneMeasurementModel<'_>,
    start_xy_m: [f64; 2],
    plane_z_m: f64,
    centroid_xy_m: [f64; 2],
    config: &HeightConstrainedSolverConfig,
    divergence_range_m: f64,
) -> PlaneSolve {
    let mut xy_m = start_xy_m;
    let mut damping = config.levenberg_marquardt_initial_damping;
    let mut cost = model.cost(xy_m, plane_z_m);
    for _iteration in 0..config.levenberg_marquardt_max_iterations {
        let (normal, gradient) = model.normal_and_gradient(xy_m, plane_z_m);
        let diagonal_floor = MARQUARDT_DIAGONAL_RELATIVE_FLOOR * (normal[0][0] + normal[1][1]);
        let mut damped = normal;
        damped[0][0] += damping * normal[0][0].max(diagonal_floor);
        damped[1][1] += damping * normal[1][1].max(diagonal_floor);
        let Some(step) = solve_2x2(damped, gradient) else {
            damping *= config.levenberg_marquardt_damping_factor;
            if damping > config.levenberg_marquardt_max_damping {
                return PlaneSolve { xy_m, cost, converged: false, diverged: false };
            }
            continue;
        };
        let candidate_xy_m = [xy_m[0] + step[0], xy_m[1] + step[1]];
        let candidate_cost = model.cost(candidate_xy_m, plane_z_m);
        if candidate_cost < cost {
            xy_m = candidate_xy_m;
            cost = candidate_cost;
            damping /= config.levenberg_marquardt_damping_factor;
            if distance_xy_m(xy_m, centroid_xy_m) > divergence_range_m {
                return PlaneSolve { xy_m, cost, converged: false, diverged: true };
            }
            if step[0].hypot(step[1]) <= config.convergence_step_m {
                return PlaneSolve { xy_m, cost, converged: true, diverged: false };
            }
        } else {
            damping *= config.levenberg_marquardt_damping_factor;
            // No damped step lowers the cost: a minimum to working precision.
            if damping > config.levenberg_marquardt_max_damping {
                return PlaneSolve { xy_m, cost, converged: true, diverged: false };
            }
        }
    }
    PlaneSolve { xy_m, cost, converged: false, diverged: false }
}

pub fn seed_points_xy_m(centroid_xy_m: [f64; 2], aperture_m: f64, config: &HeightConstrainedSolverConfig) -> Vec<[f64; 2]> {
    let mut seeds = vec![centroid_xy_m];
    for multiple in &config.seed_ring_aperture_multiples {
        let radius_m = multiple * aperture_m;
        if radius_m > config.max_range_m {
            continue;
        }
        for direction_index in 0..config.seed_directions_per_ring {
            let angle_rad = 2.0 * std::f64::consts::PI * direction_index as f64 / config.seed_directions_per_ring as f64;
            seeds.push([centroid_xy_m[0] + radius_m * angle_rad.cos(), centroid_xy_m[1] + radius_m * angle_rad.sin()]);
        }
    }
    seeds
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneWaveBearing {
    pub azimuth_rad: f64,
    pub azimuth_std_rad: f64,
}

/// Horizontal slowness `w = u_xy / c` from `tau_ab = (p_b - p_a)_xy . w`.
pub fn plane_wave_bearing(sensors: &[PointNodeSensor], pairs: &[PointNodePairTdoa], information: &[Vec<f64>]) -> Option<PlaneWaveBearing> {
    let design: Vec<[f64; 2]> = pairs
        .iter()
        .map(|pair| {
            let a = sensors[pair.sensor_index_a].position_m;
            let b = sensors[pair.sensor_index_b].position_m;
            [b[0] - a[0], b[1] - a[1]]
        })
        .collect();
    let measured: Vec<f64> = pairs.iter().map(|pair| pair.arrival_difference_s).collect();
    let size = pairs.len();
    let mut normal = [[0.0; 2]; 2];
    let mut right_hand = [0.0; 2];
    for axis_row in 0..2 {
        let weighted: Vec<f64> = (0..size).map(|column| (0..size).map(|k| design[k][axis_row] * information[k][column]).sum()).collect();
        for axis_column in 0..2 {
            normal[axis_row][axis_column] = (0..size).map(|k| weighted[k] * design[k][axis_column]).sum();
        }
        right_hand[axis_row] = (0..size).map(|k| weighted[k] * measured[k]).sum();
    }
    let slowness_covariance = inverse_2x2(normal)?;
    let slowness = [
        slowness_covariance[0][0] * right_hand[0] + slowness_covariance[0][1] * right_hand[1],
        slowness_covariance[1][0] * right_hand[0] + slowness_covariance[1][1] * right_hand[1],
    ];
    let slowness_norm = slowness[0].hypot(slowness[1]);
    if !(slowness_norm > 0.0) {
        return None;
    }
    let tangential = [-slowness[1] / slowness_norm, slowness[0] / slowness_norm];
    let azimuth_variance = quadratic_form_2x2(slowness_covariance, tangential) / slowness_norm.powi(2);
    Some(PlaneWaveBearing { azimuth_rad: slowness[1].atan2(slowness[0]), azimuth_std_rad: azimuth_variance.max(0.0).sqrt() })
}

pub fn quadratic_form_2x2(matrix: Matrix2, vector: [f64; 2]) -> f64 {
    let left = [vector[0] * matrix[0][0] + vector[1] * matrix[1][0], vector[0] * matrix[0][1] + vector[1] * matrix[1][1]];
    left[0] * vector[0] + left[1] * vector[1]
}

pub fn wrapped_angle_difference_rad(first_rad: f64, second_rad: f64) -> f64 {
    (first_rad - second_rad).sin().atan2((first_rad - second_rad).cos()).abs()
}

pub fn polar_covariance_m2(azimuth_rad: f64, radial_std_m: f64, tangential_std_m: f64) -> Matrix2 {
    let radial = [azimuth_rad.cos(), azimuth_rad.sin()];
    let tangential = [-radial[1], radial[0]];
    let mut covariance = [[0.0; 2]; 2];
    for row in 0..2 {
        for column in 0..2 {
            covariance[row][column] = radial_std_m.powi(2) * radial[row] * radial[column] + tangential_std_m.powi(2) * tangential[row] * tangential[column];
        }
    }
    covariance
}
