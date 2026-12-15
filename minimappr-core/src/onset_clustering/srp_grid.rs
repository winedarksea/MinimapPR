//! Candidate grids and per-frame SRP for onset-frame localization.
//!
//! A direction grid (single compact array: only bearing is observable) and a
//! polar spatial grid (log rings x azimuth x elevation around the layout
//! centroid, a far-field ring, and per-node near-field shells) share one
//! evaluator. SRP sums every pair's full correlation curve at each candidate's
//! predicted lag (never per-pair argmax), so a reflective pair whose direct
//! path is its second peak still contributes the right evidence.
//!
//! Why not `srp_layout::polar_grid`: that grid is node-anchored with a
//! different ring/elevation layout; candidate indices and non-maximum
//! suppression order must match the reference Python implementation in the
//! MinimapPR repository exactly for its decisions to agree.


use super::config::OnsetClusteringConfig;
use super::cell_pooling::{add_pooled_pair_curve, centre_cell_half_steps, polar_cell_half_steps, CellHalfSteps};
use super::frame_correlation::PairCorrelationCurve;
use super::numeric::{arange, geomspace, median};
pub use super::srp_lag_tables::{GridLagTables, LagCache};

pub type Point3 = [f64; 3];

/// The far-field ring sits this many times beyond the farthest finite ring.
pub const FAR_FIELD_RING_MULTIPLIER: f64 = 10.0;
/// Elevation span (deg) of the spatial grid.
pub const SPATIAL_GRID_ELEVATION_MIN_DEG: f64 = -30.0;
pub const SPATIAL_GRID_ELEVATION_MAX_DEG: f64 = 60.0;
pub const EPSILON: f64 = 1e-12;
const FULL_CIRCLE_DEG: f64 = 360.0;
const QUARTER_CIRCLE_DEG: f64 = 90.0;

pub fn subtract(a: &Point3, b: &Point3) -> Point3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: &Point3, b: &Point3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn norm(a: &Point3) -> f64 {
    dot(a, a).sqrt()
}

pub fn distance(a: &Point3, b: &Point3) -> f64 {
    norm(&subtract(a, b))
}

pub fn add_scaled(origin: &Point3, direction: &Point3, scale: f64) -> Point3 {
    [
        origin[0] + direction[0] * scale,
        origin[1] + direction[1] * scale,
        origin[2] + direction[2] * scale,
    ]
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateGrid {
    pub points_m: Vec<Point3>,
    /// Unit vectors from the centroid.
    pub directions: Vec<Point3>,
    /// Distance from the centroid (the far range for a direction grid).
    pub ranges_m: Vec<f64>,
    pub centroid_m: Point3,
    pub is_direction_grid: bool,
    /// `max(ranges_m)`, cached (the far-field ring test).
    pub max_range_m: f64,
    /// Per point, its cell's half-steps; Some only when SRP pools over cells.
    pub cell_half_steps_m: Option<Vec<CellHalfSteps>>,
}

impl CandidateGrid {
    fn new(
        points_m: Vec<Point3>,
        directions: Vec<Point3>,
        ranges_m: Vec<f64>,
        centroid_m: Point3,
        is_direction_grid: bool,
    ) -> Self {
        let max_range_m = ranges_m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self {
            points_m,
            directions,
            ranges_m,
            centroid_m,
            is_direction_grid,
            max_range_m,
            cell_half_steps_m: None,
        }
    }
}

fn unit_directions(azimuth_step_deg: f64, elevations_deg: &[f64]) -> Vec<Point3> {
    let azimuths: Vec<f64> = arange(0.0, FULL_CIRCLE_DEG, azimuth_step_deg)
        .iter()
        .map(|deg| deg.to_radians())
        .collect();
    let mut rows = Vec::new();
    for elevation in elevations_deg.iter().map(|deg| deg.to_radians()) {
        if (elevation.abs() - std::f64::consts::FRAC_PI_2).abs() < EPSILON {
            rows.push([0.0, 0.0, elevation.signum()]);
            continue;
        }
        for azimuth in &azimuths {
            rows.push([
                elevation.cos() * azimuth.cos(),
                elevation.cos() * azimuth.sin(),
                elevation.sin(),
            ]);
        }
    }
    rows
}

pub fn build_direction_grid(
    centroid_m: Point3,
    azimuth_step_deg: f64,
    elevation_step_deg: f64,
    far_range_m: f64,
) -> CandidateGrid {
    let elevations = arange(
        -QUARTER_CIRCLE_DEG,
        QUARTER_CIRCLE_DEG + EPSILON,
        elevation_step_deg,
    );
    let directions = unit_directions(azimuth_step_deg, &elevations);
    let points = directions
        .iter()
        .map(|direction| add_scaled(&centroid_m, direction, far_range_m))
        .collect();
    let ranges = vec![far_range_m; directions.len()];
    CandidateGrid::new(points, directions, ranges, centroid_m, true)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialGridSettings {
    pub azimuth_step_deg: f64,
    pub elevation_step_deg: f64,
    pub min_range_m: f64,
    pub max_range_m: f64,
    pub ring_count: usize,
    /// Record each point's cell half-steps (cell-pooled SRP).
    pub record_cell_half_steps: bool,
}

impl SpatialGridSettings {
    pub fn from_config(config: &OnsetClusteringConfig) -> Self {
        Self {
            azimuth_step_deg: config.srp_azimuth_step_deg,
            elevation_step_deg: config.srp_elevation_step_deg,
            min_range_m: config.srp_grid_min_range_m,
            max_range_m: config.srp_grid_max_range_m,
            ring_count: config.srp_grid_ring_count,
            record_cell_half_steps: config.srp_pool_pair_curves_over_grid_cells,
        }
    }
}

impl Default for SpatialGridSettings {
    /// The [`OnsetClusteringConfig::default`] values.
    fn default() -> Self {
        Self::from_config(&OnsetClusteringConfig::default())
    }
}

pub fn build_spatial_grid(centroid_m: Point3, settings: &SpatialGridSettings) -> CandidateGrid {
    let elevations = arange(
        SPATIAL_GRID_ELEVATION_MIN_DEG,
        SPATIAL_GRID_ELEVATION_MAX_DEG + EPSILON,
        settings.elevation_step_deg,
    );
    let directions = unit_directions(settings.azimuth_step_deg, &elevations);
    let mut rings = geomspace(
        settings.min_range_m,
        settings.max_range_m,
        settings.ring_count.max(2),
    );
    rings.push(settings.max_range_m * FAR_FIELD_RING_MULTIPLIER);
    // The centroid itself (a bird inside a tight layout).
    let mut points = vec![centroid_m];
    let mut grid_directions = vec![[0.0, 0.0, 1.0]];
    let mut ranges = vec![0.0];
    for ring in &rings {
        for direction in &directions {
            points.push(add_scaled(&centroid_m, direction, *ring));
            grid_directions.push(*direction);
            ranges.push(*ring);
        }
    }
    let mut grid = CandidateGrid::new(points, grid_directions, ranges, centroid_m, false);
    if settings.record_cell_half_steps {
        grid.cell_half_steps_m = Some(spatial_grid_cell_half_steps(&rings, &directions, settings));
    }
    grid
}

/// Half-steps in `build_spatial_grid` point order. A ring cell reaches half
/// way to the farther of its finite neighbours; the far-field ring has no
/// finite outer neighbour and its inner gap is huge, so it gets no radial extent.
fn spatial_grid_cell_half_steps(
    rings: &[f64],
    directions: &[Point3],
    settings: &SpatialGridSettings,
) -> Vec<CellHalfSteps> {
    let mut half_steps = vec![centre_cell_half_steps(0.5 * settings.min_range_m)];
    for (ring_index, ring) in rings.iter().enumerate() {
        let is_far_field_ring = ring_index + 1 == rings.len();
        let inner_gap = if ring_index > 0 { ring - rings[ring_index - 1] } else { 0.0 };
        let outer_gap = if ring_index + 2 < rings.len() { rings[ring_index + 1] - ring } else { 0.0 };
        let radial_half_step = if is_far_field_ring { 0.0 } else { 0.5 * inner_gap.max(outer_gap) };
        for direction in directions {
            half_steps.push(polar_cell_half_steps(
                direction,
                *ring,
                radial_half_step,
                settings.azimuth_step_deg,
                settings.elevation_step_deg,
            ));
        }
    }
    half_steps
}

/// Add node near-field shells to a spatial grid (S-fixes). The ground prior
/// deliberately does not trim the grid: twins are folded after LM instead.
/// `extra_half_steps_m` is required exactly when the grid records cell half-steps.
pub fn augment_spatial_grid(
    grid: CandidateGrid,
    extra_points_m: &[Point3],
    extra_half_steps_m: Option<Vec<CellHalfSteps>>,
) -> CandidateGrid {
    let centroid = grid.centroid_m;
    let CandidateGrid {
        mut points_m,
        mut directions,
        mut ranges_m,
        mut cell_half_steps_m,
        ..
    } = grid;
    match (cell_half_steps_m.as_mut(), extra_half_steps_m) {
        (Some(steps), Some(extra)) => {
            assert_eq!(extra.len(), extra_points_m.len(), "one half-step triple per extra point");
            steps.extend(extra);
        }
        (None, None) => {}
        _ => panic!("cell half-steps must be given for both the grid and its extra points, or neither"),
    }
    for point in extra_points_m {
        let offset = subtract(point, &centroid);
        let range = norm(&offset);
        let scale = range.max(EPSILON);
        points_m.push(*point);
        directions.push([offset[0] / scale, offset[1] / scale, offset[2] / scale]);
        ranges_m.push(range);
    }
    let mut augmented = CandidateGrid::new(points_m, directions, ranges_m, centroid, false);
    augmented.cell_half_steps_m = cell_half_steps_m;
    augmented
}

/// Sum of pair curves (each weighted by its soft-SNR weight share) at every
/// candidate. `pool_over_cells` reads each curve's maximum over the lag
/// interval of the candidate's cell (spatial grids only; see `cell_pooling`).
pub fn steered_response_power(
    curves: &[PairCorrelationCurve],
    lag_cache: &mut LagCache<'_>,
    pool_over_cells: bool,
) -> Vec<f64> {
    let total_weight: f64 = curves.iter().map(|curve| curve.weight_sum).sum();
    if curves.is_empty() || total_weight <= 0.0 {
        return Vec::new();
    }
    if pool_over_cells && !lag_cache.grid().is_direction_grid {
        let mut power = vec![0.0; lag_cache.grid().points_m.len()];
        for curve in curves {
            let (lags, half_widths) = lag_cache.lags_and_cell_half_widths(&curve.sensor_a, &curve.sensor_b);
            add_pooled_pair_curve(&mut power, curve, curve.weight_sum / total_weight, lags, half_widths);
        }
        return power;
    }
    let mut power: Option<Vec<f64>> = None;
    for curve in curves {
        let share = curve.weight_sum / total_weight;
        let lags = lag_cache.lags(&curve.sensor_a, &curve.sensor_b);
        match power.as_mut() {
            None => {
                power = Some(
                    lags.iter()
                        .map(|lag| curve.value_at(*lag) * share)
                        .collect(),
                )
            }
            Some(sum) => {
                for (value, lag) in sum.iter_mut().zip(lags) {
                    *value += curve.value_at(*lag) * share;
                }
            }
        }
    }
    power.unwrap_or_default()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridPeak {
    pub point_index: usize,
    pub value: f64,
    /// `(peak - median) / peak` in [0, 1]: sharpness of the frame's map.
    pub contrast: f64,
}

pub fn angular_separation_deg(direction_a: &Point3, direction_b: &Point3) -> f64 {
    dot(direction_a, direction_b)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

pub fn spatial_cluster_radius_m(range_m: f64, radius_m: f64, range_fraction: f64) -> f64 {
    radius_m + range_fraction * range_m.max(0.0)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakPickingSettings {
    pub max_peaks: usize,
    pub min_relative_height: f64,
    pub suppression_radius_m: f64,
    pub suppression_range_fraction: f64,
    pub suppression_angle_deg: f64,
}

impl PeakPickingSettings {
    pub fn from_config(config: &OnsetClusteringConfig) -> Self {
        Self {
            max_peaks: config.srp_peaks_per_frame,
            min_relative_height: config.srp_peak_min_relative_height,
            suppression_radius_m: config.cluster_radius_m,
            suppression_range_fraction: config.cluster_range_fraction,
            suppression_angle_deg: config.cluster_angle_deg,
        }
    }
}

impl Default for PeakPickingSettings {
    /// The [`OnsetClusteringConfig::default`] values.
    fn default() -> Self {
        Self::from_config(&OnsetClusteringConfig::default())
    }
}

/// Greedy non-maximum suppression; peaks below `min_relative_height` x best stop it.
pub fn pick_frame_peaks(
    power: &[f64],
    grid: &CandidateGrid,
    settings: &PeakPickingSettings,
) -> Vec<GridPeak> {
    if power.is_empty() {
        return Vec::new();
    }
    let mut remaining = power.to_vec();
    let power_median = median(power);
    let cosine_limit = settings.suppression_angle_deg.to_radians().cos();
    let mut peaks = Vec::new();
    let mut best_value: Option<f64> = None;
    for _ in 0..settings.max_peaks.max(1) {
        let index = super::numeric::argmax(&remaining);
        let value = remaining[index];
        if !value.is_finite() || value <= 0.0 {
            break;
        }
        match best_value {
            None => best_value = Some(value),
            Some(best) if value < settings.min_relative_height * best => break,
            Some(_) => {}
        }
        peaks.push(GridPeak {
            point_index: index,
            value,
            contrast: ((value - power_median) / value).max(0.0),
        });
        let peak_direction = grid.directions[index];
        if grid.is_direction_grid {
            for (slot, direction) in remaining.iter_mut().zip(&grid.directions) {
                if dot(direction, &peak_direction) >= cosine_limit {
                    *slot = f64::NEG_INFINITY;
                }
            }
        } else {
            let radius = spatial_cluster_radius_m(
                grid.ranges_m[index],
                settings.suppression_radius_m,
                settings.suppression_range_fraction,
            );
            let peak_point = grid.points_m[index];
            let peak_on_far_ring = grid.ranges_m[index] >= grid.max_range_m - EPSILON;
            for (candidate, slot) in remaining.iter_mut().enumerate() {
                let within_radius = distance(&grid.points_m[candidate], &peak_point) <= radius;
                let same_far_ring = peak_on_far_ring
                    && grid.ranges_m[candidate] >= grid.max_range_m - EPSILON
                    && dot(&grid.directions[candidate], &peak_direction) >= cosine_limit;
                if within_radius || same_far_ring {
                    *slot = f64::NEG_INFINITY;
                }
            }
        }
    }
    peaks
}
