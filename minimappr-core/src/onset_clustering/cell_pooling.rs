//! Cell-pooled SRP scoring (`OnsetClusteringConfig::srp_pool_pair_curves_over_grid_cells`).
//!
//! Each grid point stands for a polar cell. Point sampling reads a pair curve
//! at the point's own lag only, so a correlation peak narrower than the lag
//! step between neighbouring points (phone layouts: ~0.1-0.3 ms peaks against
//! ~0.8-1.9 ms steps) can fall between points and lose to a sidelobe. Pooling
//! scores each point with the curve's maximum over the lag interval its cell
//! spans, and the TDOA vote around a pooled seed searches that same interval.
//!
//! Why not `srp_layout`'s `max_coherence_over_interval` / `tdoa_interval_s`:
//! those work on f32 Catmull-Rom curves and a bounding-sphere Taylor bound;
//! these curves are f64 and linearly interpolated, and a per-axis bound over
//! the cell's own (radial, azimuth, elevation) half-steps is tighter.

use super::frame_correlation::PairCorrelationCurve;
use super::geometry_prior::NodeShellSettings;
use super::srp_grid::{dot, norm, subtract, Point3, EPSILON};

/// Displacements (metres) from a cell's centre point to its faces along the
/// radial, azimuth and elevation axes.
pub type CellHalfSteps = [Point3; 3];

/// Half-steps of a polar cell at `direction` x `range_m` about some origin.
pub fn polar_cell_half_steps(
    direction: &Point3,
    range_m: f64,
    radial_half_step_m: f64,
    azimuth_step_deg: f64,
    elevation_step_deg: f64,
) -> CellHalfSteps {
    let horizontal = (direction[0] * direction[0] + direction[1] * direction[1]).sqrt();
    let is_pole = horizontal <= EPSILON;
    // A pole point's cell is a cap: a disk of radius half an elevation step
    // in every horizontal direction. Two orthogonal horizontal axes of that
    // length bound it (their box contains the disk).
    let (azimuth_tangent, elevation_tangent) = if !is_pole {
        (
            [-direction[1] / horizontal, direction[0] / horizontal, 0.0],
            [
                -direction[2] * direction[0] / horizontal,
                -direction[2] * direction[1] / horizontal,
                horizontal,
            ],
        )
    } else {
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    };
    let elevation_half_m = range_m * (0.5 * elevation_step_deg).to_radians();
    let azimuth_half_m = if is_pole {
        elevation_half_m
    } else {
        range_m * horizontal * (0.5 * azimuth_step_deg).to_radians()
    };
    let scaled = |vector: &Point3, length: f64| [vector[0] * length, vector[1] * length, vector[2] * length];
    [
        scaled(direction, radial_half_step_m),
        scaled(&azimuth_tangent, azimuth_half_m),
        scaled(&elevation_tangent, elevation_half_m),
    ]
}

/// Half-steps of a cube cell centred on the layout centroid (no polar axes there).
pub fn centre_cell_half_steps(half_side_m: f64) -> CellHalfSteps {
    [[half_side_m, 0.0, 0.0], [0.0, half_side_m, 0.0], [0.0, 0.0, half_side_m]]
}

/// Ratio between consecutive geometric rings from `min_range_m` to `max_range_m`.
pub fn geometric_ring_ratio(min_range_m: f64, max_range_m: f64, ring_count: usize) -> f64 {
    if ring_count < 2 {
        return 1.0;
    }
    (max_range_m / min_range_m).powf(1.0 / (ring_count as f64 - 1.0))
}

/// Radial half-step of a ring cell on a geometric ring ladder of `ring_ratio`.
pub fn geometric_radial_half_step_m(range_m: f64, ring_ratio: f64) -> f64 {
    0.5 * range_m * (ring_ratio - 1.0)
}

/// Lag half-width (seconds) a cell spans for pair (a, b): the first-order
/// change of `(|x - b| - |x - a|) / c` summed over the cell's three axes.
pub fn pair_lag_half_width_s(
    point: &Point3,
    half_steps: &CellHalfSteps,
    position_a: &Point3,
    position_b: &Point3,
    sound_speed_mps: f64,
) -> f64 {
    let unit_from = |sensor: &Point3| {
        let offset = subtract(point, sensor);
        let length = norm(&offset).max(EPSILON);
        [offset[0] / length, offset[1] / length, offset[2] / length]
    };
    let gradient = subtract(&unit_from(position_b), &unit_from(position_a));
    half_steps.iter().map(|step| dot(&gradient, step).abs()).sum::<f64>() / sound_speed_mps
}

/// Half-steps of every node near-field shell point, in
/// `geometry_prior::node_near_field_points` order (node, ring, elevation, azimuth).
pub fn node_shell_cell_half_steps(
    node_centres_m: &[Point3],
    shell_points_m: &[Point3],
    settings: &NodeShellSettings,
) -> Vec<CellHalfSteps> {
    if shell_points_m.is_empty() {
        return Vec::new();
    }
    let points_per_node = shell_points_m.len() / node_centres_m.len();
    let ring_ratio = geometric_ring_ratio(settings.min_range_m, settings.max_range_m, settings.ring_count);
    shell_points_m
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let offset = subtract(point, &node_centres_m[index / points_per_node]);
            let range_m = norm(&offset).max(EPSILON);
            let direction = [offset[0] / range_m, offset[1] / range_m, offset[2] / range_m];
            polar_cell_half_steps(
                &direction,
                range_m,
                geometric_radial_half_step_m(range_m, ring_ratio),
                settings.azimuth_step_deg,
                settings.elevation_step_deg,
            )
        })
        .collect()
}

/// Sparse table: O(1) maximum over any run of a uniformly sampled curve.
pub struct CurveRangeMaximum {
    /// Level k holds, at i, the maximum of samples [i, i + 2^k).
    levels: Vec<Vec<f64>>,
    first_lag_s: f64,
    lag_step_s: f64,
}

impl CurveRangeMaximum {
    /// `lags_s` must be uniformly spaced (correlation curves are).
    pub fn new(lags_s: &[f64], values: &[f64]) -> Self {
        let mut levels = vec![values.to_vec()];
        let mut width = 1;
        while 2 * width <= values.len() {
            let previous = &levels[levels.len() - 1];
            let next = (0..=values.len() - 2 * width)
                .map(|index| previous[index].max(previous[index + width]))
                .collect();
            levels.push(next);
            width *= 2;
        }
        let lag_step_s = if lags_s.len() > 1 {
            (lags_s[lags_s.len() - 1] - lags_s[0]) / (lags_s.len() - 1) as f64
        } else {
            1.0
        };
        Self { levels, first_lag_s: lags_s[0], lag_step_s }
    }

    /// Largest sample with lag in [low, high]; None when no sample falls inside.
    pub fn maximum_between(&self, low_lag_s: f64, high_lag_s: f64) -> Option<f64> {
        let sample_count = self.levels[0].len() as i64;
        let first = (((low_lag_s - self.first_lag_s) / self.lag_step_s).ceil() as i64).max(0);
        let last = (((high_lag_s - self.first_lag_s) / self.lag_step_s).floor() as i64).min(sample_count - 1);
        if first > last {
            return None;
        }
        let (first, last) = (first as usize, last as usize);
        let level = (usize::BITS - 1 - (last - first + 1).leading_zeros()) as usize;
        let width = 1_usize << level;
        Some(self.levels[level][first].max(self.levels[level][last + 1 - width]))
    }
}

/// One pair curve's pooled contribution at every candidate. The point's own
/// interpolated value is kept as a floor: a cell narrower than one sample
/// step may hold no sample at all.
pub fn add_pooled_pair_curve(
    power: &mut [f64],
    curve: &PairCorrelationCurve,
    share: f64,
    lags_s: &[f64],
    lag_half_widths_s: &[f64],
) {
    let table = CurveRangeMaximum::new(&curve.lags_s, &curve.values);
    for ((value, lag), half_width) in power.iter_mut().zip(lags_s).zip(lag_half_widths_s) {
        let at_point = curve.value_at(*lag);
        let pooled = table
            .maximum_between(lag - half_width, lag + half_width)
            .map_or(at_point, |maximum| maximum.max(at_point));
        *value += pooled * share;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_maximum_matches_a_direct_scan() {
        let lags: Vec<f64> = (0..37).map(|index| -0.5 + index as f64 * 0.03).collect();
        let values: Vec<f64> = (0..37).map(|index| ((index * 7919) % 23) as f64).collect();
        let table = CurveRangeMaximum::new(&lags, &values);
        for first in 0..37 {
            for last in first..37 {
                let expected = values[first..=last].iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let pooled = table.maximum_between(lags[first] - 0.001, lags[last] + 0.001);
                assert_eq!(pooled, Some(expected), "samples {first}..={last}");
            }
        }
        assert_eq!(table.maximum_between(lags[3] + 0.005, lags[3] + 0.01), None);
    }

    #[test]
    fn pooled_fine_vote_stays_inside_the_cell() {
        // Envelope peak at the cell's upper edge (+1.0 ms); the strongest fine
        // sample lies just past it (+1.2 ms), within half a carrier period.
        let lags_s: Vec<f64> = (0..41).map(|index| (index as f64 - 20.0) * 1e-4).collect();
        let mut values = vec![0.1; 41];
        values[30] = 1.0;
        let mut fine_values = vec![0.0; 41];
        fine_values[32] = 0.9;
        fine_values[29] = 0.5;
        let curve = PairCorrelationCurve {
            sensor_a: "a".into(),
            sensor_b: "b".into(),
            lags_s,
            values,
            effective_bandwidth_hz: 100.0,
            used_envelope: true,
            weight_sum: 1.0,
            fine_values,
            centre_frequency_hz: 1_000.0,
        };
        let (lag_s, value) = curve.fine_peak_lag_in_cell(0.0, 1.0e-3 + 1e-9);
        assert!((lag_s - 0.9e-3).abs() < 1e-9 && value == 0.5, "{lag_s} {value}");
    }

    #[test]
    fn pole_cell_spans_both_horizontal_axes() {
        let half_steps = polar_cell_half_steps(&[0.0, 0.0, 1.0], 4.0, 0.5, 5.0, 10.0);
        let cap_radius_m = 4.0 * 5.0_f64.to_radians();
        assert!((norm(&half_steps[1]) - cap_radius_m).abs() < 1e-12);
        assert!((norm(&half_steps[2]) - cap_radius_m).abs() < 1e-12);
        assert!(dot(&half_steps[1], &half_steps[2]).abs() < 1e-12);
    }

    #[test]
    fn cell_lag_width_matches_a_finite_difference_along_one_axis() {
        let (sensor_a, sensor_b) = ([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        let point = [5.0, 20.0, 0.0];
        let step = [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let lag = |x: &Point3| (norm(&subtract(x, &sensor_b)) - norm(&subtract(x, &sensor_a))) / 343.0;
        let moved = [point[0] + 0.01, point[1], point[2]];
        let expected = (lag(&moved) - lag(&point)).abs();
        let width = pair_lag_half_width_s(&point, &step, &sensor_a, &sensor_b, 343.0);
        assert!((width - expected).abs() < 1e-3 * expected, "{width} vs {expected}");
    }
}
