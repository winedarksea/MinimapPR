//! Leave wrong pair delays out of the Cartesian solve.
//!
//! Each pair gets its own limit from the errors an honest delay can have; if the
//! least-squares fix breaks one, a soft-L1 fit at one sigma shows which pairs are
//! wrong, and least squares runs again on the rest. Both refits weigh each pair by its
//! whole sigma; the request's weights hold only the timing part. Minima with a range
//! come first; if the kept pairs have none, they measure a bearing only. Why, and the
//! evidence: Python `core/tdoa_outlier_refit.py`, which this mirrors.

use std::collections::BTreeSet;

use nalgebra::{DMatrix, DVector, Vector3};

use super::cartesian_tdoa_solve::{CartesianTdoaSolveRequest, NodePositionUncertainty};
use super::levenberg_marquardt_driver::PositionResidualModel;
use super::measurement_types::PairTdoaMeasurement;
use crate::onset_clustering::tdoa_votes::solve_reference_tdoas;

/// Settings `localization_tdoa_outlier_scale_seconds` default: off.
pub const DEFAULT_TDOA_OUTLIER_SCALE_S: f64 = 0.0;
/// Settings `localization_sound_speed_uncertainty_fraction` default.
pub const DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION: f64 = 0.01;
const OUTLIER_LIMIT_SIGMAS: f64 = 3.0;
/// Fewer joined sensors than this leave the position undetermined.
const MINIMUM_JOINED_SENSORS: usize = 4;
/// Least-squares minima closer than this lead to the same refit.
const DISTINCT_START_SEPARATION_M: f64 = 0.01;
const DISTANCE_EPSILON_M: f64 = 1.0e-12;

/// How a refit treats the pair rows. The rows after them (priors, constraints) are
/// never limited or dropped.
pub(super) enum PairRowTreatment {
    /// Squares sum to the soft-L1 cost at this scale (s) of the refit's own rows.
    Limited(f64),
    /// `false` = the pair is left out.
    Kept(Vec<bool>),
}

pub(super) struct TreatedPairsModel<'model> {
    pub model: &'model dyn PositionResidualModel,
    pub treatment: PairRowTreatment,
    /// Per pair: gives its row the same sigma (one sample time) as every other.
    pub row_factors: Vec<f64>,
}

pub(super) struct OutlierRefit<'model> {
    /// What the radial range search must minimise, or it would undo the refit.
    pub model: TreatedPairsModel<'model>,
    pub position_m: Vector3<f64>,
    /// `false` when no minimum has a range: only the direction counts.
    pub range_is_measured: bool,
}

impl OutlierRefit<'_> {
    /// The request without the pairs left out: they say nothing about the position, so
    /// the stated region must not count them. `None` when all are kept.
    pub fn informative_request(&self, request: &CartesianTdoaSolveRequest) -> Option<CartesianTdoaSolveRequest> {
        let PairRowTreatment::Kept(kept) = &self.model.treatment else {
            return None;
        };
        let mut informative = request.clone();
        let mut row_is_kept = kept.iter();
        informative.measurements.retain(|_| *row_is_kept.next().expect("one flag per pair"));
        let first_sensor = informative.measurements.first()?.sensor_a.clone();
        let joined_sets = joined_sensor_sets(informative.measurements.iter());
        if !joined_sets.iter().any(|joined| joined.contains(request.reference_sensor.as_str())) {
            informative.reference_sensor = first_sensor;
        }
        // Another group of sensors has no delay to the reference; least squares would invent one.
        let joined = joined_sets.iter().find(|joined| joined.contains(informative.reference_sensor.as_str()))?;
        let joined_measurements: Vec<PairTdoaMeasurement> = informative
            .measurements
            .iter()
            .filter(|row| joined.contains(row.sensor_a.as_str()))
            .cloned()
            .collect();
        let joined_sensors: Vec<String> = joined.iter().map(|sensor| sensor.to_string()).collect();
        informative.reference_tdoa_s = solve_reference_tdoas(&joined_measurements, &joined_sensors, &informative.reference_sensor);
        Some(informative)
    }
}

/// `sqrt(1 + (r / scale)^2)`.
fn limited_growth(residual_s: f64, scale_s: f64) -> f64 {
    let ratio = residual_s / scale_s;
    (1.0 + ratio * ratio).sqrt()
}

impl PositionResidualModel for TreatedPairsModel<'_> {
    fn residuals(&self, position_m: &Vector3<f64>) -> DVector<f64> {
        let mut residuals = self.model.residuals(position_m);
        for (row, row_factor) in self.row_factors.iter().enumerate() {
            residuals[row] *= row_factor;
            residuals[row] *= match &self.treatment {
                // Written so that a small residual keeps its digits.
                PairRowTreatment::Limited(scale_s) => (2.0 / (limited_growth(residuals[row], *scale_s) + 1.0)).sqrt(),
                PairRowTreatment::Kept(kept) => f64::from(u8::from(kept[row])),
            };
        }
        residuals
    }

    fn jacobian(&self, position_m: &Vector3<f64>) -> DMatrix<f64> {
        let mut jacobian = self.model.jacobian(position_m);
        let residuals = self.model.residuals(position_m);
        for (row, row_factor) in self.row_factors.iter().enumerate() {
            let slope = match &self.treatment {
                // d(limited)/d(residual) = residual / (growth * limited).
                PairRowTreatment::Limited(scale_s) => {
                    let growth = limited_growth(residuals[row] * row_factor, *scale_s);
                    ((growth + 1.0) / 2.0).sqrt() / growth
                }
                PairRowTreatment::Kept(kept) => f64::from(u8::from(kept[row])),
            };
            jacobian.row_mut(row).scale_mut(slope * row_factor);
        }
        jacobian
    }
}

/// Each pair's sigma, multiplied by the root of its weight like its residual.
fn weighted_pair_stds_s(request: &CartesianTdoaSolveRequest, sample_time_std_s: f64) -> Vec<f64> {
    let weighted_std_s = |row: &PairTdoaMeasurement| {
        let baseline_m = (request.sensor_positions[&row.sensor_a] - request.sensor_positions[&row.sensor_b]).norm();
        let path_std_m = (baseline_m * request.sound_speed_uncertainty_fraction)
            .hypot(pair_position_std_m(row, request.node_position_uncertainty.as_ref()));
        // The weight is (sample time / timing std)^2, so the weighted timing std is the sample time.
        sample_time_std_s.hypot(row.weight.sqrt() * path_std_m / request.sound_speed_mps)
    };
    request.measurements.iter().map(weighted_std_s).collect()
}

fn pair_position_std_m(row: &PairTdoaMeasurement, uncertainty: Option<&NodePositionUncertainty>) -> f64 {
    let Some(uncertainty) = uncertainty else {
        return 0.0;
    };
    let node_a = uncertainty.sensor_node_ids.get(&row.sensor_a);
    let node_b = uncertainty.sensor_node_ids.get(&row.sensor_b);
    if node_a.is_some() && node_a == node_b {
        return 0.0; // the node's sensors are off by the same shift
    }
    let std_m = |node: Option<&String>| node.and_then(|id| uncertainty.node_position_std_m.get(id)).copied().unwrap_or(0.0);
    std_m(node_a).hypot(std_m(node_b))
}

/// The refit when a pair of the least-squares fix is beyond its limit; `None` when
/// the least-squares fix stands. `refine` returns
/// `(cost, position)`; it starts from the least-squares minima, because from a distant
/// start the loss is so flat that it stops short of a far source.
pub(super) fn refit_without_outlier_pairs<'model>(
    request: &CartesianTdoaSolveRequest,
    model: &'model dyn PositionResidualModel,
    least_squares_positions_m: impl Iterator<Item = Vector3<f64>>,
    best_position_m: &Vector3<f64>,
    centroid_m: &Vector3<f64>,
    sample_time_std_s: f64,
    refine: impl Fn(&dyn PositionResidualModel, Vector3<f64>) -> Option<(f64, Vector3<f64>)>,
) -> Option<OutlierRefit<'model>> {
    if request.tdoa_outlier_scale_s <= 0.0 || request.measurements.is_empty() {
        return None;
    }
    let stds_s = weighted_pair_stds_s(request, sample_time_std_s);
    let limits_s: Vec<f64> = request
        .measurements
        .iter()
        .zip(&stds_s)
        .map(|(row, std_s)| (row.weight.sqrt() * request.tdoa_outlier_scale_s).hypot(OUTLIER_LIMIT_SIGMAS * std_s))
        .collect();
    let within_limits = |position_m: &Vector3<f64>| -> Vec<bool> {
        let residuals = model.residuals(position_m);
        limits_s.iter().enumerate().map(|(row, limit_s)| residuals[row].abs() <= *limit_s).collect()
    };
    if within_limits(best_position_m).iter().all(|within| *within) {
        return None;
    }
    let row_factors: Vec<f64> = stds_s.iter().map(|std_s| sample_time_std_s / std_s).collect();
    let treated = |treatment| TreatedPairsModel { model, treatment, row_factors: row_factors.clone() };
    let limited_model = treated(PairRowTreatment::Limited(sample_time_std_s));
    let mut starts_m: Vec<Vector3<f64>> = Vec::new();
    for position_m in least_squares_positions_m {
        if starts_m.iter().all(|start_m| (position_m - start_m).norm() > DISTINCT_START_SEPARATION_M) {
            starts_m.push(position_m);
        }
    }
    let network_size_m =
        request.sensor_positions.values().map(|position_m| (position_m - centroid_m).norm()).fold(0.0, f64::max);
    let measures_no_range = |refit_model: &dyn PositionResidualModel, position_m: &Vector3<f64>| {
        let Some(maximum_range_m) = request.far_field_max_range_m else {
            return false;
        };
        let offset_m = position_m - centroid_m;
        let range_m = offset_m.norm();
        if range_m > maximum_range_m {
            return true;
        }
        // On its way to infinity a fit can stop anywhere along the flat valley. A row's sigma
        // is one sample time, so that over the rows' radial slope is the sigma of the range.
        let radial_slope = (refit_model.jacobian(position_m) * offset_m).norm() / range_m.max(DISTANCE_EPSILON_M);
        radial_slope * range_m.max(network_size_m) <= sample_time_std_s
    };
    let best_fit = |refit_model: &dyn PositionResidualModel, starts_m: &[Vector3<f64>]| {
        starts_m
            .iter()
            .filter_map(|start_m| refine(refit_model, *start_m))
            .map(|(cost, position_m)| (measures_no_range(refit_model, &position_m), cost, position_m))
            .min_by(|(no_range_a, cost_a, _), (no_range_b, cost_b, _)| {
                no_range_a.cmp(no_range_b).then(cost_a.total_cmp(cost_b))
            })
            .map(|(no_range, _, position_m)| (position_m, !no_range))
    };
    let (limited_position_m, limited_has_range) = best_fit(&limited_model, &starts_m)?;
    let kept = within_limits(&limited_position_m);
    if kept.iter().all(|kept| *kept) {
        return None;
    }
    // With too few honest pairs for a bearing, a source at infinity says nothing: keep the least-squares fix.
    let limited_refit = move || {
        limited_has_range.then_some(OutlierRefit { model: limited_model, position_m: limited_position_m, range_is_measured: true })
    };
    if !kept_pairs_join_enough_sensors(request, &kept) {
        return limited_refit();
    }
    let kept_model = treated(PairRowTreatment::Kept(kept));
    starts_m.insert(0, limited_position_m);
    match best_fit(&kept_model, &starts_m) {
        Some((position_m, range_is_measured)) => Some(OutlierRefit { model: kept_model, position_m, range_is_measured }),
        None => limited_refit(),
    }
}

/// The sensors in groups; the pairs join no sensor of one to another.
fn joined_sensor_sets<'row>(rows: impl Iterator<Item = &'row PairTdoaMeasurement>) -> Vec<BTreeSet<&'row str>> {
    let mut joined_sets: Vec<BTreeSet<&str>> = Vec::new();
    for row in rows {
        let mut joined = BTreeSet::from([row.sensor_a.as_str(), row.sensor_b.as_str()]);
        joined_sets.retain(|other| {
            let separate = joined.is_disjoint(other);
            if !separate {
                joined.extend(other);
            }
            separate
        });
        joined_sets.push(joined);
    }
    joined_sets
}

fn kept_pairs_join_enough_sensors(request: &CartesianTdoaSolveRequest, kept: &[bool]) -> bool {
    let kept_rows = request.measurements.iter().zip(kept).filter(|(_, kept)| **kept).map(|(row, _)| row);
    let largest = joined_sensor_sets(kept_rows).iter().map(BTreeSet::len).max().unwrap_or(0);
    largest >= MINIMUM_JOINED_SENSORS.min(request.sensor_positions.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OneRow;

    impl PositionResidualModel for OneRow {
        fn residuals(&self, position_m: &Vector3<f64>) -> DVector<f64> {
            DVector::from_element(1, position_m.x)
        }
        fn jacobian(&self, _position_m: &Vector3<f64>) -> DMatrix<f64> {
            DMatrix::from_row_slice(1, 3, &[1.0, 0.0, 0.0])
        }
    }

    #[test]
    fn squares_sum_to_the_soft_l1_cost_and_the_jacobian_matches() {
        let limited = TreatedPairsModel { model: &OneRow, treatment: PairRowTreatment::Limited(1.0e-4), row_factors: vec![0.5] };
        for residual in [1.0e-9, 3.0e-5, -1.0e-4, 2.0e-2] {
            let at = |x: f64| limited.residuals(&Vector3::new(x, 0.0, 0.0))[0];
            let ratio: f64 = 0.5 * residual / 1.0e-4;
            let soft_l1 = 2.0 * 1.0e-8 * ((1.0 + ratio * ratio).sqrt() - 1.0);
            assert!((at(residual).powi(2) - soft_l1).abs() <= 1.0e-6 * soft_l1 + 1.0e-24);
            let step = residual.abs() * 1.0e-4;
            let numeric = (at(residual + step) - at(residual - step)) / (2.0 * step);
            let analytic = limited.jacobian(&Vector3::new(residual, 0.0, 0.0))[(0, 0)];
            assert!((numeric - analytic).abs() < 1.0e-6, "{residual}: {numeric} vs {analytic}");
        }
    }

    /// Pairs 01 02 03 12 13 23.
    fn four_node_request() -> CartesianTdoaSolveRequest {
        let sensors = [[0.0, 0.0, 1.5], [90.0, 5.0, 4.0], [80.0, 95.0, 2.0], [-5.0, 85.0, 5.0]];
        let id = |index: usize| format!("n{index}");
        let measurements = (0..4)
            .flat_map(|a| (a + 1..4).map(move |b| (a, b)))
            .map(|(a, b)| PairTdoaMeasurement {
                sensor_a: id(a),
                sensor_b: id(b),
                tdoa_seconds: 0.0,
                correlation_peak: 0.8,
                weight: 0.8,
            })
            .collect();
        CartesianTdoaSolveRequest::with_defaults(
            sensors.iter().enumerate().map(|(index, m)| (id(index), Vector3::from(*m))).collect(),
            measurements,
            343.0,
            48_000,
            4,
            id(0),
            Default::default(),
        )
    }

    fn refit_keeping<'model>(model: &'model OneRow, kept: &[bool]) -> OutlierRefit<'model> {
        OutlierRefit {
            model: TreatedPairsModel { model, treatment: PairRowTreatment::Kept(kept.to_vec()), row_factors: vec![1.0; kept.len()] },
            position_m: Vector3::zeros(),
            range_is_measured: true,
        }
    }

    #[test]
    fn the_stated_region_sees_only_the_kept_pairs() {
        let mut request = four_node_request();
        // Arrivals 0, 10, 20 and 30 ms; pair 12 is 50 ms off.
        for (row, delay_ms) in [-10.0, -20.0, -30.0, -10.0 + 50.0, -20.0, -10.0].into_iter().enumerate() {
            request.measurements[row].tdoa_seconds = delay_ms * 1.0e-3;
        }
        let informative =
            refit_keeping(&OneRow, &[true, true, true, false, true, true]).informative_request(&request).unwrap();
        assert_eq!(informative.measurements.len(), 5);
        assert_eq!(informative.reference_sensor, "n0");
        for (sensor, arrival_s) in [("n1", 0.01), ("n2", 0.02), ("n3", 0.03)] {
            assert!((informative.reference_tdoa_s[sensor] - arrival_s).abs() < 1.0e-9, "{sensor}");
        }
    }

    #[test]
    fn a_reference_without_kept_pairs_is_replaced() {
        let informative =
            refit_keeping(&OneRow, &[false, false, false, true, true, true]).informative_request(&four_node_request()).unwrap();
        assert_eq!(informative.reference_sensor, "n1");
        assert_eq!(informative.reference_tdoa_s.keys().collect::<Vec<_>>(), ["n2", "n3"]);
    }

    #[test]
    fn a_fix_is_not_left_to_three_nodes() {
        let request = four_node_request();
        // Rows 01 02 03 12 13 23: without n3 three nodes are left; one of its pairs joins it again.
        assert!(!kept_pairs_join_enough_sensors(&request, &[true, true, false, true, false, false]));
        assert!(kept_pairs_join_enough_sensors(&request, &[true, true, false, true, false, true]));
    }
}
