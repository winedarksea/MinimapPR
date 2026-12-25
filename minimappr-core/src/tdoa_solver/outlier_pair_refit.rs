//! Leave wrong pair delays out of the Cartesian solve.
//!
//! Each pair gets its own limit from the errors an honest delay can have; if the
//! least-squares fix breaks one, a soft-L1 fit at the (much tighter) outlier scale
//! shows which pairs are wrong, and least squares runs again on the rest. Minima
//! inside the range envelope come first. Why, and the evidence: Python
//! `core/tdoa_outlier_refit.py`, which this mirrors.

use std::collections::BTreeSet;

use nalgebra::{DMatrix, DVector, Vector3};

use super::cartesian_tdoa_solve::{CartesianTdoaSolveRequest, NodePositionUncertainty};
use super::levenberg_marquardt_driver::PositionResidualModel;
use super::measurement_types::PairTdoaMeasurement;

/// Settings `localization_tdoa_outlier_scale_seconds` default.
pub const DEFAULT_TDOA_OUTLIER_SCALE_S: f64 = 100.0e-6;
/// Settings `localization_sound_speed_uncertainty_fraction` default.
pub const DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION: f64 = 0.01;
const OUTLIER_LIMIT_SIGMAS: f64 = 3.0;
/// Fewer joined sensors than this leave the position undetermined.
const MINIMUM_JOINED_SENSORS: usize = 4;
/// Least-squares minima closer than this lead to the same refit.
const DISTINCT_START_SEPARATION_M: f64 = 0.01;

/// How a refit treats the pair rows. The rows after them (priors, constraints) are
/// never limited or dropped.
pub(super) enum PairRowTreatment {
    /// Squares sum to the soft-L1 cost at this scale (s).
    Limited(f64),
    /// `false` = the pair is left out.
    Kept(Vec<bool>),
}

pub(super) struct TreatedPairsModel<'model> {
    pub model: &'model dyn PositionResidualModel,
    pub treatment: PairRowTreatment,
    pub pair_count: usize,
}

impl TreatedPairsModel<'_> {
    /// A pair left out says nothing about the position, so the stated region must not
    /// count it as information.
    pub fn clear_left_out_rows(&self, jacobian: &mut DMatrix<f64>) {
        if let PairRowTreatment::Kept(kept) = &self.treatment {
            for (row, _) in kept.iter().enumerate().filter(|(_, kept)| !**kept) {
                jacobian.row_mut(row).fill(0.0);
            }
        }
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
        for row in 0..self.pair_count {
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
        for row in 0..self.pair_count {
            let slope = match &self.treatment {
                // d(limited)/d(residual) = residual / (growth * limited).
                PairRowTreatment::Limited(scale_s) => {
                    let growth = limited_growth(residuals[row], *scale_s);
                    ((growth + 1.0) / 2.0).sqrt() / growth
                }
                PairRowTreatment::Kept(kept) => f64::from(u8::from(kept[row])),
            };
            jacobian.row_mut(row).scale_mut(slope);
        }
        jacobian
    }
}

/// Each pair's limit, multiplied by the root of its weight like its residual.
fn weighted_pair_limits_s(request: &CartesianTdoaSolveRequest, sample_time_std_s: f64) -> Vec<f64> {
    let limit_s = |row: &PairTdoaMeasurement| {
        let baseline_m = (request.sensor_positions[&row.sensor_a] - request.sensor_positions[&row.sensor_b]).norm();
        let path_std_m = (baseline_m * request.sound_speed_uncertainty_fraction)
            .hypot(pair_position_std_m(row, request.node_position_uncertainty.as_ref()));
        let root_weight = row.weight.sqrt();
        // The weight is (sample time / timing std)^2, so the weighted timing std is the sample time.
        let weighted_std_s = sample_time_std_s.hypot(root_weight * path_std_m / request.sound_speed_mps);
        (root_weight * request.tdoa_outlier_scale_s).hypot(OUTLIER_LIMIT_SIGMAS * weighted_std_s)
    };
    request.measurements.iter().map(limit_s).collect()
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

/// The model the fix must minimise when a pair of the least-squares fix is beyond its
/// limit, and that fix; `None` when the least-squares fix stands. `refine` returns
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
) -> Option<(TreatedPairsModel<'model>, Vector3<f64>)> {
    let pair_count = request.measurements.len();
    if request.tdoa_outlier_scale_s <= 0.0 || pair_count == 0 {
        return None;
    }
    let limits_s = weighted_pair_limits_s(request, sample_time_std_s);
    let within_limits = |position_m: &Vector3<f64>| -> Vec<bool> {
        let residuals = model.residuals(position_m);
        limits_s.iter().enumerate().map(|(row, limit_s)| residuals[row].abs() <= *limit_s).collect()
    };
    if within_limits(best_position_m).iter().all(|within| *within) {
        return None;
    }
    let treated = |treatment| TreatedPairsModel { model, treatment, pair_count };
    let limited_model = treated(PairRowTreatment::Limited(request.tdoa_outlier_scale_s));
    let mut starts_m: Vec<Vector3<f64>> = Vec::new();
    for position_m in least_squares_positions_m {
        if starts_m.iter().all(|start_m| (position_m - start_m).norm() > DISTINCT_START_SEPARATION_M) {
            starts_m.push(position_m);
        }
    }
    let beyond_envelope = |position_m: &Vector3<f64>| {
        request.far_field_max_range_m.is_some_and(|maximum_m| (position_m - centroid_m).norm() > maximum_m)
    };
    let best_fit = |refit_model: &dyn PositionResidualModel, starts_m: &[Vector3<f64>]| {
        starts_m
            .iter()
            .filter_map(|start_m| refine(refit_model, *start_m))
            .min_by(|(cost_a, a), (cost_b, b)| {
                beyond_envelope(a).cmp(&beyond_envelope(b)).then(cost_a.total_cmp(cost_b))
            })
            .map(|(_, position_m)| position_m)
    };
    let limited_position_m = best_fit(&limited_model, &starts_m)?;
    let kept = within_limits(&limited_position_m);
    if kept.iter().all(|kept| *kept) {
        return None;
    }
    if !kept_pairs_join_enough_sensors(request, &kept) {
        return Some((limited_model, limited_position_m));
    }
    let kept_model = treated(PairRowTreatment::Kept(kept));
    starts_m.insert(0, limited_position_m);
    match best_fit(&kept_model, &starts_m) {
        Some(position_m) => Some((kept_model, position_m)),
        None => Some((limited_model, limited_position_m)),
    }
}

fn kept_pairs_join_enough_sensors(request: &CartesianTdoaSolveRequest, kept: &[bool]) -> bool {
    let mut joined_sets: Vec<BTreeSet<&str>> = Vec::new();
    for (row, _) in request.measurements.iter().zip(kept).filter(|(_, kept)| **kept) {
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
    let largest = joined_sets.iter().map(BTreeSet::len).max().unwrap_or(0);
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
        let limited = TreatedPairsModel { model: &OneRow, treatment: PairRowTreatment::Limited(1.0e-4), pair_count: 1 };
        for residual in [1.0e-9, 3.0e-5, -1.0e-4, 2.0e-2] {
            let at = |x: f64| limited.residuals(&Vector3::new(x, 0.0, 0.0))[0];
            let ratio: f64 = residual / 1.0e-4;
            let soft_l1 = 2.0 * 1.0e-8 * ((1.0 + ratio * ratio).sqrt() - 1.0);
            assert!((at(residual).powi(2) - soft_l1).abs() <= 1.0e-6 * soft_l1 + 1.0e-24);
            let step = residual.abs() * 1.0e-4;
            let numeric = (at(residual + step) - at(residual - step)) / (2.0 * step);
            let analytic = limited.jacobian(&Vector3::new(residual, 0.0, 0.0))[(0, 0)];
            assert!((numeric - analytic).abs() < 1.0e-6, "{residual}: {numeric} vs {analytic}");
        }
    }

    #[test]
    fn a_fix_is_not_left_to_three_nodes() {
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
        let request = CartesianTdoaSolveRequest::with_defaults(
            sensors.iter().enumerate().map(|(index, m)| (id(index), Vector3::from(*m))).collect(),
            measurements,
            343.0,
            48_000,
            4,
            id(0),
            Default::default(),
        );
        // Rows 01 02 03 12 13 23: without n3 three nodes are left; one of its pairs joins it again.
        assert!(!kept_pairs_join_enough_sensors(&request, &[true, true, false, true, false, false]));
        assert!(kept_pairs_join_enough_sensors(&request, &[true, true, false, true, false, true]));
    }
}
