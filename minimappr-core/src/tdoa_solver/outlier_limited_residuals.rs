//! How far a pair delay may miss before it stops pulling at full strength.
//!
//! The Cartesian solve first fits plain least squares. If that leaves a
//! weighted residual beyond the outlier scale, it refits with a soft-L1 loss,
//! where a residual well over the scale counts only in proportion to its size.
//! Until 2026-12-25 the soft-L1 scale was 1 s on residuals of microseconds, so
//! a wrong cross-node peak set the position on its own. Why 100 us, and the
//! evidence: Python `core/tdoa_outlier_loss.py`, which this mirrors.

use nalgebra::{DMatrix, DVector, Vector3};

use super::levenberg_marquardt_driver::PositionResidualModel;

/// Settings `localization_tdoa_outlier_scale_seconds` default.
pub const DEFAULT_TDOA_OUTLIER_SCALE_S: f64 = 100.0e-6;

/// Whether the refit is needed; a scale of 0 turns it off.
pub(super) fn has_outlier(residuals_s: &DVector<f64>, outlier_scale_s: f64) -> bool {
    outlier_scale_s > 0.0 && residuals_s.iter().any(|residual| residual.abs() > outlier_scale_s)
}

/// A model divided by the loss scale, so the `f_scale = 1` TRF port sees the
/// residuals SciPy scales internally.
pub(super) struct LossScaledModel<'model> {
    pub model: &'model dyn PositionResidualModel,
    pub loss_scale_s: f64,
}

impl PositionResidualModel for LossScaledModel<'_> {
    fn residuals(&self, position_m: &Vector3<f64>) -> DVector<f64> {
        self.model.residuals(position_m) / self.loss_scale_s
    }

    fn jacobian(&self, position_m: &Vector3<f64>) -> DMatrix<f64> {
        self.model.jacobian(position_m) / self.loss_scale_s
    }
}

/// Residuals whose sum of squares is the soft-L1 cost, for the steps that
/// compare or search on a plain sum of squares.
pub(super) struct OutlierLimitedModel<'model> {
    pub model: &'model dyn PositionResidualModel,
    pub outlier_scale_s: f64,
}

impl OutlierLimitedModel<'_> {
    /// `sqrt(1 + (r / scale)^2)`.
    fn growth(&self, residual: f64) -> f64 {
        let ratio = residual / self.outlier_scale_s;
        (1.0 + ratio * ratio).sqrt()
    }
}

impl PositionResidualModel for OutlierLimitedModel<'_> {
    fn residuals(&self, position_m: &Vector3<f64>) -> DVector<f64> {
        // scale * sqrt(2 (growth - 1)), written so that a small residual keeps its digits.
        self.model.residuals(position_m).map(|residual| residual * (2.0 / (self.growth(residual) + 1.0)).sqrt())
    }

    fn jacobian(&self, position_m: &Vector3<f64>) -> DMatrix<f64> {
        let mut jacobian = self.model.jacobian(position_m);
        for (row, residual) in self.model.residuals(position_m).iter().enumerate() {
            let growth = self.growth(*residual);
            // d(limited)/d(residual) = residual / (growth * limited).
            jacobian
                .row_mut(row)
                .scale_mut(((growth + 1.0) / 2.0).sqrt() / growth);
        }
        jacobian
    }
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
        let limited = OutlierLimitedModel {
            model: &OneRow,
            outlier_scale_s: 1.0e-4,
        };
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
    fn only_a_row_beyond_the_scale_asks_for_the_refit() {
        let residuals = DVector::from_vec(vec![2.0e-5, -3.0e-4]);
        assert!(has_outlier(&residuals, 1.0e-4));
        assert!(!has_outlier(&residuals, 1.0e-3));
        assert!(!has_outlier(&residuals, 0.0));
    }
}
