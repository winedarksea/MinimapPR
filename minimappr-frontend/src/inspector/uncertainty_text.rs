//! How far off a position may be, in words.

const METRES_PER_KILOMETRE: f64 = 1_000.0;

/// The shortest distance that one decimal can state.
const SHORTEST_STATED_METRES: f64 = 0.1;

pub fn distance_text(metres: f64) -> String {
    if metres >= METRES_PER_KILOMETRE {
        format!("{:.1} km", metres / METRES_PER_KILOMETRE)
    } else if metres < SHORTEST_STATED_METRES {
        // Never "0 m": no position is exact.
        format!("< {SHORTEST_STATED_METRES} m")
    } else if metres < 1.0 {
        format!("{metres:.1} m")
    } else {
        format!("{metres:.0} m")
    }
}

/// Standard deviation along the longest axis of the horizontal ellipse, the one the
/// map draws. `None` when the matrix does not describe an ellipse.
fn horizontal_deviation_m(covariance_m2: &[Vec<f64>]) -> Option<f64> {
    let [[east, east_north, ..], [_, north, ..], ..] = covariance_m2.iter().map(Vec::as_slice).collect::<Vec<_>>()[..]
    else {
        return None;
    };
    let longest_axis_variance = (east + north + ((east - north).powi(2) + 4.0 * east_north.powi(2)).sqrt()) / 2.0;
    usable_deviation_m(longest_axis_variance)
}

fn usable_deviation_m(variance_m2: f64) -> Option<f64> {
    (variance_m2.is_finite() && variance_m2 > 0.0).then(|| variance_m2.sqrt())
}

/// "Uncertainty ± 3 m · height ± 4 m (1 σ)", for a measured position only.
pub fn position_uncertainty_text(covariance_m2: Option<&Vec<Vec<f64>>>) -> String {
    let Some((covariance_m2, horizontal_m)) =
        covariance_m2.and_then(|covariance| Some((covariance, horizontal_deviation_m(covariance)?)))
    else {
        return "Uncertainty not recorded".to_string();
    };
    let height = covariance_m2
        .get(2)
        .and_then(|row| row.get(2))
        .and_then(|variance| usable_deviation_m(*variance))
        .map(|deviation_m| format!(" · height ± {}", distance_text(deviation_m)))
        .unwrap_or_default();
    format!("Uncertainty ± {}{height} (1 σ)", distance_text(horizontal_m))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_axis_counts_also_when_the_ellipse_is_turned() {
        let text = |matrix: Vec<Vec<f64>>| position_uncertainty_text(Some(&matrix));
        assert_eq!(
            text(vec![vec![4.0, 0.0, 0.0], vec![0.0, 9.0, 0.0], vec![0.0, 0.0, 16.0]]),
            "Uncertainty ± 3 m · height ± 4 m (1 σ)"
        );
        // Equal variances, fully correlated: all of it along the diagonal.
        assert_eq!(text(vec![vec![50.0, 50.0], vec![50.0, 50.0]]), "Uncertainty ± 10 m (1 σ)");
        assert_eq!(text(vec![vec![4.0e6, 0.0], vec![0.0, 1.0]]), "Uncertainty ± 2.0 km (1 σ)");
    }

    #[test]
    fn a_missing_or_impossible_matrix_is_not_a_small_uncertainty() {
        for matrix in [None, Some(vec![]), Some(vec![vec![0.0, 0.0], vec![0.0, 0.0]]), Some(vec![vec![f64::NAN, 0.0], vec![0.0, 1.0]])] {
            assert_eq!(position_uncertainty_text(matrix.as_ref()), "Uncertainty not recorded");
        }
    }
}
