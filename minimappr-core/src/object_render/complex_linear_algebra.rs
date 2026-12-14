//! Small dense complex linear algebra for the per-bin LCMV math (M <= ~8).
//!
//! Matrices are row-major `Vec<Complex64>`. Gauss-Jordan with partial
//! pivoting mirrors LAPACK `getrf`/`getrs` (what NumPy's `np.linalg.inv` /
//! `solve` call): a matrix is reported singular only on an exactly zero (or
//! non-finite) pivot, so this crate and the NumPy-based reference
//! implementation fail on the same inputs.

use num_complex::Complex64;

/// Raised when a pivot is exactly zero or non-finite.
#[derive(Debug, Clone, PartialEq)]
pub struct SingularMatrixError {
    pub dimension: usize,
}

impl std::fmt::Display for SingularMatrixError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{0}x{0} complex matrix is singular", self.dimension)
    }
}

impl std::error::Error for SingularMatrixError {}

/// Solve `A X = B` for `X` (`A` is n x n, `B` is n x rhs_columns, both row-major).
pub fn solve_complex_linear_system(
    matrix: &[Complex64],
    right_hand_side: &[Complex64],
    dimension: usize,
    rhs_columns: usize,
) -> Result<Vec<Complex64>, SingularMatrixError> {
    assert_eq!(matrix.len(), dimension * dimension, "matrix must be n x n");
    assert_eq!(right_hand_side.len(), dimension * rhs_columns, "rhs must be n x k");
    let mut left = matrix.to_vec();
    let mut right = right_hand_side.to_vec();
    for pivot_column in 0..dimension {
        let pivot_row = (pivot_column..dimension)
            .max_by(|&first, &second| {
                left[first * dimension + pivot_column]
                    .norm()
                    .total_cmp(&left[second * dimension + pivot_column].norm())
            })
            .expect("non-empty pivot range");
        let pivot = left[pivot_row * dimension + pivot_column];
        if pivot.norm() == 0.0 || !pivot.is_finite() {
            return Err(SingularMatrixError { dimension });
        }
        if pivot_row != pivot_column {
            for column in 0..dimension {
                left.swap(pivot_row * dimension + column, pivot_column * dimension + column);
            }
            for column in 0..rhs_columns {
                right.swap(pivot_row * rhs_columns + column, pivot_column * rhs_columns + column);
            }
        }
        let inverse_pivot = Complex64::new(1.0, 0.0) / pivot;
        for column in 0..dimension {
            left[pivot_column * dimension + column] *= inverse_pivot;
        }
        for column in 0..rhs_columns {
            right[pivot_column * rhs_columns + column] *= inverse_pivot;
        }
        for row in 0..dimension {
            if row == pivot_column {
                continue;
            }
            let factor = left[row * dimension + pivot_column];
            if factor == Complex64::new(0.0, 0.0) {
                continue;
            }
            for column in 0..dimension {
                let delta = factor * left[pivot_column * dimension + column];
                left[row * dimension + column] -= delta;
            }
            for column in 0..rhs_columns {
                let delta = factor * right[pivot_column * rhs_columns + column];
                right[row * rhs_columns + column] -= delta;
            }
        }
    }
    Ok(right)
}

/// Inverse of an n x n complex matrix.
pub fn invert_complex_matrix(
    matrix: &[Complex64],
    dimension: usize,
) -> Result<Vec<Complex64>, SingularMatrixError> {
    let mut identity = vec![Complex64::new(0.0, 0.0); dimension * dimension];
    for index in 0..dimension {
        identity[index * dimension + index] = Complex64::new(1.0, 0.0);
    }
    solve_complex_linear_system(matrix, &identity, dimension, dimension)
}

/// Real part of the Hermitian form `w^H R w` (`R` n x n row-major).
pub fn hermitian_quadratic_form(weights: &[Complex64], matrix: &[Complex64]) -> f64 {
    let dimension = weights.len();
    let mut total = Complex64::new(0.0, 0.0);
    for row in 0..dimension {
        let mut row_product = Complex64::new(0.0, 0.0);
        for column in 0..dimension {
            row_product += matrix[row * dimension + column] * weights[column];
        }
        total += weights[row].conj() * row_product;
    }
    total.re
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_times_matrix_is_identity() {
        let matrix = vec![
            Complex64::new(2.0, 0.0),
            Complex64::new(0.5, -0.3),
            Complex64::new(0.5, 0.3),
            Complex64::new(1.5, 0.0),
        ];
        let inverse = invert_complex_matrix(&matrix, 2).unwrap();
        for row in 0..2 {
            for column in 0..2 {
                let value: Complex64 = (0..2).map(|k| matrix[row * 2 + k] * inverse[k * 2 + column]).sum();
                let expected = if row == column { 1.0 } else { 0.0 };
                assert!((value - Complex64::new(expected, 0.0)).norm() < 1e-14);
            }
        }
    }

    #[test]
    fn exactly_singular_matrix_is_reported() {
        let matrix = vec![Complex64::new(1.0, 0.0); 4];
        assert_eq!(invert_complex_matrix(&matrix, 2), Err(SingularMatrixError { dimension: 2 }));
    }
}
