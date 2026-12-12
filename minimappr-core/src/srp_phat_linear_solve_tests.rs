//! `solve_3x3` / `invert_3x3` pivot tolerance is relative to the matrix scale:
//! unit-scale solves are unchanged, and near-field normal matrices (entries
//! 1e-5 to 1e-10) invert instead of being rejected or coming out non-symmetric.

use super::*;

const WELL_CONDITIONED_SPD: [[f32; 3]; 3] = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0]];

fn scaled(matrix: [[f32; 3]; 3], factor: f32) -> [[f32; 3]; 3] {
    matrix.map(|row| row.map(|entry| entry * factor))
}

fn matrix_product(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0_f32; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = (0..3).map(|k| a[row][k] * b[k][col]).sum();
        }
    }
    out
}

fn assert_identity(matrix: [[f32; 3]; 3], tolerance: f32) {
    for row in 0..3 {
        for col in 0..3 {
            let expected = if row == col { 1.0 } else { 0.0 };
            assert!(
                (matrix[row][col] - expected).abs() <= tolerance,
                "entry ({row},{col}) = {} (expected {expected})",
                matrix[row][col]
            );
        }
    }
}

#[test]
fn unit_scale_solve_matches_the_exact_solution() {
    // x = [1, -2, 3] => rhs = A x.
    let rhs = [4.0 - 2.0 + 1.5, 1.0 - 6.0 + 0.75, 0.5 - 0.5 + 6.0];
    let solution = solve_3x3(WELL_CONDITIONED_SPD, rhs).unwrap();
    for (actual, expected) in solution.iter().zip([1.0_f32, -2.0, 3.0]) {
        assert!((actual - expected).abs() < 1e-5, "{solution:?}");
    }
}

#[test]
fn unit_scale_inverse_is_unchanged_by_the_relative_tolerance() {
    let inverse = invert_3x3(WELL_CONDITIONED_SPD).unwrap();
    assert_identity(matrix_product(WELL_CONDITIONED_SPD, inverse), 1e-5);
}

#[test]
fn near_field_scale_normal_matrix_inverts_symmetrically() {
    for scale in [1e-5_f32, 1e-8, 1e-10] {
        let small = scaled(WELL_CONDITIONED_SPD, scale);
        let inverse = invert_3x3(small).unwrap_or_else(|| panic!("scale {scale} rejected"));
        // Undo the scale so the identity check has unit tolerance.
        let unit_inverse = scaled(inverse, scale);
        assert_identity(matrix_product(WELL_CONDITIONED_SPD, unit_inverse), 1e-4);
        for row in 0..3 {
            for col in 0..3 {
                let relative_asymmetry = (inverse[row][col] - inverse[col][row]).abs()
                    / inverse[row][col].abs().max(inverse[col][row].abs());
                assert!(relative_asymmetry < 1e-4, "scale {scale}: {inverse:?}");
            }
        }
    }
}

#[test]
fn singular_and_zero_matrices_are_rejected_at_any_scale() {
    let rank_two = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 1.0]];
    for scale in [1.0_f32, 1e-10] {
        assert!(invert_3x3(scaled(rank_two, scale)).is_none());
    }
    assert!(invert_3x3([[0.0; 3]; 3]).is_none());
    assert!(solve_3x3([[f32::NAN; 3]; 3], [1.0, 0.0, 0.0]).is_none());
}
