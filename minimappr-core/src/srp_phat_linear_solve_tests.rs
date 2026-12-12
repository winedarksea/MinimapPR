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

/// Deterministic uniform values in [-1, 1).
struct Lcg(u64);

impl Lcg {
    fn next_unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Gram matrix (A^T A, built in f32) of rows that all lie in one plane:
/// exactly rank 2, singular only up to f32 roundoff.
fn roundoff_singular_gram(rng: &mut Lcg, scale: f32) -> [[f32; 3]; 3] {
    let basis_a = [rng.next_unit(), rng.next_unit(), rng.next_unit()];
    let basis_b = [rng.next_unit(), rng.next_unit(), rng.next_unit()];
    let mut gram = [[0.0_f32; 3]; 3];
    for _ in 0..6 {
        let (weight_a, weight_b) = (rng.next_unit(), rng.next_unit());
        let row: [f32; 3] =
            std::array::from_fn(|axis| (weight_a * basis_a[axis] + weight_b * basis_b[axis]) * scale.sqrt());
        for out_axis in 0..3 {
            for in_axis in 0..3 {
                gram[out_axis][in_axis] += row[out_axis] * row[in_axis];
            }
        }
    }
    gram
}

#[test]
fn roundoff_singular_gram_matrices_are_rejected_at_every_scale() {
    for scale in [1.0_f32, 1e-4, 1e-8] {
        let mut rng = Lcg(0x5eed_u64 ^ scale.to_bits() as u64);
        let trials = 2_000;
        let accepted = (0..trials)
            .filter(|_| invert_3x3(roundoff_singular_gram(&mut rng, scale)).is_some())
            .count();
        assert_eq!(accepted, 0, "scale {scale}: {accepted} of {trials} accepted");
    }
}
