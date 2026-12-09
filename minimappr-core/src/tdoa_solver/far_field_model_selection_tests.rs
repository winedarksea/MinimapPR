//! Compact-array collapse guard: mirrors `tests/test_far_field_model_selection.py`
//! (guard unit cases) plus solve-level checks of the curvature-evidence floor
//! and the minimum near-field range in apertures.

use nalgebra::{DMatrix, DVector, Vector3};

use super::cartesian_tdoa_solve::{solve_cartesian_tdoa, CartesianTdoaSolveRequest};
use super::far_field_model_selection::{
    curvature_evidence_timing_noise_std_seconds, far_field_alternative_if_curvature_unsupported,
    CompactArrayGuardSettings, FarFieldGuardInputs, COMPACT_ARRAY_MAX_APERTURE_M,
    COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M,
    DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS, DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
};
use super::levenberg_marquardt_driver::PositionResidualModel;
use super::measurement_types::SensorPositions;
use super::test_support::*;
use crate::range_projection::{is_unobservable, RANGE_REFINED};

const TETRA_OFFSETS_M: [[f64; 3]; 4] = [
    [-0.016238, 0.025000, -0.010205],
    [0.027063, 0.000000, -0.010205],
    [-0.016238, -0.025000, -0.010205],
    [0.005413, 0.000000, 0.030615],
];

/// Residual that is zero everywhere (a near fit no better than a plane wave).
struct ZeroResidual;

impl PositionResidualModel for ZeroResidual {
    fn residuals(&self, _position_m: &Vector3<f64>) -> DVector<f64> {
        DVector::zeros(3)
    }
    fn jacobian(&self, _position_m: &Vector3<f64>) -> DMatrix<f64> {
        DMatrix::zeros(3, 3)
    }
}

/// Residual zero only at `near_point_m`, growing 1 ms per metre away from it:
/// the plane-wave projection leaves a misfit far above any timing floor.
struct DistanceFromPointResidual {
    near_point_m: Vector3<f64>,
}

impl PositionResidualModel for DistanceFromPointResidual {
    fn residuals(&self, position_m: &Vector3<f64>) -> DVector<f64> {
        DVector::from_element(1, (position_m - self.near_point_m).norm() * 1.0e-3)
    }
    fn jacobian(&self, _position_m: &Vector3<f64>) -> DMatrix<f64> {
        DMatrix::zeros(1, 3)
    }
}

fn guard_inputs<'model>(
    near_field_position_m: Vector3<f64>,
    residual_model: &'model dyn PositionResidualModel,
    array_aperture_m: f64,
    minimum_near_field_range_apertures: f64,
) -> FarFieldGuardInputs<'model> {
    FarFieldGuardInputs {
        centroid_m: Vector3::zeros(),
        near_field_position_m,
        plane_wave_direction: Some(Vector3::new(1.0, 0.0, 0.0)),
        residual_model,
        near_field_residual_rms_seconds: 0.0,
        timing_noise_std_seconds: 1.0e-5,
        far_field_radius_m: 50.0,
        array_aperture_m,
        minimum_near_field_range_apertures,
    }
}

#[test]
fn wide_arrays_are_never_offered_a_far_field_alternative() {
    // A NaN aperture is treated like a wide one (keep), as in Python.
    for aperture_m in [COMPACT_ARRAY_MAX_APERTURE_M * 2.0, f64::NAN] {
        let inputs = guard_inputs(
            Vector3::new(0.5, 0.0, 0.0),
            &ZeroResidual,
            aperture_m,
            DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
        );
        assert!(far_field_alternative_if_curvature_unsupported(&inputs).is_none());
    }
}

#[test]
fn near_field_with_strong_curvature_evidence_is_kept() {
    let residual = DistanceFromPointResidual {
        near_point_m: Vector3::new(0.2, 0.0, 0.0),
    };
    let inputs = guard_inputs(residual.near_point_m, &residual, 0.05, 0.0);
    assert!(far_field_alternative_if_curvature_unsupported(&inputs).is_none());
}

#[test]
fn compact_array_solve_without_curvature_evidence_is_replaced_at_any_range() {
    // 6 apertures out: a near point that fits no better than a plane wave is a
    // collapse, not a range measurement.
    let inputs = guard_inputs(Vector3::new(0.3, 0.0, 0.0), &ZeroResidual, 0.05, 0.0);
    let alternative = far_field_alternative_if_curvature_unsupported(&inputs)
        .expect("plane-wave projection");
    assert!((alternative.position_m - Vector3::new(50.0, 0.0, 0.0)).norm() < 1.0e-12);
}

#[test]
fn compact_array_fix_inside_minimum_near_field_range_is_replaced_despite_evidence() {
    // An exactly determined solve always has a zero-residual point near the
    // array, so curvature "evidence" there is not trusted.
    let residual = DistanceFromPointResidual {
        near_point_m: Vector3::new(0.1, 0.0, 0.0),
    };
    let inside = guard_inputs(residual.near_point_m, &residual, 0.05, 3.0);
    assert!(far_field_alternative_if_curvature_unsupported(&inside).is_some());
    // The same fix with the rule off keeps its range: only the radius replaced it.
    let rule_off = guard_inputs(residual.near_point_m, &residual, 0.05, 0.0);
    assert!(far_field_alternative_if_curvature_unsupported(&rule_off).is_none());
    // Python compares with a plain `<`: a NaN radius never forces replacement.
    let nan_radius = guard_inputs(residual.near_point_m, &residual, 0.05, f64::NAN);
    assert!(far_field_alternative_if_curvature_unsupported(&nan_radius).is_none());
}

#[test]
fn curvature_noise_floor_never_drops_below_the_sample_quantisation() {
    assert_eq!(curvature_evidence_timing_noise_std_seconds(5.0e-6, 20.0e-6), 20.0e-6);
    assert_eq!(curvature_evidence_timing_noise_std_seconds(5.0e-6, 0.0), 5.0e-6);
    // A NaN operand is ignored on either side (Python matches explicitly).
    assert_eq!(curvature_evidence_timing_noise_std_seconds(5.0e-6, f64::NAN), 5.0e-6);
    assert_eq!(curvature_evidence_timing_noise_std_seconds(f64::NAN, 20.0e-6), 20.0e-6);
}

#[test]
fn request_defaults_are_the_live_config_defaults() {
    let request = request_for(scaled_tetra(1.0, [0.0, 0.0, 1.5]), Vec::new());
    assert_eq!(request.compact_array_guard, CompactArrayGuardSettings::default());
    assert_eq!(
        request.compact_array_guard.curvature_evidence_timing_floor_seconds,
        DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
    );
    assert_eq!(
        request.compact_array_guard.minimum_near_field_range_apertures,
        DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES
    );
    assert_eq!(DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS, 20.0e-6);
    assert_eq!(DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES, 3.0);
}

// --- solve level -----------------------------------------------------------

/// Sirith tetra offsets scaled up; aperture 0.05 m x `scale`.
fn scaled_tetra(scale: f64, origin_m: [f64; 3]) -> SensorPositions {
    TETRA_OFFSETS_M
        .iter()
        .enumerate()
        .map(|(index, offset)| {
            (
                format!("w:ch{index}"),
                Vector3::new(
                    origin_m[0] + scale * offset[0],
                    origin_m[1] + scale * offset[1],
                    origin_m[2] + scale * offset[2],
                ),
            )
        })
        .collect()
}

fn centroid(layout: &SensorPositions) -> Vector3<f64> {
    layout.values().fold(Vector3::zeros(), |sum, p| sum + p) / layout.len() as f64
}

fn noise_free_request(layout: &SensorPositions, source_m: Vector3<f64>) -> CartesianTdoaSolveRequest {
    let measurements =
        synthetic_measurements(layout, &source_m, 0.0, &mut DeterministicGaussian::new(1));
    request_for(layout.clone(), measurements)
}

fn with_guard(
    mut request: CartesianTdoaSolveRequest,
    timing_floor_seconds: f64,
    minimum_near_field_range_apertures: f64,
) -> CartesianTdoaSolveRequest {
    request.compact_array_guard = CompactArrayGuardSettings {
        curvature_evidence_timing_floor_seconds: timing_floor_seconds,
        minimum_near_field_range_apertures,
    };
    request
}

#[test]
fn curvature_floor_turns_a_sub_floor_near_field_fix_into_a_bearing() {
    // 0.2 m array, source 3.9 apertures out: its exact fit beats the plane wave
    // by ~10 us, over the legacy one-sample floor (5.2 us) but under the live
    // 20 us floor. Outside the 3-aperture radius, so only the floor decides.
    let layout = scaled_tetra(4.0, [0.0, 0.0, 1.5]);
    let source_m = Vector3::new(0.6, 0.5, 1.8);
    let request = noise_free_request(&layout, source_m);

    let legacy = solve_cartesian_tdoa(&with_guard(request.clone(), 0.0, 0.0)).unwrap();
    assert_eq!(legacy.range_projection_mode, RANGE_REFINED);
    assert!((legacy.position_m - source_m).norm() < 0.05);

    let radius_only = solve_cartesian_tdoa(&with_guard(request.clone(), 0.0, 3.0)).unwrap();
    assert_eq!(radius_only.range_projection_mode, RANGE_REFINED);

    let live = solve_cartesian_tdoa(&request).unwrap();
    assert!(is_unobservable(Some(live.range_projection_mode)));
    let offset = live.position_m - centroid(&layout);
    assert!(offset.norm() > 10.0, "collapsed to {} m", offset.norm());
    let bearing_error_rad = offset
        .normalize()
        .dot(&(source_m - centroid(&layout)).normalize())
        .clamp(-1.0, 1.0)
        .acos();
    assert!(bearing_error_rad < 0.1, "bearing off by {bearing_error_rad} rad");
}

#[test]
fn minimum_near_field_range_replaces_a_fix_inside_three_apertures() {
    // 0.4 m array, source 0.9 apertures out: ~90 us of curvature evidence passes
    // either floor, so only the 3-aperture radius turns it into a bearing.
    let layout = scaled_tetra(8.0, [0.0, 0.0, 1.5]);
    let source_m = Vector3::new(0.3, 0.2, 1.6);
    let request = noise_free_request(&layout, source_m);

    let floor_only = solve_cartesian_tdoa(&with_guard(
        request.clone(),
        DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
        0.0,
    ))
    .unwrap();
    assert_eq!(floor_only.range_projection_mode, RANGE_REFINED);
    assert!((floor_only.position_m - source_m).norm() < 0.01);

    let live = solve_cartesian_tdoa(&request).unwrap();
    assert!(is_unobservable(Some(live.range_projection_mode)));
    assert!((live.position_m - centroid(&layout)).norm() > 10.0);
}

#[test]
fn minimum_near_field_range_is_capped_for_wide_compact_arrays() {
    // 0.4 m array, source ~0.8 m out: 3 apertures (1.2 m) would replace it,
    // but the 0.5 m cap keeps the strongly curved fix (Python mirror test).
    assert_eq!(COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M, 0.5);
    let layout = scaled_tetra(8.0, [0.0, 0.0, 1.5]);
    let source_m = centroid(&layout) + Vector3::new(0.6, 0.5, 0.1);
    let live = solve_cartesian_tdoa(&noise_free_request(&layout, source_m)).unwrap();
    assert_eq!(live.range_projection_mode, RANGE_REFINED);
    assert!((live.position_m - source_m).norm() < 0.01);
}

#[test]
fn single_tetra_bird_at_one_to_three_metres_keeps_its_bearing() {
    // Release requirement: localization from 1 m out. A 5 cm tetra cannot
    // observe range at 1-3 m, so the contract is an accurate bearing and never
    // a "refined" fix.
    let layout = scaled_tetra(1.0, [0.0, 0.0, 0.0]);
    let centroid_m = centroid(&layout);
    let mut noise = DeterministicGaussian::new(7);
    for range_m in [1.0, 2.0, 3.0] {
        let source_m = Vector3::new(0.6, 0.7, 0.3824) * range_m;
        for _ in 0..8 {
            let measurements = synthetic_measurements(&layout, &source_m, 2.0e-6, &mut noise);
            let solve = solve_cartesian_tdoa(&request_for(layout.clone(), measurements)).unwrap();
            assert!(is_unobservable(Some(solve.range_projection_mode)));
            let offset = solve.position_m - centroid_m;
            assert!(offset.norm() > range_m);
            let bearing_error_rad = offset
                .normalize()
                .dot(&(source_m - centroid_m).normalize())
                .clamp(-1.0, 1.0)
                .acos();
            assert!(bearing_error_rad < 10.0_f64.to_radians());
        }
    }
}

#[test]
fn multi_node_near_field_fix_is_kept() {
    let mut layout = SensorPositions::new();
    for (node, origin_m) in [("a", [0.0, 0.0, 0.0]), ("b", [20.0, 0.0, 0.0]), ("c", [10.0, 18.0, 0.0])] {
        for (sensor_id, position) in scaled_tetra(1.0, origin_m) {
            layout.insert(format!("{node}:{sensor_id}"), position);
        }
    }
    let source_m = Vector3::new(6.0, 12.0, 2.0);
    let measurements =
        synthetic_measurements(&layout, &source_m, 4.0e-6, &mut DeterministicGaussian::new(4));
    let solve = solve_cartesian_tdoa(&request_for(layout, measurements)).unwrap();
    assert_eq!(solve.range_projection_mode, RANGE_REFINED);
    assert!((solve.position_m - source_m).norm() < 1.0);
}
