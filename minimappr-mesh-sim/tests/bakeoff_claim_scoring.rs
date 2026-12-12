//! E8 claim axes on hand-built scenes and fixes (no audio rendered).

use minimappr_mesh_sim::bakeoff_candidate_fix::{BakeoffCandidate, CandidateFix, CandidateSolveOutcome, ReportabilityGateConfig};
use minimappr_mesh_sim::bakeoff_claim_config::{layout_shape, measured_layout_centroid_m, two_sided_normal_quantile, ClaimScoringConfig, LayoutShape};
use minimappr_mesh_sim::bakeoff_claim_scoring::{
    axis_normalized_errors, score_candidate_claims, score_heard, AxisError, CallClaimScore, CandidateClaimScore, ClaimScoringInputs,
};
use minimappr_mesh_sim::bakeoff_claim_summary::{summarize_axis_coverage, summarize_claims};
use minimappr_mesh_sim::bakeoff_config::{NodeClockClass, ScoringConfig};
use minimappr_mesh_sim::bakeoff_scenes::{BakeoffCall, BakeoffEventKind, BakeoffNode, BakeoffScene, ClockRegime};
use minimappr_mesh_sim::bakeoff_scoring::{scene_class, CandidateSceneScore, SceneScore};
use minimappr_mesh_sim::bakeoff_windows::BakeoffTrigger;

const SOUND_SPEED_MPS: f64 = 343.0;
const CALL_START_S: f64 = 1.0;
const CALL_DURATION_S: f64 = 0.3;

fn node(position_m: [f64; 3]) -> BakeoffNode {
    BakeoffNode {
        true_position_m: position_m,
        measured_position_m: position_m,
        stated_position_std_m: 0.0,
        hand_measured: false,
        clock_class: NodeClockClass::GpsLocked,
        true_clock_offset_s: 0.0,
        clock_drift_fraction: 0.0,
    }
}

fn scene(node_positions: &[[f64; 3]], call_position_m: [f64; 3]) -> BakeoffScene {
    let nodes: Vec<BakeoffNode> = node_positions.iter().map(|position| node(*position)).collect();
    let aperture_m = minimappr_mesh_sim::bakeoff_scenes::largest_pairwise_distance_m(node_positions);
    BakeoffScene {
        seed: 1,
        event_kind: BakeoffEventKind::SingleBird,
        clock_regime: ClockRegime::AllGps,
        streams: vec![Vec::new(); nodes.len()],
        nodes,
        calls: vec![BakeoffCall { position_m: call_position_m, start_s: CALL_START_S, duration_s: CALL_DURATION_S, waveform_label: "fm_sweep" }],
        sample_rate_hz: 24_000,
        sound_speed_mps: SOUND_SPEED_MPS,
        aperture_m,
        lead_in_noise_s: 0.5,
    }
}

/// 100 m square, 1.5 m tall nodes: coplanar.
fn square_scene(call_position_m: [f64; 3]) -> BakeoffScene {
    scene(&[[-50.0, -50.0, 1.5], [50.0, -50.0, 1.5], [50.0, 50.0, 1.5], [-50.0, 50.0, 1.5]], call_position_m)
}

fn arrival_trigger(scene: &BakeoffScene) -> BakeoffTrigger {
    BakeoffTrigger { node: 0, stream_time_s: scene.arrival_stream_time_s(0, 0) }
}

fn fix(position_m: [f64; 3], std_m: [f64; 3], mode: &str, scene: &BakeoffScene) -> CandidateFix {
    CandidateFix {
        position_m,
        covariance_m2: Some([[std_m[0] * std_m[0], 0.0, 0.0], [0.0, std_m[1] * std_m[1], 0.0], [0.0, 0.0, std_m[2] * std_m[2]]]),
        range_projection_mode: Some(mode.to_string()),
        attribution_cues: vec![(0, scene.arrival_stream_time_s(0, 0))],
    }
}

fn claims_for(scene: &BakeoffScene, fixes: Vec<CandidateFix>) -> CallClaimScore {
    candidate_claims_for(scene, fixes).by_call[0]
}

fn candidate_claims_for(scene: &BakeoffScene, fixes: Vec<CandidateFix>) -> CandidateClaimScore {
    let scoring = ScoringConfig::default();
    let reportability = ReportabilityGateConfig::default();
    let heard = score_heard(scene, &[arrival_trigger(scene)], &scoring.claims);
    let centroid = measured_layout_centroid_m(scene);
    let inputs = ClaimScoringInputs { scene, heard: &heard, scoring: &scoring, reportability: &reportability, gate_centroid_m: &centroid };
    let outcome = CandidateSolveOutcome { fixes, ..CandidateSolveOutcome::default() };
    score_candidate_claims(&inputs, &[outcome])
}

fn normalized(error: AxisError) -> f64 {
    match error {
        AxisError::Normalized(value) => value,
        other => panic!("expected a normalized error, got {other:?}"),
    }
}

#[test]
fn layout_shapes_are_classified_from_measured_positions() {
    let config = ClaimScoringConfig::default();
    assert_eq!(layout_shape(&square_scene([0.0, 0.0, 5.0]), &config), LayoutShape::Coplanar);
    let line = scene(&[[-50.0, 0.0, 1.5], [0.0, 1.0, 1.5], [50.0, 0.0, 1.5]], [0.0, 20.0, 5.0]);
    assert_eq!(layout_shape(&line, &config), LayoutShape::NearCollinear);
    let tower = scene(&[[-50.0, -50.0, 0.0], [50.0, -50.0, 40.0], [50.0, 50.0, 0.0], [-50.0, 50.0, 40.0]], [0.0, 0.0, 5.0]);
    assert_eq!(layout_shape(&tower, &config), LayoutShape::Volumetric);
}

#[test]
fn heard_counts_triggers_near_a_call_and_flags_spurious_ones() {
    let scene = square_scene([10.0, 20.0, 5.0]);
    let config = ClaimScoringConfig::default();
    let spurious = BakeoffTrigger { node: 1, stream_time_s: CALL_START_S + 5.0 };
    let heard = score_heard(&scene, &[arrival_trigger(&scene), spurious], &config);
    assert_eq!(heard.heard_by_call, vec![true]);
    assert_eq!((heard.trigger_count, heard.spurious_trigger_count), (2, 1));
    let unheard = score_heard(&scene, &[spurious], &config);
    assert_eq!(unheard.heard_by_call, vec![false]);
}

#[test]
fn accurate_fix_with_honest_covariance_claims_every_axis_correctly() {
    let truth = [30.0, 10.0, 6.0];
    let scene = square_scene(truth);
    let claims = claims_for(&scene, vec![fix([31.0, 10.5, 6.5], [2.0, 2.0, 2.0], "range_refined", &scene)]);
    assert!(claims.heard && claims.range_observable && !claims.height_observable);
    assert_eq!((claims.directed, claims.bounded_range, claims.height), (Some(true), Some(true), Some(true)));
}

#[test]
fn tight_covariance_on_a_right_bearing_overclaims_range_and_height() {
    let truth = [30.0, 0.0, 6.0];
    let scene = square_scene(truth);
    // Right bearing, 20 m long in range, 10 m high, stated to 1 m.
    let claims = claims_for(&scene, vec![fix([50.0, 0.0, 16.0], [1.0, 1.0, 1.0], "range_refined", &scene)]);
    assert_eq!((claims.directed, claims.bounded_range, claims.height), (Some(true), Some(false), Some(false)));
    let axes = claims.axis_normalized_errors.expect("published fix has axes");
    assert!((normalized(axes.radial) - 20.0).abs() < 1e-9);
    assert!(normalized(axes.tangential) < 1e-9);
    assert!((normalized(axes.vertical) - 10.0).abs() < 1e-9);
}

#[test]
fn wide_vertical_std_is_no_height_claim_and_wrong_bearing_is_a_directed_overclaim() {
    let truth = [30.0, 0.0, 6.0];
    let scene = square_scene(truth);
    let claims = claims_for(&scene, vec![fix([0.0, 40.0, 6.0], [50.0, 50.0, 30.0], "range_refined", &scene)]);
    assert_eq!(claims.directed, Some(false));
    assert_eq!(claims.height, None);
}

#[test]
fn unobservable_range_fix_is_a_bearing_without_a_range_claim() {
    let truth = [30.0, 0.0, 6.0];
    let scene = square_scene(truth);
    let claims = claims_for(&scene, vec![fix([300.0, 5.0, 6.0], [5.0, 5.0, 5.0], "range_bearing_projected", &scene)]);
    assert_eq!((claims.directed, claims.bounded_range, claims.height), (Some(true), None, None));
    assert!(claims.axis_normalized_errors.is_none());
}

#[test]
fn out_of_range_fix_claims_nothing_beyond_heard() {
    let truth = [30.0, 0.0, 6.0];
    let scene = square_scene(truth);
    let claims = claims_for(&scene, vec![fix([9_000.0, 0.0, 6.0], [5.0, 5.0, 5.0], "range_refined", &scene)]);
    assert!(claims.heard);
    assert_eq!((claims.directed, claims.bounded_range, claims.height), (None, None, None));
}

#[test]
fn radial_axis_points_from_the_centroid_to_the_truth() {
    let truth = [0.0, 30.0, 6.0];
    let scene = square_scene(truth);
    let published = fix([4.0, 30.0, 6.0], [2.0, 8.0, 1.0], "range_refined", &scene);
    let axes = axis_normalized_errors(&published, &truth, &measured_layout_centroid_m(&scene), 0.1);
    // Radial is +y (std 8), tangential is x (std 2, error 4 m).
    assert!(normalized(axes.radial) < 1e-9);
    assert!((normalized(axes.tangential) - 2.0).abs() < 1e-9);
    let at_centroid = axis_normalized_errors(&published, &[0.0, 0.05, 6.0], &measured_layout_centroid_m(&scene), 0.1);
    assert_eq!((at_centroid.radial, at_centroid.tangential), (AxisError::Undefined, AxisError::Undefined));
}

#[test]
fn summaries_report_miss_and_overclaim_rates_per_axis() {
    let scoring = ScoringConfig::default();
    let truth = [30.0, 0.0, 6.0];
    let scene = square_scene(truth);
    let heard = score_heard(&scene, &[arrival_trigger(&scene)], &scoring.claims);
    let overclaimed = claims_for(&scene, vec![fix([50.0, 0.0, 16.0], [1.0, 1.0, 1.0], "range_refined", &scene)]);
    let silent = claims_for(&scene, Vec::new());
    let scene_score = |claims: CallClaimScore| SceneScore {
        class: scene_class(&scene, &scoring),
        call_count: 1,
        by_candidate: [(
            BakeoffCandidate::ProductionGccPhatLsq,
            CandidateSceneScore { claims: CandidateClaimScore { by_call: vec![claims], ..CandidateClaimScore::default() }, ..CandidateSceneScore::default() },
        )]
            .into_iter()
            .collect(),
        heard: heard.clone(),
    };
    let scenes = [scene_score(overclaimed), scene_score(silent)];
    let references: Vec<&SceneScore> = scenes.iter().collect();
    let summary = summarize_claims(&references, BakeoffCandidate::ProductionGccPhatLsq);
    assert_eq!(summary.heard.miss_rate(), Some(0.0));
    assert_eq!(summary.directed.miss_rate(), Some(0.5));
    assert_eq!(summary.directed.overclaim_rate(), Some(0.0));
    assert_eq!(summary.bounded_range.miss_rate(), Some(0.5));
    assert_eq!(summary.bounded_range.overclaim_rate(), Some(1.0));
    assert_eq!(summary.height.miss_rate(), None);
    assert_eq!(summary.height.overclaim_rate(), Some(1.0));
    let axes = summarize_axis_coverage(&references, BakeoffCandidate::ProductionGccPhatLsq, scoring.coverage_confidence_level);
    assert_eq!((axes.radial.coverage, axes.tangential.coverage, axes.vertical.coverage), (Some(0.0), Some(1.0), Some(0.0)));
}

#[test]
fn normal_quantile_is_derived_from_the_confidence_level() {
    assert!((two_sided_normal_quantile(0.95) - 1.959_963_984_540_054).abs() < 1e-8);
    assert!((two_sided_normal_quantile(0.99) - 2.575_829_303_548_901).abs() < 1e-8);
    assert!((two_sided_normal_quantile(0.6827) - 1.0).abs() < 1e-3);
}

#[test]
fn zero_horizontal_spread_is_not_volumetric() {
    let stack = scene(&[[0.0, 0.0, 0.0], [0.0, 0.0, 10.0], [0.0, 0.0, 20.0]], [10.0, 0.0, 5.0]);
    assert_eq!(layout_shape(&stack, &ClaimScoringConfig::default()), LayoutShape::NearCollinear);
}

/// Review fix 1: no stated variance on an axis is "not covering", not "left out".
#[test]
fn missing_or_flat_variance_counts_as_not_covering_on_that_axis() {
    let scoring = ScoringConfig::default();
    let truth = [30.0, 0.0, 6.0];
    let scene = square_scene(truth);
    let mut flat_vertical = fix([30.5, 0.5, 6.0], [2.0, 2.0, 2.0], "range_refined", &scene);
    flat_vertical.covariance_m2.as_mut().unwrap()[2][2] = 0.0;
    let mut no_covariance = fix([30.5, 0.5, 6.0], [2.0, 2.0, 2.0], "range_refined", &scene);
    no_covariance.covariance_m2 = None;
    let flat = claims_for(&scene, vec![flat_vertical]);
    assert_eq!(flat.axis_normalized_errors.unwrap().vertical, AxisError::NoStatedVariance);
    assert_eq!(flat.height, Some(false));
    let bare = claims_for(&scene, vec![no_covariance]);
    let bare_axes = bare.axis_normalized_errors.expect("a published fix without covariance still has axes");
    assert_eq!((bare_axes.radial, bare_axes.tangential, bare_axes.vertical), (AxisError::NoStatedVariance, AxisError::NoStatedVariance, AxisError::NoStatedVariance));
    assert_eq!(bare.bounded_range, Some(false));
    let heard = score_heard(&scene, &[arrival_trigger(&scene)], &scoring.claims);
    let scene_score = |claims: CallClaimScore| SceneScore {
        class: scene_class(&scene, &scoring),
        call_count: 1,
        by_candidate: [(
            BakeoffCandidate::ProductionGccPhatLsq,
            CandidateSceneScore { claims: CandidateClaimScore { by_call: vec![claims], ..CandidateClaimScore::default() }, ..CandidateSceneScore::default() },
        )]
        .into_iter()
        .collect(),
        heard: heard.clone(),
    };
    let scenes = [scene_score(flat), scene_score(bare)];
    let references: Vec<&SceneScore> = scenes.iter().collect();
    let axes = summarize_axis_coverage(&references, BakeoffCandidate::ProductionGccPhatLsq, scoring.coverage_confidence_level);
    assert_eq!((axes.radial.fix_count, axes.tangential.fix_count, axes.vertical.fix_count), (2, 2, 2));
    assert_eq!((axes.radial.coverage, axes.vertical.coverage), (Some(0.5), Some(0.0)));
}

/// Review fix 2: an out-of-range fix claims no direction even when its range mode is unobservable.
#[test]
fn out_of_range_bearing_ray_claims_no_direction() {
    let truth = [30.0, 0.0, 6.0];
    let scene = square_scene(truth);
    let claims = claims_for(&scene, vec![fix([1.0e8, 0.0, 6.0], [5.0, 5.0, 5.0], "range_bearing_projected", &scene)]);
    assert_eq!((claims.directed, claims.bounded_range), (None, None));
    let non_finite = claims_for(&scene, vec![fix([f64::NAN, 0.0, 6.0], [5.0, 5.0, 5.0], "range_asymptotic", &scene)]);
    assert_eq!(non_finite.directed, None);
}

/// Review fix 3: a fix heard-attributes only within the trigger tolerance.
#[test]
fn fix_far_from_every_call_is_a_heard_overclaim_not_a_detection() {
    let truth = [30.0, 0.0, 6.0];
    let scene = square_scene(truth);
    let config = ScoringConfig::default();
    let reportability = ReportabilityGateConfig::default();
    let no_triggers = score_heard(&scene, &[], &config.claims);
    let centroid = measured_layout_centroid_m(&scene);
    let inputs = ClaimScoringInputs { scene: &scene, heard: &no_triggers, scoring: &config, reportability: &reportability, gate_centroid_m: &centroid };
    let mut late = fix([31.0, 0.0, 6.0], [2.0, 2.0, 2.0], "range_refined", &scene);
    late.attribution_cues = vec![(0, CALL_START_S + 5.0)];
    let outcome = CandidateSolveOutcome { fixes: vec![late, fix([31.0, 0.0, 6.0], [2.0, 2.0, 2.0], "range_refined", &scene)], ..CandidateSolveOutcome::default() };
    let claims = score_candidate_claims(&inputs, &[outcome]);
    assert_eq!((claims.fix_count, claims.spurious_fix_count), (2, 1));
    assert!(claims.by_call[0].heard, "the on-time fix still hears the call");
    let only_late = {
        let mut late = fix([31.0, 0.0, 6.0], [2.0, 2.0, 2.0], "range_refined", &scene);
        late.attribution_cues = vec![(0, CALL_START_S + 5.0)];
        score_candidate_claims(&inputs, &[CandidateSolveOutcome { fixes: vec![late], ..CandidateSolveOutcome::default() }])
    };
    assert!(!only_late.by_call[0].heard);
    assert_eq!(only_late.spurious_fix_count, 1);
}

/// Review fix 5: trigger-based heard does not depend on which candidates were scored.
#[test]
fn trigger_heard_is_counted_without_candidate_scores() {
    let scoring = ScoringConfig::default();
    let scene = square_scene([30.0, 0.0, 6.0]);
    let heard = score_heard(&scene, &[arrival_trigger(&scene)], &scoring.claims);
    let scene_score = SceneScore { class: scene_class(&scene, &scoring), call_count: 1, by_candidate: Default::default(), heard };
    let summary = summarize_claims(&[&scene_score], BakeoffCandidate::OnsetClusteringShadow);
    assert_eq!(summary.heard_by_triggers.miss_rate(), Some(0.0));
    assert_eq!(summary.heard.miss_rate(), Some(0.0));
    assert_eq!(summary.directed.miss_rate(), Some(1.0));
}
