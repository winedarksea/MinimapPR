//! The network curvature guard in E8's production candidate: off by default as
//! in the app, visible per call when it acts, and stated when it never does.

use std::path::PathBuf;

use minimappr_mesh_sim::bakeoff_call_records::{
    network_guard_effect_markdown, production_call_records, production_calls_tsv, CallOutcome, DeployedSolve, ProductionCallRecord,
};
use minimappr_mesh_sim::bakeoff_candidate_fix::{BakeoffCandidate, CandidateFix, CandidateSolveOutcome};
use minimappr_mesh_sim::bakeoff_config::{NodeClockClass, PointBakeoffConfig};
use minimappr_mesh_sim::bakeoff_localizers::{run_bakeoff_scene, SceneRun};
use minimappr_mesh_sim::bakeoff_scenes::{BakeoffCall, BakeoffEventKind, BakeoffNode, BakeoffScene, ClockRegime};
use minimappr_mesh_sim::bakeoff_settings_profile::{effective_settings_markdown, BakeoffSettingsProfile};

const ONSET_GRID: [f64; 1] = [0.0];
/// Seeds of `far_ntp_config` scenes; the guard acts in some of them.
const FAR_NTP_SEEDS: std::ops::RangeInclusive<u64> = 1..=6;

/// Six NTP nodes within 30 m and loud calls up to several apertures away: the
/// clock error hides the curvature. Ordinary E8 calls sound inside the layout.
fn far_ntp_config(guard_enabled: bool) -> PointBakeoffConfig {
    let mut config = PointBakeoffConfig::default();
    config.scene.node_count_range = [6, 6];
    config.scene.site_spread_range_m = [30.0, 30.0];
    config.scene.source_radius_spread_fraction = 8.0;
    config.scene.single_bird_probability = 1.0;
    config.scene.all_gps_probability = 0.0;
    config.scene.all_ntp_probability = 1.0;
    config.scene.bird_level_db_spl_at_1m = [110.0, 110.0];
    config.production.network_curvature_guard_enabled = guard_enabled;
    config
}

fn run(seed: u64, guard_enabled: bool) -> SceneRun {
    run_bakeoff_scene(seed, &far_ntp_config(guard_enabled), &ONSET_GRID).expect("scene renders")
}

fn call_record(run: &SceneRun) -> &ProductionCallRecord {
    &run.score.by_candidate[&BakeoffCandidate::ProductionGccPhatLsq].call_records[0]
}

#[test]
fn guard_is_off_by_default_like_the_app() {
    let settings_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../minimappr/config.py");
    let settings = std::fs::read_to_string(settings_path).expect("read config.py");
    let app_defaults: Vec<bool> = settings
        .lines()
        .filter_map(|line| line.trim_start().strip_prefix("localization_network_curvature_guard_enabled: bool = "))
        .map(|value| value.trim() == "True")
        .collect();
    assert!(!app_defaults.is_empty(), "the setting is gone from config.py");
    for profile in BakeoffSettingsProfile::ALL {
        let config = PointBakeoffConfig::for_settings_profile(profile);
        assert!(!config.production.network_curvature_guard_enabled);
        assert!(effective_settings_markdown(&config).contains("| re-solve network curvature guard | off |"));
    }
    let bakeoff_default = PointBakeoffConfig::default().production.network_curvature_guard_enabled;
    assert!(app_defaults.iter().all(|app_default| *app_default == bakeoff_default), "app {app_defaults:?}, bake-off {bakeoff_default}");
}

#[test]
fn guard_turns_far_positions_into_bearings_and_every_change_is_counted() {
    let mut acted = 0;
    for seed in FAR_NTP_SEEDS {
        let (off, on) = (run(seed, false), run(seed, true));
        let (off_record, on_record) = (call_record(&off), call_record(&on));
        assert_eq!(off_record.guard_changed_solve_count, None, "seed {seed}");
        assert_eq!(off_record.solve_count, on_record.solve_count, "seed {seed}");
        let changed = on_record.guard_changed_solve_count.expect("the guard is on");
        if changed == 0 {
            assert_eq!(off_record.recorded_fix, on_record.recorded_fix, "seed {seed}: a change the record does not count");
            assert_eq!(off_record.outcome, on_record.outcome, "seed {seed}");
        } else if on_record.solve_count == 1 {
            assert_eq!(on_record.outcome, CallOutcome::Bearing, "seed {seed}");
            assert_ne!(off_record.recorded_fix, on_record.recorded_fix, "seed {seed}");
        }
        acted += usize::from(changed > 0);
        // The guard belongs to the re-solve: the paths without it stay as they were.
        for candidate in [BakeoffCandidate::ProductionSidecarSrp, BakeoffCandidate::OnsetClusteringShadow] {
            assert_eq!(off.score.by_candidate[&candidate].primary_by_call, on.score.by_candidate[&candidate].primary_by_call, "seed {seed}");
        }
    }
    println!("the guard acted in {acted} of {} scenes", FAR_NTP_SEEDS.count());
    assert!(acted > 0, "the guard never acted: this test proves nothing");
}

const CALL_POSITION_M: [f64; 3] = [30.0, 0.0, 5.0];

fn square_scene() -> BakeoffScene {
    let nodes: Vec<BakeoffNode> = [[-50.0, -50.0, 1.5], [50.0, -50.0, 1.5], [50.0, 50.0, 1.5], [-50.0, 50.0, 1.5]]
        .map(|position_m| BakeoffNode {
            true_position_m: position_m,
            measured_position_m: position_m,
            stated_position_std_m: 0.0,
            hand_measured: false,
            clock_class: NodeClockClass::GpsLocked,
            true_clock_offset_s: 0.0,
            clock_drift_fraction: 0.0,
        })
        .to_vec();
    BakeoffScene {
        seed: 1,
        event_kind: BakeoffEventKind::SingleBird,
        clock_regime: ClockRegime::AllGps,
        streams: vec![Vec::new(); nodes.len()],
        nodes,
        calls: vec![BakeoffCall { position_m: CALL_POSITION_M, start_s: 1.0, duration_s: 0.3, waveform_label: "fm_sweep" }],
        sample_rate_hz: 24_000,
        sound_speed_mps: 343.0,
        aperture_m: 100.0 * 2.0_f64.sqrt(),
        lead_in_noise_s: 0.5,
    }
}

fn solved(scene: &BakeoffScene, position_m: [f64; 3], mode: &str) -> CandidateSolveOutcome {
    let fix = CandidateFix {
        position_m,
        covariance_m2: None,
        range_projection_mode: Some(mode.to_string()),
        attribution_cues: vec![(0, scene.arrival_stream_time_s(0, 0))],
    };
    CandidateSolveOutcome { fixes: vec![fix], ..CandidateSolveOutcome::default() }
}

#[test]
fn a_dropped_bearing_keeps_its_first_solve_in_the_record() {
    let scene = square_scene();
    let (position, bearing) = (solved(&scene, CALL_POSITION_M, "range_refined"), solved(&scene, [0.0, 50.0, 1.5], "range_bearing_projected"));
    let gated = CandidateSolveOutcome::default();
    let demoted = DeployedSolve { before_gates: &bearing, after_gates: &gated, without_network_guard: Some(&position) };
    let record = &production_call_records(&scene, &[demoted], true)[0];
    let fix = record.recorded_fix.as_ref().expect("the bearing is recorded");
    assert_eq!((record.outcome, record.guard_changed_solve_count, record.solve_count), (CallOutcome::Bearing, Some(1), 1));
    assert_eq!((record.truth_m, fix.position_m), (CALL_POSITION_M, [0.0, 50.0, 1.5]));
    assert!((fix.bearing_error_deg - 90.0).abs() < 1.0e-9);

    // A later published solve is the call's position, and the guard's change still counts.
    let kept = DeployedSolve { before_gates: &position, after_gates: &position, without_network_guard: Some(&position) };
    let demoted = DeployedSolve { before_gates: &bearing, after_gates: &gated, without_network_guard: Some(&position) };
    let record = &production_call_records(&scene, &[demoted, kept], true)[0];
    assert_eq!((record.outcome, record.guard_changed_solve_count, record.solve_count), (CallOutcome::Position, Some(1), 2));
    assert_eq!(record.recorded_fix.as_ref().expect("published").position_m, CALL_POSITION_M);
}

#[test]
fn unsolved_and_out_of_range_calls_are_told_apart() {
    let scene = square_scene();
    let far = solved(&scene, [9_000.0, 0.0, 5.0], "range_refined");
    let gated = CandidateSolveOutcome::default();
    let record = &production_call_records(&scene, &[DeployedSolve { before_gates: &far, after_gates: &gated, without_network_guard: None }], false)[0];
    assert_eq!((record.outcome, record.guard_changed_solve_count), (CallOutcome::OutOfRange, None));
    // No solve in the whole scene: the record still says whether the guard was on.
    for (guard_is_on, expected) in [(true, Some(0)), (false, None)] {
        let record = &production_call_records(&scene, &[], guard_is_on)[0];
        assert_eq!((record.outcome, record.recorded_fix.is_none()), (CallOutcome::Nothing, true));
        assert_eq!(record.guard_changed_solve_count, expected);
    }
}

#[test]
fn the_calls_table_is_rectangular_and_a_guard_that_never_acts_is_said() {
    let guarded = run(*FAR_NTP_SEEDS.start(), true);
    let mut idle = guarded.score.clone();
    for record in &mut idle.by_candidate.get_mut(&BakeoffCandidate::ProductionGccPhatLsq).expect("production").call_records {
        record.guard_changed_solve_count = Some(0);
    }
    assert!(network_guard_effect_markdown(&[idle]).contains("never acted"));
    let off = run(*FAR_NTP_SEEDS.start(), false);
    assert_eq!(network_guard_effect_markdown(std::slice::from_ref(&off.score)), "");
    let table = production_calls_tsv(&[guarded.score, off.score]);
    let widths: Vec<usize> = table.lines().map(|line| line.split('\t').count()).collect();
    assert_eq!(widths, vec![widths[0]; 3], "{table}");
}
