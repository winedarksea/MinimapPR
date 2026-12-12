use std::collections::BTreeMap;

use super::*;
use crate::dsp_worker::solve_layout_test_fixture::tetra_nodes_layout;

const RELATIVE_DB: f32 = 3.0;

fn states_with_rms(per_channel_rms: &[f32]) -> Vec<LocalizationChannelState> {
    per_channel_rms
        .iter()
        .map(|rms| LocalizationChannelState {
            window: vec![*rms; 64],
            ..LocalizationChannelState::default()
        })
        .collect()
}

fn floor_rms(floor: SolverReferenceChannelFloor) -> f32 {
    let relative = floor
        .noise_floor_relative
        .expect("an active channel always yields a noise floor");
    assert_eq!(relative.relative_db, RELATIVE_DB);
    relative.noise_floor_rms
}

#[test]
fn quietest_active_node_floor_sets_the_bar() {
    let layout = tetra_nodes_layout(&[("noisy", [0.0, 0.0, 0.0]), ("quiet", [30.0, 0.0, 0.0])]);
    let states = states_with_rms(&[1e-2; 8]);
    let tracked = BTreeMap::from([("noisy".to_string(), 1e-2), ("quiet".to_string(), 2e-5)]);
    let all_channels: Vec<usize> = (0..8).collect();
    let floor =
        solver_reference_channel_floor(&layout, &all_channels, &states, &tracked, RELATIVE_DB);
    assert_eq!(floor_rms(floor), 2e-5);
    // The quiet node not active: only the noisy floor applies.
    let noisy_only =
        solver_reference_channel_floor(&layout, &[0, 1, 2, 3], &states, &tracked, RELATIVE_DB);
    assert_eq!(floor_rms(noisy_only), 1e-2);
}

#[test]
fn node_without_a_floor_bootstraps_from_its_own_level_like_the_trigger() {
    let layout = tetra_nodes_layout(&[("seen", [0.0, 0.0, 0.0]), ("new", [30.0, 0.0, 0.0])]);
    let states = states_with_rms(&[3e-4, 3e-4, 3e-4, 3e-4, 1e-4, 2e-4, 1e-4, 1e-4]);
    let all_channels: Vec<usize> = (0..8).collect();

    let tracked = BTreeMap::from([("seen".to_string(), 1e-3)]);
    let floor =
        solver_reference_channel_floor(&layout, &all_channels, &states, &tracked, RELATIVE_DB);
    // Seeded at its own current level, it can never pull the bar below its
    // own window (the seen node's 1e-3 floor is higher).
    assert!((floor_rms(floor) - 2e-4).abs() < 1e-9);

    // ...and digital silence is clamped like the trigger's floor, so it still fails.
    let silent = states_with_rms(&[0.0; 4]);
    let solo = tetra_nodes_layout(&[("muted", [0.0, 0.0, 0.0])]);
    let muted = solver_reference_channel_floor(
        &solo,
        &[0, 1, 2, 3],
        &silent,
        &BTreeMap::new(),
        RELATIVE_DB,
    );
    assert!(floor_rms(muted) > 0.0);
    assert!(muted.rejects(0.0));
}

#[test]
fn no_active_channel_leaves_only_the_absolute_level() {
    let layout = tetra_nodes_layout(&[("a", [0.0, 0.0, 0.0])]);
    let floor = solver_reference_channel_floor(
        &layout,
        &[],
        &states_with_rms(&[1.0; 4]),
        &BTreeMap::new(),
        RELATIVE_DB,
    );
    assert_eq!(floor, SolverReferenceChannelFloor::default());
}

#[test]
fn only_impulse_solves_judge_the_loudest_block_and_sustained_needs_only_to_clear_the_floor() {
    let mut config = DspWorkerConfig::default();
    config
        .detector_families
        .policies
        .policies
        .get_mut(&DetectorFamily::Impulse)
        .unwrap()
        .enabled = true;
    let block_seconds = config.localization_solve.localization_trigger_short_block_seconds;
    assert_eq!(
        solver_reference_level_short_block_seconds(&config, DetectorFamily::Impulse),
        Some(block_seconds)
    );
    for family in [
        DetectorFamily::Broadband,
        DetectorFamily::SustainedNarrowband,
        DetectorFamily::ContinuousSource,
    ] {
        assert_eq!(solver_reference_level_short_block_seconds(&config, family), None, "{family:?}");
    }
    let impulse_disabled = DspWorkerConfig::default();
    assert_eq!(
        solver_reference_level_short_block_seconds(&impulse_disabled, DetectorFamily::Impulse),
        None
    );
    assert_eq!(solver_floor_relative_db(DetectorFamily::Broadband, RELATIVE_DB), RELATIVE_DB);
    assert_eq!(solver_floor_relative_db(DetectorFamily::Impulse, RELATIVE_DB), RELATIVE_DB);
    let sustained_db = solver_floor_relative_db(DetectorFamily::SustainedNarrowband, RELATIVE_DB);
    assert_eq!(sustained_db, SUSTAINED_NARROWBAND_SOLVER_FLOOR_RELATIVE_DB);
    // A -81 dBFS window over a -84 dBFS floor: rejected at 3 dB and by the
    // absolute level, admitted as a sustained solve (above the floor at all).
    let floor_rms = 10f32.powf(-84.0 / 20.0);
    let window_rms = 10f32.powf(-81.2 / 20.0);
    let floor_at = |relative_db: f32| SolverReferenceChannelFloor {
        noise_floor_relative: Some(NoiseFloorRelativeReference { noise_floor_rms: floor_rms, relative_db }),
        ..SolverReferenceChannelFloor::default()
    };
    assert!(floor_at(RELATIVE_DB).rejects(window_rms));
    assert!(!floor_at(sustained_db).rejects(window_rms));
}
