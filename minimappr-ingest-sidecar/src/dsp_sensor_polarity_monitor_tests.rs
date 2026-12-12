use super::*;
use minimappr_core::srp_phat::{estimate_tetrahedral_steering, SrpPhatConfig};

const SAMPLE_RATE_HZ: u32 = 16_000;
const WINDOW_SAMPLES: usize = 1_024;
const SOUND_SPEED_MPS: f32 = 343.2;
// A regular tetrahedron of 4.3 cm edges.
const TETRA_OFFSETS_M: [[f32; 3]; 4] = [
    [0.025, 0.025, 0.025],
    [0.025, -0.025, -0.025],
    [-0.025, 0.025, -0.025],
    [-0.025, -0.025, 0.025],
];
const SENSOR_IDS: [&str; 4] = ["tetra:ch0", "tetra:ch1", "tetra:ch2", "tetra:ch3"];

/// Deterministic broadband noise, the same source on every mic shifted by a
/// whole-sample delay (enough for a sign check), `inverted` channels negated.
fn broadband_windows(seed: u64, inverted: &[usize]) -> Vec<Vec<f32>> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let source: Vec<f32> = (0..WINDOW_SAMPLES + 8)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect();
    let delays = [0usize, 1, 2, 1];
    (0..4)
        .map(|channel| {
            let sign = if inverted.contains(&channel) { -1.0 } else { 1.0 };
            source[delays[channel]..delays[channel] + WINDOW_SAMPLES]
                .iter()
                .map(|sample| sign * sample)
                .collect()
        })
        .collect()
}

fn solve_checks(windows: &[Vec<f32>]) -> Vec<PairPolarityCheck> {
    let evaluation = estimate_tetrahedral_steering(
        windows,
        &[0, 1, 2, 3],
        &TETRA_OFFSETS_M,
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        SrpPhatConfig::default(),
    );
    pair_polarity_checks(&evaluation.pair_tdoas, &SENSOR_IDS)
}

#[test]
fn every_intra_array_pair_reports_a_decisive_lobe_ratio() {
    let normal = solve_checks(&broadband_windows(1, &[]));
    assert_eq!(normal.len(), 6);
    assert!(normal
        .iter()
        .all(|check| check.negative_to_positive_peak_ratio <= 0.5));
    let inverted = solve_checks(&broadband_windows(1, &[2]));
    for check in &inverted {
        let joins_inverted = check.sensor_a == "tetra:ch2" || check.sensor_b == "tetra:ch2";
        assert_eq!(
            check.negative_to_positive_peak_ratio >= 2.0,
            joins_inverted,
            "{check:?}"
        );
    }
}

#[test]
fn monitor_flags_only_the_inverted_mic_once_it_has_enough_pairs() {
    let mut monitor = SensorPolarityMonitor::new(SensorPolarityCheckConfig {
        min_decisive_pairs: 12,
        ..SensorPolarityCheckConfig::default()
    });
    for seed in 0..8 {
        monitor.record(&solve_checks(&broadband_windows(seed, &[2])));
        if seed == 2 {
            // 3 solves x 3 pairs on ch2: still under the minimum.
            assert!(monitor.suspected_inverted_sensors().is_empty());
        }
    }
    let snapshot = monitor.snapshot();
    assert_eq!(snapshot.sensors_suspected_inverted_polarity, vec!["tetra:ch2"]);
    assert_eq!(snapshot.localization_polarity_inverted_pair_count, 3 * 8);
    assert_eq!(snapshot.localization_polarity_decisive_pair_count, 6 * 8);
}

#[test]
fn monitor_stays_quiet_on_a_correctly_wired_array_and_ignores_tonal_pairs() {
    let mut monitor = SensorPolarityMonitor::new(SensorPolarityCheckConfig {
        min_decisive_pairs: 12,
        ..SensorPolarityCheckConfig::default()
    });
    for seed in 0..8 {
        monitor.record(&solve_checks(&broadband_windows(seed, &[])));
    }
    let tonal = |ratio: f32| PairPolarityCheck {
        sensor_a: "a".to_string(),
        sensor_b: "b".to_string(),
        negative_to_positive_peak_ratio: ratio,
    };
    monitor.record(&[tonal(1.1), tonal(0.9), tonal(f32::NAN)]);
    let snapshot = monitor.snapshot();
    assert!(snapshot.sensors_suspected_inverted_polarity.is_empty());
    assert_eq!(snapshot.localization_polarity_decisive_pair_count, 6 * 8);
    assert_eq!(snapshot.localization_polarity_inverted_pair_count, 0);
}

#[test]
fn a_nothing_positive_window_counts_as_inverted() {
    let mut monitor = SensorPolarityMonitor::new(SensorPolarityCheckConfig {
        min_decisive_pairs: 1,
        ..SensorPolarityCheckConfig::default()
    });
    monitor.record(&[PairPolarityCheck {
        sensor_a: "a".to_string(),
        sensor_b: "b".to_string(),
        negative_to_positive_peak_ratio: f32::INFINITY,
    }]);
    assert_eq!(monitor.suspected_inverted_sensors(), vec!["a", "b"]);
}

#[test]
fn cross_node_pairs_carry_no_lobe_ratio() {
    let windows = broadband_windows(4, &[]);
    let evaluation = minimappr_core::srp_phat::estimate_tetrahedral_steering_with_solve_constraints(
        &windows,
        &[0, 1, 2, 3],
        &TETRA_OFFSETS_M,
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        SrpPhatConfig::default(),
        minimappr_core::srp_phat::SolveChannelConstraints {
            array_index_by_channel: Some(&[0, 0, 1, 1]),
            ..Default::default()
        },
    );
    let checks = pair_polarity_checks(&evaluation.pair_tdoas, &SENSOR_IDS);
    let pairs: Vec<(&str, &str)> = checks
        .iter()
        .map(|check| (check.sensor_a.as_str(), check.sensor_b.as_str()))
        .collect();
    assert_eq!(pairs, vec![("tetra:ch0", "tetra:ch1"), ("tetra:ch2", "tetra:ch3")]);
}

#[test]
fn launch_config_bounds_match_python_settings() {
    assert!(SensorPolarityCheckConfig::default().validated().is_ok());
    for invalid in [
        SensorPolarityCheckConfig { decisive_lobe_ratio: 1.0, ..Default::default() },
        SensorPolarityCheckConfig { min_decisive_pairs: 0, ..Default::default() },
        SensorPolarityCheckConfig { inverted_fraction: 0.5, ..Default::default() },
        SensorPolarityCheckConfig { inverted_fraction: 1.01, ..Default::default() },
    ] {
        assert!(invalid.validated().is_err(), "{invalid:?}");
    }
}

#[test]
fn a_dead_channel_gives_no_decisive_pairs() {
    let mut windows = broadband_windows(2, &[]);
    windows[3].iter_mut().for_each(|sample| *sample = 0.0);
    let checks = solve_checks(&windows);
    for check in &checks {
        let joins_dead = check.sensor_a == "tetra:ch3" || check.sensor_b == "tetra:ch3";
        assert_eq!(check.negative_to_positive_peak_ratio.is_nan(), joins_dead, "{check:?}");
    }
    let mut monitor = SensorPolarityMonitor::new(SensorPolarityCheckConfig {
        min_decisive_pairs: 1,
        ..SensorPolarityCheckConfig::default()
    });
    monitor.record(&checks);
    assert!(monitor.suspected_inverted_sensors().is_empty());
    assert_eq!(monitor.snapshot().localization_polarity_decisive_pair_count, 3);
}

#[test]
fn an_operator_flip_change_restarts_that_sensors_counts_and_clears_its_flag() {
    let mut monitor = SensorPolarityMonitor::new(SensorPolarityCheckConfig {
        min_decisive_pairs: 12,
        ..SensorPolarityCheckConfig::default()
    });
    monitor.follow_operator_flips("tetra", 4, 0);
    for seed in 0..8 {
        monitor.record(&solve_checks(&broadband_windows(seed, &[2])));
    }
    assert_eq!(monitor.suspected_inverted_sensors(), vec!["tetra:ch2"]);
    // Re-following the same flips changes nothing.
    monitor.follow_operator_flips("tetra", 4, 0);
    assert_eq!(monitor.suspected_inverted_sensors(), vec!["tetra:ch2"]);
    // Operator flips ch2: its flag clears at once and its counts restart.
    monitor.follow_operator_flips("tetra", 4, 0b0100);
    assert!(monitor.suspected_inverted_sensors().is_empty());
    for seed in 0..8 {
        // Ingest now negates ch2, so the solver sees a correctly wired array.
        monitor.record(&solve_checks(&broadband_windows(seed, &[])));
    }
    assert!(monitor.suspected_inverted_sensors().is_empty());
}
