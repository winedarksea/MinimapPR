use super::*;

fn mask_with_gap(length: usize, gap_start: usize, gap_length: usize) -> Vec<bool> {
    (0..length)
        .map(|index| !(gap_start..gap_start + gap_length).contains(&index))
        .collect()
}

#[test]
fn fully_covered_masks_build_no_pair_coverage() {
    let full = vec![true; 100];
    assert!(SensorPairCoverage::from_coverage_masks(
        PairCoveragePolicy::default(),
        &[&full, &full, &[]],
        16_000
    )
    .is_none());
}

#[test]
fn disjoint_gaps_each_passing_the_channel_gate_fail_the_joint_rule() {
    // Each channel keeps 90 % (passes 0.85 alone); jointly only 80 %.
    let mask_a = mask_with_gap(100, 10, 10);
    let mask_b = mask_with_gap(100, 60, 10);
    let full = vec![true; 100];
    let coverage = SensorPairCoverage::from_coverage_masks(
        PairCoveragePolicy::default(),
        &[&mask_a, &mask_b, &full],
        16_000,
    )
    .expect("gapped");
    assert_eq!(coverage.sensor_covered_fraction(0), 0.9);
    assert_eq!(coverage.pair_covered_fraction(0, 1), 0.8);
    assert!(!coverage.admits_pair(0, 1));
    assert_eq!(coverage.pair_covered_fraction(0, 2), 0.9);
    assert!(coverage.admits_pair(0, 2));
    assert_eq!(coverage.pair_weight(0, 2), 0.9);
    assert_eq!(coverage.pair_weight(2, 2), 1.0);
}

#[test]
fn overlapping_gaps_count_once() {
    let mask_a = mask_with_gap(100, 10, 10);
    let mask_b = mask_with_gap(100, 15, 10);
    let coverage = SensorPairCoverage::from_coverage_masks(
        PairCoveragePolicy::default(),
        &[&mask_a, &mask_b],
        16_000,
    )
    .expect("gapped");
    assert_eq!(coverage.pair_covered_fraction(0, 1), 0.85);
    assert!(coverage.admits_pair(0, 1));
}

#[test]
fn dilation_extends_each_gap_forward_only() {
    let mask = mask_with_gap(12, 3, 2);
    let dilated = dilate_gaps_forward(&mask, 3);
    let expected: Vec<bool> = (0..12).map(|index| !(3..8).contains(&index)).collect();
    assert_eq!(dilated, expected);
    assert_eq!(dilate_gaps_forward(&mask, 0), mask);
}

#[test]
fn dilation_samples_round_half_to_even_like_python() {
    let policy = |seconds| PairCoveragePolicy {
        gap_dilation_seconds: seconds,
        ..PairCoveragePolicy::default()
    };
    // 2.5 and 3.5 samples: Python round() gives 2 and 4.
    assert_eq!(policy(1.25).gap_dilation_samples(2), 2);
    assert_eq!(policy(1.75).gap_dilation_samples(2), 4);
    assert_eq!(policy(-1.0).gap_dilation_samples(1_000), 0);
}

#[test]
fn a_pair_sharing_no_audio_is_refused_even_at_a_zero_floor() {
    let first_half: Vec<bool> = (0..100).map(|index| index < 50).collect();
    let second_half: Vec<bool> = first_half.iter().map(|covered| !covered).collect();
    let coverage = SensorPairCoverage::from_coverage_masks(
        PairCoveragePolicy {
            minimum_pair_covered_fraction: 0.0,
            ..PairCoveragePolicy::default()
        },
        &[&first_half, &second_half, &[true; 100]],
        16_000,
    )
    .expect("gapped");
    assert_eq!(coverage.pair_covered_fraction(0, 1), 0.0);
    assert!(!coverage.admits_pair(0, 1));
    assert!(coverage.admits_pair(0, 2));
}
