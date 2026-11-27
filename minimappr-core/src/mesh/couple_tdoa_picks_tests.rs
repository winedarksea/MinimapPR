//! Couple pick combination (honest σ) and the call-band limits.

use super::*;

const CARRIER_HZ: f64 = 5_400.0;
const LAG_STEP_S: f64 = 1.0 / 192_000.0;

fn band(low_hz: f32, high_hz: f32) -> FrequencyBandHz {
    FrequencyBandHz { low_hz, high_hz }
}

/// A narrowband GCC curve: carrier fringes under a Gaussian envelope of
/// `envelope_sigma_s`, peaking at `true_lag_s`.
fn narrowband_curve(true_lag_s: f64, envelope_sigma_s: f64) -> PairCorrelationCurve {
    let lags_s: Vec<f64> = (-1_000..=1_000).map(|index| f64::from(index) * LAG_STEP_S).collect();
    let fine_values: Vec<f64> = lags_s
        .iter()
        .map(|lag| {
            let offset = lag - true_lag_s;
            (std::f64::consts::TAU * CARRIER_HZ * offset).cos() * (-0.5 * (offset / envelope_sigma_s).powi(2)).exp()
        })
        .collect();
    PairCorrelationCurve {
        sensor_a: "1".into(),
        sensor_b: "2".into(),
        lags_s,
        values: fine_values.clone(),
        effective_bandwidth_hz: 300.0,
        used_envelope: false,
        weight_sum: 1.0,
        fine_values,
        centre_frequency_hz: CARRIER_HZ,
    }
}

#[test]
fn a_narrowband_curve_reports_its_adjacent_cycle_and_a_broadband_one_does_not() {
    let narrow = pick_from_curve(&narrowband_curve(1.0e-3, 3.0e-3), "2");
    assert!((narrow.tdoa_s - 1.0e-3).abs() < 2.0 * LAG_STEP_S, "{narrow:?}");
    assert!(narrow.adjacent_cycle_peak_ratio > 0.95, "{narrow:?}");
    assert!((narrow.carrier_period_s - 1.0 / CARRIER_HZ).abs() < 1e-12);
    let reversed = pick_from_curve(&narrowband_curve(1.0e-3, 3.0e-3), "1");
    assert!((reversed.tdoa_s + 1.0e-3).abs() < 2.0 * LAG_STEP_S, "sensor_a is the template: τ = −lag");
    let broadband = pick_from_curve(&narrowband_curve(1.0e-3, 0.05e-3), "2");
    assert!(broadband.adjacent_cycle_peak_ratio < 0.1, "{broadband:?}");
}

#[test]
fn agreeing_frames_on_an_ambiguous_carrier_keep_about_a_period_of_sigma() {
    let config = CoupleBearingConfig::default();
    let period_s = 1.0 / CARRIER_HZ;
    // Every frame slipped the same cycle: identical picks, no spread.
    let picks: Vec<PairTdoaPick> =
        (0..6).map(|_| PairTdoaPick { tdoa_s: 1.656e-3, peak_value: 0.95, adjacent_cycle_peak_ratio: 0.98, carrier_period_s: period_s }).collect();
    let combined = combine_pair_picks(&picks, &config).expect("combined");
    assert_eq!(combined.spread_sigma_s, config.pick_sigma_floor_s);
    let expected = (0.98 - 0.5) / 0.5 * config.cycle_ambiguity_sigma_carrier_periods * period_s;
    assert!((combined.cycle_ambiguity_sigma_s - expected).abs() < 1e-12, "{combined:?}");
    assert!(2.0 * combined.sigma_s >= period_s, "a one-cycle slip must sit within 2σ: {combined:?}");
    let clean: Vec<PairTdoaPick> = picks.iter().map(|pick| PairTdoaPick { adjacent_cycle_peak_ratio: 0.3, ..*pick }).collect();
    assert_eq!(combine_pair_picks(&clean, &config).expect("clean").cycle_ambiguity_sigma_s, 0.0);
}

#[test]
fn correlated_frames_do_not_shrink_sigma_by_root_n() {
    let config = CoupleBearingConfig::default();
    let offsets = [-1.5, -1.0, -0.5, 0.0, 0.0, 0.5, 1.0, 1.5];
    let picks: Vec<PairTdoaPick> = offsets.iter().map(|offset| PairTdoaPick::unambiguous(1.0e-3 + offset * 60e-6, 0.8)).collect();
    let combined = combine_pair_picks(&picks, &config).expect("combined");
    assert_eq!(combined.contributing_onset_frames, offsets.len());
    let standard_deviation = (offsets.iter().map(|offset| (offset * 60e-6_f64).powi(2)).sum::<f64>() / offsets.len() as f64).sqrt();
    let expected = standard_deviation / config.maximum_effective_independent_onset_frames.sqrt();
    assert!((combined.spread_sigma_s - expected).abs() < 1e-9, "{combined:?}");
}

#[test]
fn frames_split_between_two_lags_widen_sigma_by_the_disagreement() {
    let config = CoupleBearingConfig::default();
    // Rendered end-fire: two clusters 1.17 ms apart, the wrong one won.
    let picks = [
        PairTdoaPick::unambiguous(-4.458e-3, 0.84),
        PairTdoaPick::unambiguous(-3.208e-3, 0.92),
        PairTdoaPick::unambiguous(-4.021e-3, 0.91),
        PairTdoaPick::unambiguous(-3.094e-3, 0.87),
    ];
    let combined = combine_pair_picks(&picks, &config).expect("combined");
    assert!(combined.disagreement_sigma_s > 500e-6, "{combined:?}");
    assert!(combined.sigma_s >= combined.disagreement_sigma_s);
}

#[test]
fn the_call_band_is_widened_capped_and_refused_outside_the_onset_band() {
    let config = CoupleBearingConfig::default();
    let full = OnsetClusteringConfig::default();
    let normal = couple_onset_config(&full, band(2_500.0, 4_500.0), &config).expect("in band");
    assert_eq!((normal.band_min_hz, normal.band_max_hz), (2_000.0, 5_000.0));
    assert!(normal.subband_count >= config.minimum_call_subband_count);
    let broadband = couple_onset_config(&full, band(500.0, 12_000.0), &config).expect("capped");
    assert!((broadband.band_max_hz - broadband.band_min_hz - config.maximum_call_band_width_hz).abs() < 1e-9, "{broadband:?}");
    assert!(((broadband.band_min_hz + broadband.band_max_hz) / 2.0 - 6_250.0).abs() < 1e-9, "centred on the call band");
    let above = couple_onset_config(&full, band(13_000.0, 15_000.0), &config);
    assert!(matches!(above, Err(CoupleCallBandError::OutsideOnsetBand { .. })), "{above:?}");
    let inverted = couple_onset_config(&full, band(5_000.0, 3_000.0), &config);
    assert!(matches!(inverted, Err(CoupleCallBandError::InvalidCallBand { .. })), "{inverted:?}");
    let barely = couple_onset_config(&full, band(11_800.0, 13_000.0), &config);
    assert!(barely.is_ok(), "a call grazing the top still overlaps by its margin: {barely:?}");
}
