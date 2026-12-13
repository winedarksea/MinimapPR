//! Tests for `configuration_at_sample_rate`.

use crate::stage1::band_analyzer::SubBandEnergyAnalyzer;
use crate::stage1::{Stage1Configuration, Stage1DetectionMode};

#[test]
fn the_device_rate_is_unchanged() {
    let base = Stage1Configuration::for_mode(Stage1DetectionMode::Birds);
    assert_eq!(base.at_sample_rate(48_000).unwrap(), base);
}

#[test]
fn durations_and_band_edges_are_kept_at_16_khz() {
    let base = Stage1Configuration::for_mode(Stage1DetectionMode::LowBand);
    let at_16k = base.at_sample_rate(16_000).unwrap();
    assert_eq!(at_16k.input_sample_rate_hz, 16_000);
    assert_eq!(at_16k.hop_length_samples, 320);
    // 8192 * 16/48 = 2730.67 -> 2731 (half away from zero, as Python mirrors).
    assert_eq!(at_16k.analysis_window_samples, 2731);
    assert_eq!(
        at_16k.history_lowest_band_edge_hz,
        base.history_lowest_band_edge_hz
    );
    // 6 kHz is below 0.95 * 8 kHz: kept.
    assert_eq!(at_16k.history_highest_band_edge_hz, 6_000.0);
    assert_eq!(at_16k.trigger_band_high_hz, 4_000.0);
}

#[test]
fn top_edges_are_clamped_below_nyquist() {
    let base = Stage1Configuration::for_mode(Stage1DetectionMode::Birds);
    let at_16k = base.at_sample_rate(16_000).unwrap();
    assert!((at_16k.history_highest_band_edge_hz - 7_600.0).abs() < 1e-9);
    assert!((at_16k.trigger_band_high_hz - 7_600.0).abs() < 1e-9);
    // Every band still maps to real FFT bins below Nyquist.
    let analyzer = SubBandEnergyAnalyzer::new(&at_16k);
    let highest_bin = at_16k.analysis_window_samples / 2;
    assert!(analyzer
        .band_layouts()
        .iter()
        .all(|layout| layout.first_bin < layout.end_bin && layout.end_bin <= highest_bin));
}

#[test]
fn a_rate_with_no_usable_band_is_an_error() {
    let base = Stage1Configuration::for_mode(Stage1DetectionMode::Birds);
    // Usable top at 1 kHz is 475 Hz, below the 500 Hz lowest edge.
    assert!(base.at_sample_rate(1_000).is_err());
    assert!(base.at_sample_rate(0).is_err());
}
