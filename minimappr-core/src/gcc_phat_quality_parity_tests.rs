//! Pins the GCC-PHAT peak-to-sidelobe quality (`TdoaResult::confidence`) that
//! Python's `minimappr.core.localization.gcc_phat` ports. This side is the
//! reference: it writes `tests/fixtures/gcc_phat_quality_parity_cases.json`
//! (inputs + Rust quality) when `MINIMAPPR_REGENERATE_GCC_PHAT_QUALITY_FIXTURE`
//! is set, and otherwise asserts the committed fixture still matches; the
//! Python test `tests/test_gcc_phat_quality_parity.py` asserts parity.

use super::*;

const FIXTURE_RELATIVE_PATH: &str = "../tests/fixtures/gcc_phat_quality_parity_cases.json";
const REGENERATE_ENV_VAR: &str = "MINIMAPPR_REGENERATE_GCC_PHAT_QUALITY_FIXTURE";
/// The fixture stores Rust's own f32 output, so a rerun must reproduce it
/// to within f32 FFT-planner rounding.
const RUST_SELF_TOLERANCE: f64 = 1.0e-6;
const WINDOW_SAMPLES: usize = 512;
/// Non-512 pair lengths. Only powers of two: Python correlates over
/// `2 * len` bins and Rust over `next_pow2(2 * len)`, so any other length puts
/// the two sides on different FFT grids and their correlations differ.
const SHORT_WINDOW_SAMPLES: usize = 256;
const LONG_WINDOW_SAMPLES: usize = 1_024;

struct QualityCase {
    name: &'static str,
    sample_rate_hz: u32,
    max_tau_s: f32,
    interp_factor: usize,
    band_hz: Option<[f32; 2]>,
    phat_beta: Option<f32>,
    signal: Vec<f32>,
    reference_signal: Vec<f32>,
}

fn lcg_noise(mut seed: u32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 as f32) / (i32::MAX as f32)
        })
        .collect()
}

/// `source` delayed by a whole number of samples, zero-filled at the start.
fn delayed(source: &[f32], delay_samples: usize) -> Vec<f32> {
    (0..source.len())
        .map(|index| {
            if index >= delay_samples {
                source[index - delay_samples]
            } else {
                0.0
            }
        })
        .collect()
}

fn mixed(primary: &[f32], secondary: &[f32], secondary_gain: f32) -> Vec<f32> {
    primary
        .iter()
        .zip(secondary)
        .map(|(a, b)| a + secondary_gain * b)
        .collect()
}

fn three_tap_lowpass(source: &[f32]) -> Vec<f32> {
    (0..source.len())
        .map(|index| {
            let previous = if index > 0 { source[index - 1] } else { 0.0 };
            let next = source.get(index + 1).copied().unwrap_or(0.0);
            (previous + source[index] + next) / 3.0
        })
        .collect()
}

fn quality_cases() -> Vec<QualityCase> {
    let base = lcg_noise(0x1234_5678, WINDOW_SAMPLES);
    let noise_a = lcg_noise(0x0bad_cafe, WINDOW_SAMPLES);
    let noise_b = lcg_noise(0x5eed_f00d, WINDOW_SAMPLES);
    let lowpassed = three_tap_lowpass(&base);
    let short_base = lcg_noise(0x0123_4567, SHORT_WINDOW_SAMPLES);
    let short_noise = lcg_noise(0x0dd0_beef, SHORT_WINDOW_SAMPLES);
    let long_base = lcg_noise(0x7654_3210, LONG_WINDOW_SAMPLES);
    let long_noise = lcg_noise(0x0f0f_0f0f, LONG_WINDOW_SAMPLES);
    vec![
        QualityCase {
            name: "identical_white_noise",
            sample_rate_hz: 16_000,
            max_tau_s: 0.00105,
            interp_factor: 4,
            band_hz: None,
            phat_beta: None,
            signal: base.clone(),
            reference_signal: base.clone(),
        },
        QualityCase {
            name: "integer_delay_three_samples",
            sample_rate_hz: 16_000,
            max_tau_s: 0.00105,
            interp_factor: 4,
            band_hz: None,
            phat_beta: None,
            signal: delayed(&base, 3),
            reference_signal: base.clone(),
        },
        QualityCase {
            name: "delayed_with_independent_noise",
            sample_rate_hz: 16_000,
            max_tau_s: 0.00105,
            interp_factor: 4,
            band_hz: None,
            phat_beta: None,
            signal: mixed(&delayed(&base, 5), &noise_a, 0.8),
            reference_signal: mixed(&base, &noise_b, 0.8),
        },
        QualityCase {
            name: "lowpassed_banded_delay",
            sample_rate_hz: 16_000,
            max_tau_s: 0.00105,
            interp_factor: 4,
            band_hz: Some([50.0, 3_430.0]),
            phat_beta: None,
            signal: delayed(&lowpassed, 2),
            reference_signal: lowpassed.clone(),
        },
        QualityCase {
            name: "phat_beta_highpass_wide_window",
            sample_rate_hz: 16_000,
            max_tau_s: 0.0203,
            interp_factor: 4,
            band_hz: Some([50.0, 0.0]),
            phat_beta: Some(0.7),
            signal: mixed(&delayed(&base, 40), &noise_a, 0.5),
            reference_signal: base.clone(),
        },
        QualityCase {
            name: "uncorrelated_noise",
            sample_rate_hz: 16_000,
            max_tau_s: 0.00105,
            interp_factor: 4,
            band_hz: None,
            phat_beta: None,
            signal: noise_a.clone(),
            reference_signal: noise_b.clone(),
        },
        QualityCase {
            // 5 cm intra-array search window (+-10 lags) is no wider than the
            // 50-3430 Hz main lobe: exercises the widened sidelobe ring.
            name: "intra_array_window_narrower_than_main_lobe",
            sample_rate_hz: 16_000,
            max_tau_s: 0.000_15,
            interp_factor: 4,
            band_hz: Some([50.0, 3_430.0]),
            phat_beta: None,
            signal: mixed(&delayed(&base, 1), &noise_a, 0.5),
            reference_signal: mixed(&base, &noise_b, 0.5),
        },
        QualityCase {
            name: "short_256_window_delayed_with_noise",
            sample_rate_hz: 16_000,
            max_tau_s: 0.00105,
            interp_factor: 4,
            band_hz: Some([50.0, 3_430.0]),
            phat_beta: None,
            signal: mixed(&delayed(&short_base, 4), &short_noise, 0.6),
            reference_signal: short_base.clone(),
        },
        QualityCase {
            name: "long_1024_window_wide_band_interp_2",
            sample_rate_hz: 16_000,
            max_tau_s: 0.005,
            interp_factor: 2,
            band_hz: Some([50.0, 0.0]),
            phat_beta: None,
            signal: mixed(&delayed(&long_base, 25), &long_noise, 0.7),
            reference_signal: long_base.clone(),
        },
        QualityCase {
            // Every lag ties at zero: both sides must pick the first (Rust
            // max_by took the last), which the fixture's lag pins.
            name: "silent_pair_every_lag_ties",
            sample_rate_hz: 16_000,
            max_tau_s: 0.00105,
            interp_factor: 4,
            band_hz: None,
            phat_beta: None,
            signal: vec![0.0; WINDOW_SAMPLES],
            reference_signal: vec![0.0; WINDOW_SAMPLES],
        },
        QualityCase {
            // Non-dyadic f32 inputs on integer boundaries: 0.00025 s * 64 kHz
            // and 64 kHz / (2 * (0.1 + 3999.9)) are exactly 16 and 8 in real
            // numbers, so the ceil depends on f32 rounding; both sides promote
            // the f32 values to f64 first.
            name: "non_dyadic_band_and_window_on_integer_boundaries",
            sample_rate_hz: 16_000,
            max_tau_s: 0.000_25,
            interp_factor: 4,
            band_hz: Some([0.1, 3_999.9]),
            phat_beta: None,
            signal: mixed(&delayed(&base, 2), &noise_a, 0.4),
            reference_signal: mixed(&base, &noise_b, 0.4),
        },
        QualityCase {
            name: "no_interpolation_48k",
            sample_rate_hz: 48_000,
            max_tau_s: 0.000_31,
            interp_factor: 1,
            band_hz: None,
            phat_beta: None,
            signal: mixed(&delayed(&base, 7), &noise_a, 0.3),
            reference_signal: base,
        },
    ]
}

fn rust_tdoa(case: &QualityCase) -> TdoaResult {
    let fft_len = phat_fft_len(case.signal.len());
    let x1 = phat_forward_spectrum(&case.signal, fft_len);
    let x2 = phat_forward_spectrum(&case.reference_signal, fft_len);
    phat_correlation_from_spectra(
        &x1,
        &x2,
        fft_len,
        case.sample_rate_hz,
        case.max_tau_s,
        case.band_hz,
        case.phat_beta,
        case.interp_factor,
    )
    .tdoa
}

fn case_json(case: &QualityCase) -> serde_json::Value {
    serde_json::json!({
        "name": case.name,
        "sample_rate_hz": case.sample_rate_hz,
        "max_tau_s": case.max_tau_s,
        "interp_factor": case.interp_factor,
        "band_hz": case.band_hz,
        "phat_beta": case.phat_beta,
        "signal": case.signal,
        "reference_signal": case.reference_signal,
        "rust_quality": rust_tdoa(case).confidence,
        "rust_lag_seconds": rust_tdoa(case).lag_seconds,
    })
}

#[test]
fn gcc_phat_quality_matches_the_parity_fixture() {
    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_RELATIVE_PATH);
    let cases = quality_cases();
    if std::env::var_os(REGENERATE_ENV_VAR).is_some() {
        let fixture =
            serde_json::json!({ "cases": cases.iter().map(case_json).collect::<Vec<_>>() });
        let text = serde_json::to_string(&fixture).expect("serialize fixture");
        std::fs::write(&fixture_path, text + "\n").expect("write fixture");
        return;
    }
    let text = std::fs::read_to_string(&fixture_path).expect("read fixture");
    let fixture: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
    let fixture_cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(
        fixture_cases.len(),
        cases.len(),
        "regenerate with {REGENERATE_ENV_VAR}=1"
    );
    for (case, fixture_case) in cases.iter().zip(fixture_cases) {
        assert_eq!(fixture_case["name"].as_str(), Some(case.name));
        let expected = fixture_case["rust_quality"].as_f64().expect("rust_quality");
        let actual = f64::from(rust_tdoa(case).confidence);
        assert!(
            (actual - expected).abs() <= RUST_SELF_TOLERANCE,
            "{}: rust quality {actual} drifted from fixture {expected}; regenerate with {REGENERATE_ENV_VAR}=1",
            case.name
        );
    }
}
