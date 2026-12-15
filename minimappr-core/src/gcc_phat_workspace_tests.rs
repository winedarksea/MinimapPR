//! The workspace (rfft half spectra, lag-only evaluation) against the
//! pre-workspace implementation (full complex FFT + full complex IFFT), kept
//! here verbatim in miniature as the reference: they must agree to float
//! roundoff on every path (direct lag DFT and c2r IFFT, PHAT-beta, banded,
//! positive-lobe, interp 1 and 4).

use num_complex::Complex32;
use rustfft::FftPlanner;

use super::*;
use crate::gcc_phat::GccPhatCorrelation;

fn lcg_window(mut seed: u32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        })
        .collect()
}

/// `source` delayed by `delay` samples plus independent noise.
fn delayed_pair(seed: u32, len: usize, delay: usize, noise_gain: f32) -> (Vec<f32>, Vec<f32>) {
    let source = lcg_window(seed, len + delay);
    let noise_a = lcg_window(seed ^ 0xABCD, len);
    let noise_b = lcg_window(seed ^ 0x1234, len);
    // ch2 leads ch1 by `delay`: a positive lag by the module's convention.
    let ch1 = (0..len)
        .map(|i| source[i] + noise_gain * noise_a[i])
        .collect();
    let ch2 = (0..len)
        .map(|i| source[i + delay] + noise_gain * noise_b[i])
        .collect();
    (ch1, ch2)
}

mod reference {
    use super::*;
    use crate::gcc_phat::{bin_in_band, normalize_band_hz, phase_slope_tau, phat_fft_len};
    use crate::gcc_phat_quality::{gcc_phat_main_lobe_half_width_lags, peak_to_sidelobe_quality};

    fn full_spectrum(samples: &[f32], fft_len: usize) -> Vec<Complex32> {
        let fft = FftPlanner::new().plan_fft_forward(fft_len);
        let mut spectrum: Vec<Complex32> = samples
            .iter()
            .map(|&sample| Complex32::new(sample, 0.0))
            .chain(std::iter::repeat_n(
                Complex32::new(0.0, 0.0),
                fft_len - samples.len(),
            ))
            .collect();
        fft.process(&mut spectrum);
        spectrum
    }

    fn zero_pad_hermitian_spectrum(spectrum: &[Complex32], target_len: usize) -> Vec<Complex32> {
        if target_len <= spectrum.len() {
            return spectrum.to_vec();
        }
        let original_len = spectrum.len();
        let half_len = original_len / 2;
        let mut padded = vec![Complex32::new(0.0, 0.0); target_len];
        padded[0] = spectrum[0];
        padded[1..half_len].copy_from_slice(&spectrum[1..half_len]);
        padded[target_len - (original_len - half_len - 1)..]
            .copy_from_slice(&spectrum[half_len + 1..]);
        padded[half_len] = spectrum[half_len] * 0.5;
        padded[target_len - half_len] = spectrum[half_len] * 0.5;
        padded
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn correlation(
        ch1: &[f32],
        ch2: &[f32],
        sample_rate_hz: u32,
        max_tau_s: f32,
        band_hz: Option<[f32; 2]>,
        phat_beta: Option<f32>,
        interp_factor: usize,
        positive_peak_only: bool,
    ) -> GccPhatCorrelation {
        let n = ch1.len().min(ch2.len());
        let fft_len = phat_fft_len(n);
        let x1 = full_spectrum(&ch1[..n], fft_len);
        let x2 = full_spectrum(&ch2[..n], fft_len);
        let effective_band = normalize_band_hz(band_hz, sample_rate_hz);
        let mut cross_spectrum: Vec<Complex32> = x1
            .iter()
            .zip(&x2)
            .enumerate()
            .map(|(bin, (a, b))| {
                if !bin_in_band(bin, fft_len, sample_rate_hz, effective_band) {
                    return Complex32::new(0.0, 0.0);
                }
                let cross = a * b.conj();
                let magnitude = cross.norm();
                if magnitude <= 1e-9 {
                    Complex32::new(0.0, 0.0)
                } else {
                    match phat_beta {
                        None => cross / magnitude,
                        Some(beta) => cross / magnitude.powf(beta),
                    }
                }
            })
            .collect();
        if phat_beta.is_some() {
            let (sum, count) = cross_spectrum
                .iter()
                .map(|value| value.norm())
                .filter(|magnitude| *magnitude > 0.0)
                .fold((0.0_f64, 0_usize), |(sum, count), m| {
                    (sum + f64::from(m), count + 1)
                });
            if count > 0 && sum > 0.0 {
                let scale = (count as f64 / sum) as f32;
                cross_spectrum.iter_mut().for_each(|value| *value *= scale);
            }
        }
        let upsampled_fft_len = fft_len * interp_factor;
        let mut correlation = zero_pad_hermitian_spectrum(&cross_spectrum, upsampled_fft_len);
        FftPlanner::new()
            .plan_fft_inverse(upsampled_fft_len)
            .process(&mut correlation);
        let scale = 1.0 / upsampled_fft_len as f32;
        let lag = ((f64::from(max_tau_s).max(1.0 / f64::from(sample_rate_hz)))
            * f64::from(sample_rate_hz)
            * interp_factor as f64)
            .ceil() as usize;
        let lag = lag.clamp(1, upsampled_fft_len / 2);
        let value_at = |signed: isize| {
            correlation[signed.rem_euclid(upsampled_fft_len as isize) as usize].re * scale
        };
        let search = |value: f32| {
            if positive_peak_only {
                value.max(0.0)
            } else {
                value.abs()
            }
        };
        let lags: Vec<isize> = (-(lag as isize)..=lag as isize).collect();
        let lags_seconds = lags
            .iter()
            .map(|&l| l as f32 / (sample_rate_hz as f32 * interp_factor as f32))
            .collect();
        let magnitudes: Vec<f32> = lags.iter().map(|&l| search(value_at(l))).collect();
        let (peak_index, peak_value) = magnitudes.iter().copied().enumerate().fold(
            (0, magnitudes[0]),
            |best, (index, value)| if value > best.1 { (index, value) } else { best },
        );
        let mut delay_samples = (peak_index as f32
            + super::super::parabolic_offset(&magnitudes, peak_index)
            - lag as f32)
            / interp_factor as f32;
        let parabolic_tau_s = delay_samples / sample_rate_hz as f32;
        if parabolic_tau_s.abs() <= DEFAULT_PHASE_SLOPE_MAX_TAU_S {
            if let Some(phase_tau_s) =
                phase_slope_tau(&x1, &x2, fft_len, sample_rate_hz, effective_band, max_tau_s)
            {
                if (phase_tau_s - parabolic_tau_s).abs() < 1.0 / sample_rate_hz as f32 {
                    delay_samples = phase_tau_s * sample_rate_hz as f32;
                }
            }
        }
        let window: Vec<f32> = lags.iter().map(|&l| value_at(l)).collect();
        let ratio =
            positive_peak_only.then(|| super::super::negative_to_positive_peak_ratio(&window));
        let circular: Vec<f32> = correlation
            .iter()
            .map(|value| (value.re * scale).abs())
            .collect();
        let confidence = peak_to_sidelobe_quality(
            &circular,
            peak_index as isize - lag as isize,
            lag,
            gcc_phat_main_lobe_half_width_lags(sample_rate_hz, interp_factor, effective_band),
        );
        GccPhatCorrelation {
            lags_seconds,
            magnitudes,
            tdoa: TdoaResult {
                delay_samples,
                lag_seconds: delay_samples / sample_rate_hz as f32,
                confidence,
                peak_value,
                negative_to_positive_peak_ratio: ratio,
            },
        }
    }
}

/// Roundoff-level agreement: correlation values within a few f32 ulps of
/// the window's largest value, and the derived scalars to match.
fn assert_matches_reference(
    label: &str,
    actual: &GccPhatCorrelation,
    expected: &GccPhatCorrelation,
) {
    const VALUE_TOLERANCE_OF_PEAK: f32 = 2e-5;
    assert_eq!(
        actual.lags_seconds, expected.lags_seconds,
        "{label}: lag grid"
    );
    let peak = expected
        .magnitudes
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
        .max(1e-6);
    for (index, (a, e)) in actual
        .magnitudes
        .iter()
        .zip(&expected.magnitudes)
        .enumerate()
    {
        assert!(
            (a - e).abs() <= VALUE_TOLERANCE_OF_PEAK * peak,
            "{label}: magnitude[{index}] {a} vs {e}"
        );
    }
    let (a, e) = (&actual.tdoa, &expected.tdoa);
    assert!(
        (a.peak_value - e.peak_value).abs() <= VALUE_TOLERANCE_OF_PEAK * peak,
        "{label}: peak"
    );
    assert!(
        (a.delay_samples - e.delay_samples).abs() <= 1e-3,
        "{label}: delay {} vs {}",
        a.delay_samples,
        e.delay_samples
    );
    assert!(
        (a.confidence - e.confidence).abs() <= 1e-4,
        "{label}: confidence {} vs {}",
        a.confidence,
        e.confidence
    );
    match (
        a.negative_to_positive_peak_ratio,
        e.negative_to_positive_peak_ratio,
    ) {
        (None, None) => {}
        (Some(a), Some(e)) => assert!(
            (a.is_nan() && e.is_nan()) || a == e || (a - e).abs() <= 1e-3 * e.abs().max(1.0),
            "{label}: polarity ratio {a} vs {e}"
        ),
        other => panic!("{label}: polarity ratio presence {other:?}"),
    }
}

#[test]
fn workspace_matches_the_complex_fft_reference_on_every_path() {
    let bands = [
        None,
        Some([50.0, 3_430.0]),
        Some([0.0, 0.0]),
        Some([1_000.0, 3_200.0]),
        Some([50.0, 11_000.0]),
    ];
    let mut workspace = GccPhatWorkspace::new();
    let mut paths_seen = [false; 2];
    for (case_index, &(len, sample_rate_hz, max_tau_s, delay)) in [
        (512_usize, 16_000_u32, 2.1e-4_f32, 2_usize),
        (1_280, 16_000, 2.1e-4, 3),
        (1_536, 48_000, 1.0e-4, 1),
        (1_536, 48_000, 0.012, 40),
        (4_096, 16_000, 5.0e-4, 3),
        (300, 16_000, 10.0, 7),
        (3, 16_000, 1.0e-4, 0),
    ]
    .iter()
    .enumerate()
    {
        let (ch1, ch2) = delayed_pair(case_index as u32 + 11, len, delay, 0.3);
        for band_hz in bands {
            for phat_beta in [None, Some(0.8)] {
                for interp_factor in [1, 4] {
                    for positive_peak_only in [false, true] {
                        let fft_len = phat_fft_len(len);
                        let x1 = workspace.forward_spectrum(&ch1, fft_len, None);
                        let x2 = workspace.forward_spectrum(&ch2, fft_len, None);
                        let actual = workspace.correlation_from_spectra(
                            &x1,
                            &x2,
                            fft_len,
                            sample_rate_hz,
                            max_tau_s,
                            band_hz,
                            phat_beta,
                            interp_factor,
                            positive_peak_only,
                            DEFAULT_PHASE_SLOPE_MAX_TAU_S,
                        );
                        let expected = reference::correlation(
                            &ch1,
                            &ch2,
                            sample_rate_hz,
                            max_tau_s,
                            band_hz,
                            phat_beta,
                            interp_factor,
                            positive_peak_only,
                        );
                        let label = format!(
                            "len {len} sr {sample_rate_hz} tau {max_tau_s} band {band_hz:?} beta {phat_beta:?} interp {interp_factor} pos {positive_peak_only}"
                        );
                        assert_matches_reference(&label, &actual, &expected);
                        paths_seen[usize::from(workspace.last_call_used_lag_dft)] = true;
                    }
                }
            }
        }
    }
    assert_eq!(
        paths_seen,
        [true, true],
        "both the c2r IFFT and the direct lag DFT ran"
    );
}

#[test]
fn compact_pairs_take_the_direct_path_and_km_pairs_the_ifft() {
    // Sidecar tetra window: 1280 samples -> fft 4096, interp 4 -> 16384;
    // 50-3266 Hz is ~830 bins, ring ~27 lags.
    assert!(use_lag_dft(16_384, 830, 27));
    // Cross-node km pair: the lag window spans most of the circle.
    assert!(!use_lag_dft(16_384, 2_049, 3_000));
}

#[test]
fn workspace_reuse_is_deterministic_across_geometries() {
    let mut workspace = GccPhatWorkspace::new();
    let (ch1, ch2) = delayed_pair(5, 1_280, 2, 0.2);
    let first = workspace.phat_correlation(&ch1, &ch2, 16_000, 2.1e-4, Some([50.0, 3_266.0]), 4);
    // A different geometry in between must not disturb the cached table.
    let (wide1, wide2) = delayed_pair(6, 1_536, 30, 0.2);
    workspace.phat_correlation(&wide1, &wide2, 48_000, 0.012, None, 4);
    let again = workspace.phat_correlation(&ch1, &ch2, 16_000, 2.1e-4, Some([50.0, 3_266.0]), 4);
    let fresh = GccPhatWorkspace::new().phat_correlation(
        &ch1,
        &ch2,
        16_000,
        2.1e-4,
        Some([50.0, 3_266.0]),
        4,
    );
    for other in [&again, &fresh] {
        assert_eq!(first.magnitudes, other.magnitudes);
        assert_eq!(
            first.tdoa.delay_samples.to_bits(),
            other.tdoa.delay_samples.to_bits()
        );
        assert_eq!(
            first.tdoa.confidence.to_bits(),
            other.tdoa.confidence.to_bits()
        );
    }
}

#[test]
fn public_workspace_matches_the_stateless_wrappers() {
    let (ch1, ch2) = delayed_pair(9, 1_024, 2, 0.1);
    let mut workspace = GccPhatWorkspace::new();
    let banded = workspace.gcc_phat_banded(&ch1, &ch2, 16_000, 4, Some([50.0, 3_430.0]));
    let wrapper = crate::gcc_phat::gcc_phat_banded(&ch1, &ch2, 16_000, 4, Some([50.0, 3_430.0]));
    assert_eq!(
        banded.delay_samples.to_bits(),
        wrapper.delay_samples.to_bits()
    );
    assert_eq!(banded.confidence.to_bits(), wrapper.confidence.to_bits());
    assert!(
        (banded.delay_samples - 2.0).abs() < 0.2,
        "{}",
        banded.delay_samples
    );
}
