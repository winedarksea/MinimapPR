//! GCC-PHAT pair quality (`TdoaResult::confidence`): `peak / (peak + mean of
//! the SIDELOBE_COUNT largest sidelobes)`, with sidelobes taken *outside the
//! peak's main lobe*. Without that exclusion the "sidelobes" of an
//! interp-upsampled correlation are the peak's own neighbours and the ratio
//! sits near 0.5 at every SNR. Python `minimappr/core/gcc_phat_quality.py` is
//! the exact port; `tests/fixtures/gcc_phat_quality_parity_cases.json` pins both.

/// Mean of this many largest out-of-main-lobe magnitudes is the sidelobe level.
pub(crate) const GCC_PHAT_SIDELOBE_COUNT: usize = 3;

/// Main-lobe half-width of the PHAT correlation, in upsampled lags.
///
/// PHAT whitens the kept band flat, so the correlation is the band's impulse
/// response `cos(pi (lo + hi) t) * sin(pi (hi - lo) t) / t`, whose first null
/// is `1 / (2 (lo + hi))` seconds (the cosine always nulls first): one
/// original-rate sample for a full band, wider for a low ceiling. `ceil` of
/// the null in upsampled lags also covers the up to half-lag offset of the
/// discrete peak from the true one. `effective_band_hz` is the
/// `normalize_band_hz` output (`None` = 0..Nyquist). Computed in f64 exactly
/// as Python does so the integer always matches.
pub(crate) fn gcc_phat_main_lobe_half_width_lags(
    sample_rate_hz: u32,
    interp_factor: usize,
    effective_band_hz: Option<[f32; 2]>,
) -> usize {
    let [low_hz, high_hz] = effective_band_hz.unwrap_or([0.0, sample_rate_hz as f32 * 0.5]);
    let first_null_lags = (f64::from(sample_rate_hz) * interp_factor as f64)
        / (2.0 * (f64::from(low_hz) + f64::from(high_hz)));
    (first_null_lags.ceil() as usize).max(1)
}

/// Quality in [0, 1] of the search-window peak at signed lag `peak_lag`.
///
/// `circular_magnitudes` is the whole `|circular correlation|` (index = lag
/// mod length). Sidelobe candidates are the lags within `search_lag_count +
/// main_lobe_half_width_lags + GCC_PHAT_SIDELOBE_COUNT` of zero (capped so no
/// lag appears twice on the circle) whose circular distance from the peak
/// exceeds the main-lobe half-width. The widening is unconditional, not a
/// fallback: every in-window peak gets at least `GCC_PHAT_SIDELOBE_COUNT`
/// candidates even when the physical search window (e.g. a 5 cm intra-array
/// pair) is no wider than the main lobe itself.
///
/// Explicit results: `0.0` when the peak is zero or the correlation is too
/// short to hold any lag outside the main lobe (quality unmeasurable); `1.0`
/// when the peak is positive and every sidelobe is exactly zero.
pub(crate) fn peak_to_sidelobe_quality(
    circular_magnitudes: &[f32],
    peak_lag: isize,
    search_lag_count: usize,
    main_lobe_half_width_lags: usize,
) -> f32 {
    let length = circular_magnitudes.len();
    if length == 0 {
        return 0.0;
    }
    let circular_index = |lag: isize| lag.rem_euclid(length as isize) as usize;
    let peak_value = circular_magnitudes[circular_index(peak_lag)];
    if peak_value <= 0.0 {
        return 0.0;
    }
    let ring_half_width = (search_lag_count + main_lobe_half_width_lags + GCC_PHAT_SIDELOBE_COUNT)
        .min((length - 1) / 2) as isize;
    let mut candidates: Vec<f32> = (-ring_half_width..=ring_half_width)
        .filter(|&lag| {
            let forward_distance = circular_index(lag - peak_lag);
            forward_distance.min(length - forward_distance) > main_lobe_half_width_lags
        })
        .map(|lag| circular_magnitudes[circular_index(lag)])
        .collect();
    if candidates.is_empty() {
        return 0.0;
    }
    // Only the top few values are read. Selecting them first is O(n) instead
    // of a full O(n log n) sort; km pairs' rings span thousands of lags, and
    // the full sort was ~46% of the 5-node km SRP solve. Sorting the selected prefix keeps
    // the summation order, so the result is bit-identical to a full sort.
    let sidelobe_count = candidates.len().min(GCC_PHAT_SIDELOBE_COUNT);
    if sidelobe_count < candidates.len() {
        candidates.select_nth_unstable_by(sidelobe_count - 1, |left, right| right.total_cmp(left));
        candidates.truncate(sidelobe_count);
    }
    candidates.sort_by(|left, right| right.total_cmp(left));
    let sidelobe_mean = candidates[..sidelobe_count].iter().sum::<f32>() / sidelobe_count as f32;
    if sidelobe_mean <= 0.0 {
        return 1.0;
    }
    (peak_value / (peak_value + sidelobe_mean)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn main_lobe_is_one_sample_per_interp_for_a_full_band() {
        assert_eq!(gcc_phat_main_lobe_half_width_lags(16_000, 4, None), 4);
        assert_eq!(gcc_phat_main_lobe_half_width_lags(48_000, 1, None), 1);
        // 50-3430 Hz: first null 16000 * 4 / (2 * 3480) = 9.2 lags.
        assert_eq!(gcc_phat_main_lobe_half_width_lags(16_000, 4, Some([50.0, 3_430.0])), 10);
    }

    #[test]
    fn main_lobe_neighbours_are_not_sidelobes() {
        // A peak with a wide main lobe and a lone true sidelobe at lag 8.
        let mut magnitudes = vec![0.0_f32; 64];
        for (lag, value) in [(0_isize, 1.0_f32), (1, 0.9), (-1, 0.9), (2, 0.6), (-2, 0.6), (8, 0.25)] {
            magnitudes[lag.rem_euclid(64) as usize] = value;
        }
        let quality = peak_to_sidelobe_quality(&magnitudes, 0, 10, 2);
        let expected = 1.0 / (1.0 + 0.25 / 3.0);
        assert!((quality - expected).abs() < 1e-6, "{quality}");
    }

    #[test]
    fn explicit_results_for_degenerate_correlations() {
        assert_eq!(peak_to_sidelobe_quality(&[], 0, 1, 1), 0.0);
        assert_eq!(peak_to_sidelobe_quality(&[0.0; 16], 0, 1, 1), 0.0);
        // Too short to hold any lag outside a 2-lag main lobe.
        assert_eq!(peak_to_sidelobe_quality(&[1.0, 0.5, 0.5, 0.5, 0.5], 0, 2, 2), 0.0);
        let mut isolated = vec![0.0_f32; 32];
        isolated[0] = 1.0;
        assert_eq!(peak_to_sidelobe_quality(&isolated, 0, 4, 1), 1.0);
    }

    #[test]
    fn main_lobe_zone_wraps_around_the_circle() {
        // 16-lag circle, ring lags -7..=7. The peak at lag 7 (index 7) is
        // circularly 2 lags from lag -7 (index 9), so that neighbour is in the
        // zone even though the signed lag difference is 14; lag 1 is outside.
        let mut magnitudes = vec![0.0_f32; 16];
        magnitudes[7] = 1.0;
        magnitudes[9] = 0.8;
        magnitudes[5] = 0.8;
        magnitudes[1] = 0.5;
        let quality = peak_to_sidelobe_quality(&magnitudes, 7, 7, 2);
        let expected = 1.0 / (1.0 + 0.5 / 3.0);
        assert!((quality - expected).abs() < 1e-6, "{quality}");
    }

    /// Mean quality of `TRIALS` delayed-noise pairs at each SNR, through the
    /// production `phat_correlation` (50-3430 Hz band, interp 4, 16 kHz).
    fn mean_quality_at_snr(snr_db: Option<f32>) -> f32 {
        const TRIALS: u32 = 32;
        const WINDOW: usize = 512;
        const DELAY: usize = 3;
        const SAMPLE_RATE_HZ: u32 = 16_000;
        let mut total = 0.0_f32;
        for trial in 0..TRIALS {
            let source = lcg_noise(0x1000 + trial, WINDOW + DELAY);
            let noise_a = lcg_noise(0x2000 + trial, WINDOW);
            let noise_b = lcg_noise(0x3000 + trial, WINDOW);
            let (signal, reference): (Vec<f32>, Vec<f32>) = match snr_db {
                None => (noise_a, noise_b),
                Some(snr_db) => {
                    let noise_gain = 10.0_f32.powf(-snr_db / 20.0);
                    (
                        (0..WINDOW).map(|i| source[i] + noise_gain * noise_a[i]).collect(),
                        (0..WINDOW).map(|i| source[i + DELAY] + noise_gain * noise_b[i]).collect(),
                    )
                }
            };
            total += crate::gcc_phat::phat_correlation(
                &signal,
                &reference,
                SAMPLE_RATE_HZ,
                0.001_05,
                Some([50.0, 3_430.0]),
                4,
            )
            .tdoa
            .confidence;
        }
        total / TRIALS as f32
    }

    fn lcg_noise(mut seed: u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 as f32) / (i32::MAX as f32)
            })
            .collect()
    }

    /// Regression for the no-exclusion metric, which sat at ~0.51 at every SNR
    /// and scored uncorrelated noise *above* a 0 dB pair.
    #[test]
    fn quality_falls_with_snr_and_separates_noise_from_zero_db() {
        // (higher SNR, lower SNR, minimum drop): the Python twin's margins,
        // on well-separated points (measured here 0.798/0.726/0.550). Above
        // ~10 dB the ratio saturates (~0.81), so 40->10 dB is within trial
        // noise; -10 dB and uncorrelated (0.533) are indistinguishable.
        const SNR_STEPS_WITH_MIN_DROP: [(f32, f32, f32); 2] = [(10.0, 0.0, 0.04), (0.0, -10.0, 0.1)];
        const NOISE_BELOW_ZERO_DB_MARGIN: f32 = 0.1;
        for (higher_snr_db, lower_snr_db, min_drop) in SNR_STEPS_WITH_MIN_DROP {
            let higher = mean_quality_at_snr(Some(higher_snr_db));
            let lower = mean_quality_at_snr(Some(lower_snr_db));
            assert!(
                higher - lower > min_drop,
                "{higher_snr_db} dB {higher} -> {lower_snr_db} dB {lower}: drop below {min_drop}"
            );
        }
        let zero_db = mean_quality_at_snr(Some(0.0));
        let uncorrelated = mean_quality_at_snr(None);
        assert!(
            uncorrelated < zero_db - NOISE_BELOW_ZERO_DB_MARGIN,
            "uncorrelated {uncorrelated} not clearly below 0 dB {zero_db}"
        );
    }

    #[test]
    #[ignore = "prints the SNR sweep table for review; run with --ignored --nocapture"]
    fn print_snr_sweep() {
        for snr_db in [Some(40.0), Some(20.0), Some(10.0), Some(0.0), Some(-10.0), None] {
            println!("{snr_db:?}: {:.4}", mean_quality_at_snr(snr_db));
        }
    }
}
