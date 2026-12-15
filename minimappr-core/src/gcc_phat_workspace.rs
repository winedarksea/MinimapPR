//! Reusable GCC-PHAT state: real-FFT plans, scratch and output buffers, and
//! the lag-DFT twiddle tables, so a hot loop (the SRP pair sweep, a sidecar
//! window) allocates only the per-pair result vectors it returns.
//!
//! Spectra are rfft-layout half spectra (`fft_len / 2 + 1` bins): the inputs
//! are real, so the mirrored half the old complex FFT carried was redundant.
//! The correlation is evaluated only at lags `-ring..=ring`, the lags the
//! peak search, the SRP steering samples and the sidelobe quality read; see
//! [`super::gcc_phat_lag_dft`] for the exact direct path and [`use_lag_dft`]
//! for the cost model that picks it over the full c2r IFFT.

use num_complex::Complex32;
use realfft::RealFftPlanner;

use super::gcc_phat_lag_dft::{weighted_coefficients, LagDftTables, MAX_TABLE_ENTRIES};
use super::{
    bin_in_band, empty_phat_correlation, normalize_band_hz, phase_slope_tau, phat_fft_len,
    GccPhatCorrelation, TdoaResult, DEFAULT_PHASE_SLOPE_MAX_TAU_S,
};
use crate::gcc_phat_quality::{
    gcc_phat_main_lobe_half_width_lags, peak_to_sidelobe_quality, GCC_PHAT_SIDELOBE_COUNT,
};

/// Bins at or below this |cross| are zeroed instead of whitened.
const PHAT_EPSILON: f32 = 1e-9;
/// Cost-model weight of one c2r IFFT "unit" (`len * log2 len`) relative to
/// one direct-DFT table entry. Measured on an M-series Mac with forced paths:
/// tetra 1280-sample banded pair 21 us direct vs 57 us IFFT, 4096-sample
/// full band ~100 vs ~135 us; a 512-sample full-band pair is a tie.
const IFFT_COST_PER_LEN_LOG2: f32 = 0.75;

/// Reusable GCC-PHAT state. One per thread (or per worker) amortises FFT
/// planning, scratch buffers and lag tables across calls; results are
/// identical to the stateless [`super::gcc_phat`] functions, which use a
/// thread-local workspace.
#[derive(Default)]
pub struct GccPhatWorkspace {
    planner: RealFftPlanner<f32>,
    padded_input: Vec<f32>,
    fft_scratch: Vec<Complex32>,
    cross_spectrum: Vec<Complex32>,
    upsampled_spectrum: Vec<Complex32>,
    circular_correlation: Vec<f32>,
    lag_values: Vec<f32>,
    circular_magnitudes: Vec<f32>,
    weighted_re: Vec<f32>,
    weighted_im: Vec<f32>,
    lag_dft_tables: LagDftTables,
    /// Which lag path the last correlation took, for the path-coverage test.
    #[cfg(test)]
    last_call_used_lag_dft: bool,
}

impl std::fmt::Debug for GccPhatWorkspace {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GccPhatWorkspace")
            .finish_non_exhaustive()
    }
}

impl GccPhatWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    /// [`super::gcc_phat`] using this workspace's buffers.
    pub fn gcc_phat(
        &mut self,
        ch1: &[f32],
        ch2: &[f32],
        sample_rate_hz: u32,
        max_lag_samples: usize,
    ) -> TdoaResult {
        self.gcc_phat_banded(ch1, ch2, sample_rate_hz, max_lag_samples, None)
    }

    /// [`super::gcc_phat_banded`] using this workspace's buffers.
    pub fn gcc_phat_banded(
        &mut self,
        ch1: &[f32],
        ch2: &[f32],
        sample_rate_hz: u32,
        max_lag_samples: usize,
        band_hz: Option<[f32; 2]>,
    ) -> TdoaResult {
        let max_tau_s = max_lag_samples as f32 / sample_rate_hz.max(1) as f32;
        self.phat_correlation(ch1, ch2, sample_rate_hz, max_tau_s, band_hz, 4)
            .tdoa
    }

    pub(crate) fn phat_correlation(
        &mut self,
        ch1: &[f32],
        ch2: &[f32],
        sample_rate_hz: u32,
        max_tau_s: f32,
        band_hz: Option<[f32; 2]>,
        interp_factor: usize,
    ) -> GccPhatCorrelation {
        let n = ch1.len().min(ch2.len());
        if n == 0 || sample_rate_hz == 0 {
            return empty_phat_correlation();
        }
        let fft_len = phat_fft_len(n);
        let x1 = self.forward_spectrum(&ch1[..n], fft_len, None);
        let x2 = self.forward_spectrum(&ch2[..n], fft_len, None);
        self.correlation_from_spectra(
            &x1,
            &x2,
            fft_len,
            sample_rate_hz,
            max_tau_s,
            band_hz,
            None,
            interp_factor,
            false,
            DEFAULT_PHASE_SLOPE_MAX_TAU_S,
        )
    }

    /// rfft half spectrum (`fft_len / 2 + 1` bins) of `samples` zero-padded
    /// to `fft_len`, Tukey-tapered first when `taper_fraction` is set.
    pub(crate) fn forward_spectrum(
        &mut self,
        samples: &[f32],
        fft_len: usize,
        taper_fraction: Option<f32>,
    ) -> Vec<Complex32> {
        let fft = self.planner.plan_fft_forward(fft_len);
        self.padded_input.clear();
        self.padded_input.extend_from_slice(samples);
        if let Some(fraction) = taper_fraction {
            crate::localization_band_policy::apply_tukey_taper(&mut self.padded_input, fraction);
        }
        self.padded_input.resize(fft_len, 0.0);
        self.fft_scratch
            .resize(fft.get_scratch_len(), Complex32::new(0.0, 0.0));
        let mut spectrum = fft.make_output_vec();
        fft.process_with_scratch(&mut self.padded_input, &mut spectrum, &mut self.fft_scratch)
            .expect("buffer lengths come from the plan");
        spectrum
    }

    /// GCC-PHAT of two half spectra from [`Self::forward_spectrum`] at the
    /// same `fft_len`. Parameters as `super::phat_correlation_from_spectra`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn correlation_from_spectra(
        &mut self,
        x1: &[Complex32],
        x2: &[Complex32],
        fft_len: usize,
        sample_rate_hz: u32,
        max_tau_s: f32,
        band_hz: Option<[f32; 2]>,
        phat_beta: Option<f32>,
        interp_factor: usize,
        positive_peak_only: bool,
        phase_slope_max_tau_s: f32,
    ) -> GccPhatCorrelation {
        let effective_band = normalize_band_hz(band_hz, sample_rate_hz);
        let in_band_bins =
            self.whiten_cross_spectrum(x1, x2, fft_len, sample_rate_hz, effective_band, phat_beta);

        let interp_factor = interp_factor.max(1);
        let upsampled_fft_len = fft_len.saturating_mul(interp_factor);
        let scale = 1.0 / upsampled_fft_len as f32;
        // f64 before the ceil, as Python does, so integer boundaries match.
        let lag = ((f64::from(max_tau_s).max(1.0 / f64::from(sample_rate_hz)))
            * f64::from(sample_rate_hz)
            * interp_factor as f64)
            .ceil() as usize;
        let lag = lag.clamp(1, upsampled_fft_len / 2);
        let main_lobe_half_width =
            gcc_phat_main_lobe_half_width_lags(sample_rate_hz, interp_factor, effective_band);
        // The widest lag `peak_to_sidelobe_quality` reads (its ring).
        let ring = (lag + main_lobe_half_width + GCC_PHAT_SIDELOBE_COUNT)
            .min((upsampled_fft_len - 1) / 2)
            .max(lag);
        self.evaluate_lags(fft_len, upsampled_fft_len, in_band_bins, ring, scale);

        let lag_value =
            |values: &[f32], signed_lag: isize| values[(ring as isize + signed_lag) as usize];
        let search_value = |correlation: f32| {
            if positive_peak_only {
                correlation.max(0.0)
            } else {
                correlation.abs()
            }
        };
        let lag_step_s = sample_rate_hz as f32 * interp_factor as f32;
        let mut lags_seconds = Vec::with_capacity((2 * lag) + 1);
        let mut magnitudes = Vec::with_capacity((2 * lag) + 1);
        for delay in (1..=lag).rev() {
            lags_seconds.push(-(delay as f32) / lag_step_s);
            magnitudes.push(search_value(lag_value(&self.lag_values, -(delay as isize))));
        }
        lags_seconds.push(0.0);
        magnitudes.push(search_value(lag_value(&self.lag_values, 0)));
        for delay in 1..=lag {
            lags_seconds.push(delay as f32 / lag_step_s);
            magnitudes.push(search_value(lag_value(&self.lag_values, delay as isize)));
        }

        // First of equal maxima, as Python's np.argmax (max_by would take the last).
        let (peak_index, peak_value) = magnitudes.iter().copied().enumerate().fold(
            (0, magnitudes[0]),
            |best, (index, value)| if value > best.1 { (index, value) } else { best },
        );
        let mut delay_samples = (peak_index as f32 + parabolic_offset(&magnitudes, peak_index)
            - lag as f32)
            / interp_factor as f32;

        // Phase-slope refinement: more accurate than parabolic interpolation
        // when the delay is a small fraction of a sample (compact arrays).
        // Only tried for |tau| up to `phase_slope_max_tau_s` (default 200 us:
        // deep phase wrapping on wider baselines degrades the fit) and only
        // accepted within one sample of the parabolic estimate. Matches the
        // Python implementation.
        let parabolic_tau_s = delay_samples / sample_rate_hz as f32;
        if parabolic_tau_s.abs() <= phase_slope_max_tau_s {
            if let Some(phase_tau_s) =
                phase_slope_tau(x1, x2, fft_len, sample_rate_hz, effective_band, max_tau_s)
            {
                if (phase_tau_s - parabolic_tau_s).abs() < 1.0 / sample_rate_hz as f32 {
                    delay_samples = phase_tau_s * sample_rate_hz as f32;
                }
            }
        }

        let window = &self.lag_values[ring - lag..=ring + lag];
        let negative_to_positive_peak_ratio =
            positive_peak_only.then(|| negative_to_positive_peak_ratio(window));

        // peak_to_sidelobe_quality indexes the whole circle but reads only
        // ring lags, so only those slots are written; the rest are unread.
        self.circular_magnitudes.resize(upsampled_fft_len, 0.0);
        for signed_lag in -(ring as isize)..=ring as isize {
            let slot = signed_lag.rem_euclid(upsampled_fft_len as isize) as usize;
            self.circular_magnitudes[slot] = lag_value(&self.lag_values, signed_lag).abs();
        }
        let confidence = peak_to_sidelobe_quality(
            &self.circular_magnitudes,
            peak_index as isize - lag as isize,
            lag,
            main_lobe_half_width,
        );

        GccPhatCorrelation {
            lags_seconds,
            magnitudes,
            tdoa: TdoaResult {
                delay_samples,
                lag_seconds: delay_samples / sample_rate_hz as f32,
                confidence,
                peak_value,
                negative_to_positive_peak_ratio,
            },
        }
    }

    /// PHAT-whitened half cross-spectrum into `self.cross_spectrum`; returns
    /// the first and last in-band bin (`None` when no bin is in band).
    fn whiten_cross_spectrum(
        &mut self,
        x1: &[Complex32],
        x2: &[Complex32],
        fft_len: usize,
        sample_rate_hz: u32,
        effective_band: Option<[f32; 2]>,
        phat_beta: Option<f32>,
    ) -> Option<(usize, usize)> {
        let half = fft_len / 2;
        debug_assert!(
            x1.len() > half && x2.len() > half,
            "half spectra of fft_len"
        );
        self.cross_spectrum.clear();
        let mut in_band_bins: Option<(usize, usize)> = None;
        for (bin, (a, b)) in x1[..=half].iter().zip(&x2[..=half]).enumerate() {
            if !bin_in_band(bin, fft_len, sample_rate_hz, effective_band) {
                self.cross_spectrum.push(Complex32::new(0.0, 0.0));
                continue;
            }
            in_band_bins = Some((in_band_bins.map_or(bin, |(first, _)| first), bin));
            let cross = a * b.conj();
            let magnitude = cross.norm();
            self.cross_spectrum.push(if magnitude <= PHAT_EPSILON {
                Complex32::new(0.0, 0.0)
            } else {
                match phat_beta {
                    None => cross / magnitude,
                    Some(beta) => cross / magnitude.powf(beta),
                }
            });
        }
        if phat_beta.is_some() {
            normalize_to_unit_mean_magnitude(&mut self.cross_spectrum, fft_len);
        }
        in_band_bins
    }

    /// `self.lag_values[t + ring]` = scaled real correlation at lag `t` for
    /// `t = -ring..=ring`, by direct DFT or full c2r IFFT per the cost model.
    fn evaluate_lags(
        &mut self,
        fft_len: usize,
        upsampled_fft_len: usize,
        in_band_bins: Option<(usize, usize)>,
        ring: usize,
        scale: f32,
    ) {
        self.lag_values.clear();
        self.lag_values.resize(2 * ring + 1, 0.0);
        let Some((first_bin, last_bin)) = in_band_bins else {
            return;
        };
        let half = fft_len / 2;
        let cross_spectrum = &self.cross_spectrum;
        // The upsampled transform's half spectrum: Re(IFFT) of the old full
        // complex spectrum saw only the Hermitian part, so DC is real and the
        // source Nyquist bin, split across +/- half when padding, is 0.5 Re.
        let upsampled_bin = |bin: usize| -> Complex32 {
            let value = cross_spectrum[bin];
            if bin == 0 {
                Complex32::new(value.re, 0.0)
            } else if bin == half {
                let nyquist_share = if upsampled_fft_len > fft_len {
                    0.5
                } else {
                    1.0
                };
                Complex32::new(nyquist_share * value.re, 0.0)
            } else {
                value
            }
        };
        let bin_count = last_bin - first_bin + 1;
        let direct = use_lag_dft(upsampled_fft_len, bin_count, ring);
        #[cfg(test)]
        {
            self.last_call_used_lag_dft = direct;
        }
        if direct {
            weighted_coefficients(
                upsampled_bin,
                first_bin,
                last_bin,
                upsampled_fft_len,
                &mut self.weighted_re,
                &mut self.weighted_im,
            );
            self.lag_dft_tables.evaluate(
                upsampled_fft_len,
                first_bin,
                &self.weighted_re,
                &self.weighted_im,
                ring,
                scale,
                &mut self.lag_values,
            );
            return;
        }

        let ifft = self.planner.plan_fft_inverse(upsampled_fft_len);
        self.upsampled_spectrum.clear();
        self.upsampled_spectrum
            .resize(upsampled_fft_len / 2 + 1, Complex32::new(0.0, 0.0));
        for bin in first_bin..=last_bin {
            self.upsampled_spectrum[bin] = upsampled_bin(bin);
        }
        self.circular_correlation.resize(upsampled_fft_len, 0.0);
        self.fft_scratch
            .resize(ifft.get_scratch_len(), Complex32::new(0.0, 0.0));
        ifft.process_with_scratch(
            &mut self.upsampled_spectrum,
            &mut self.circular_correlation,
            &mut self.fft_scratch,
        )
        .expect("DC and Nyquist are real by construction");
        for signed_lag in -(ring as isize)..=ring as isize {
            let slot = signed_lag.rem_euclid(upsampled_fft_len as isize) as usize;
            self.lag_values[(signed_lag + ring as isize) as usize] =
                self.circular_correlation[slot] * scale;
        }
    }
}

/// Direct DFT over `bin_count` bins at `ring + 1` lag rows (two multiply-adds
/// per bin per row) versus a c2r IFFT of `transform_len`. The table-size cap
/// keeps a wide (km) pair's table from blowing the cache.
fn use_lag_dft(transform_len: usize, bin_count: usize, ring: usize) -> bool {
    let table_entries = 2 * (ring + 1) * bin_count;
    let direct_cost = table_entries as f32;
    let ifft_cost =
        IFFT_COST_PER_LEN_LOG2 * transform_len as f32 * (transform_len.max(2) as f32).log2();
    table_entries <= MAX_TABLE_ENTRIES && direct_cost < ifft_cost
}

/// Parabolic sub-lag offset of the peak at `peak_index`, in [-0.5, 0.5].
fn parabolic_offset(magnitudes: &[f32], peak_index: usize) -> f32 {
    if peak_index == 0 || peak_index + 1 >= magnitudes.len() {
        return 0.0;
    }
    let left_peak = magnitudes[peak_index - 1];
    let center_peak = magnitudes[peak_index];
    let right_peak = magnitudes[peak_index + 1];
    let denominator = left_peak - (2.0 * center_peak) + right_peak;
    if denominator.abs() > 1.0e-20 {
        (0.5 * (left_peak - right_peak) / denominator).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

/// |most negative| / most positive real correlation over the lag window;
/// `inf` when no lag is positive but some is negative, `NaN` when every lag
/// is zero (not decisive). An inverted mic makes its pairs' true peak
/// negative, far above 1 on broadband audio.
fn negative_to_positive_peak_ratio(window: &[f32]) -> f32 {
    let (most_negative, most_positive) = window
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &value| {
            (low.min(value), high.max(value))
        });
    if most_positive > 0.0 {
        (-most_negative).max(0.0) / most_positive
    } else if most_negative < 0.0 {
        f32::INFINITY
    } else {
        f32::NAN
    }
}

/// Rescales a PHAT-beta spectrum so its kept bins average unit magnitude, as
/// plain PHAT's do: without it the correlation peak scales with the absolute
/// signal level, and an SRP sum would let loud pairs outweigh quiet ones (or
/// beta pairs outweigh plain-PHAT intra-array pairs). The mean is over the
/// full `fft_len` spectrum, so interior half-spectrum bins count twice.
fn normalize_to_unit_mean_magnitude(half_spectrum: &mut [Complex32], fft_len: usize) {
    let half = fft_len / 2;
    let (magnitude_sum, kept_bins) = half_spectrum
        .iter()
        .enumerate()
        .map(|(bin, value)| (if bin == 0 || bin == half { 1 } else { 2 }, value.norm()))
        .filter(|(_, magnitude)| *magnitude > 0.0)
        .fold(
            (0.0_f64, 0_usize),
            |(sum, count), (multiplicity, magnitude)| {
                (
                    sum + multiplicity as f64 * f64::from(magnitude),
                    count + multiplicity,
                )
            },
        );
    if kept_bins == 0 || magnitude_sum <= 0.0 {
        return;
    }
    let scale = (kept_bins as f64 / magnitude_sum) as f32;
    half_spectrum.iter_mut().for_each(|value| *value *= scale);
}

thread_local! {
    static THREAD_WORKSPACE: std::cell::RefCell<GccPhatWorkspace> =
        std::cell::RefCell::new(GccPhatWorkspace::new());
}

/// Runs `body` with this thread's workspace (the stateless wrappers' state).
/// Not re-entrant: `body` must not call back into a wrapper.
pub(crate) fn with_thread_workspace<T>(body: impl FnOnce(&mut GccPhatWorkspace) -> T) -> T {
    THREAD_WORKSPACE.with(|workspace| body(&mut workspace.borrow_mut()))
}

#[cfg(test)]
#[path = "gcc_phat_workspace_tests.rs"]
mod gcc_phat_workspace_tests;
