//! Reference-microphone high band for classifier renders
//! (BEAMFORMED_RENDER_CONTRACT.md §2a). Mirrors the Python
//! `minimappr/core/classifier_high_band_reference.py`; the shared fixture
//! `tests/fixtures/classifier_high_band_reference_parity_cases.json` pins both.
//!
//! Above the alias cutoff the unsteered channel mean comb-filters (mics hear the
//! source with large relative phase); one microphone has no comb.
//! - Steered: the mic nearest the steer position. The steered band is aligned to
//!   that mic's arrival time, so the crossover blends in-phase signals. Geometry
//!   only, so f32 Rust and f64 Python agree on the pick.
//! - Unsteered: the channel with most energy above the crossover; the crossover
//!   sits at half the alias cutoff, where the mean is still coherent for every
//!   direction (max inter-mic phase ≤ π/2).

use num_complex::Complex32;
use rustfft::FftPlanner;

use crate::dsp_math::alias_cutoff_from_positions;

/// Delays within this of the minimum tie for "nearest"; lowest index wins.
/// 1 µs ≈ 0.34 mm of path, above f32 delay quantisation at km steer ranges.
pub const REFERENCE_MIC_DELAY_TIE_TOLERANCE_S: f32 = 1e-6;
/// Channels within this relative high-band energy of the loudest tie.
pub const UNSTEERED_REFERENCE_ENERGY_TIE_RELATIVE_TOLERANCE: f32 = 1e-3;

/// Index of the microphone nearest the steer position (lowest index on ties).
pub fn select_steered_reference_channel(steering_delays_s: &[f32]) -> usize {
    let minimum_delay_s = steering_delays_s
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    steering_delays_s
        .iter()
        .position(|delay| *delay <= minimum_delay_s + REFERENCE_MIC_DELAY_TIE_TOLERANCE_S)
        .unwrap_or(0)
}

/// Index of the channel with most energy at or above `high_band_start_hz`.
/// Sums only non-negative-frequency bins (0..=n/2) so energies match a
/// Python rfft exactly.
pub fn select_unsteered_reference_channel(
    spectra: &[Vec<Complex32>],
    sample_rate_hz: u32,
    high_band_start_hz: f32,
) -> usize {
    let energies: Vec<f32> = spectra
        .iter()
        .map(|spectrum| {
            let n = spectrum.len();
            (0..=n / 2)
                .filter(|bin| *bin as f32 * sample_rate_hz as f32 / n as f32 >= high_band_start_hz)
                .map(|bin| spectrum[bin].norm_sqr())
                .sum()
        })
        .collect();
    let loudest_energy = energies.iter().copied().fold(0.0_f32, f32::max);
    energies
        .iter()
        .position(|energy| {
            *energy >= loudest_energy * (1.0 - UNSTEERED_REFERENCE_ENERGY_TIE_RELATIVE_TOLERANCE)
        })
        .unwrap_or(0)
}

/// r(f) rising 0→1 across `center_hz ± width_hz/2` (contract §3 ramp shape).
pub fn raised_cosine_rising_weight(freq_hz: f32, center_hz: f32, width_hz: f32) -> f32 {
    let start_hz = center_hz - width_hz / 2.0;
    let end_hz = center_hz + width_hz / 2.0;
    if end_hz <= start_hz {
        return if freq_hz >= center_hz { 1.0 } else { 0.0 };
    }
    let x = ((freq_hz - start_hz) / (end_hz - start_hz)).clamp(0.0, 1.0);
    0.5 * (1.0 - (std::f32::consts::PI * x).cos())
}

/// Non-steered part of the band-split render at one bin: omni mean below the
/// highpass, reference mic above it (reuses the steered band's low ramp, so the
/// switch only matters where the steered weight is < 1).
pub fn steered_render_complement_bin(
    omni_bin: Complex32,
    reference_bin: Complex32,
    freq_hz: f32,
    highpass_hz: f32,
    low_crossover_width_hz: f32,
) -> Complex32 {
    let reference_weight =
        raised_cosine_rising_weight(freq_hz, highpass_hz, low_crossover_width_hz);
    omni_bin * (1.0 - reference_weight) + reference_bin * reference_weight
}

thread_local! {
    // Plans are cached per length; a fresh planner per render re-derived the
    // twiddles of a 30 s window on every call.
    static COMPLEX_FFT_PLANNER: std::cell::RefCell<FftPlanner<f32>> =
        std::cell::RefCell::new(FftPlanner::new());
}

/// Crossover for the unsteered (no localization) classifier render.
#[derive(Clone, Copy, Debug)]
pub struct UnsteeredBandSplitRenderConfig {
    pub crossover_fraction_of_alias_cutoff: f32,
    pub crossover_width_min_hz: f32,
    pub crossover_width_fraction: f32,
    pub sound_speed_mps: f32,
}

impl Default for UnsteeredBandSplitRenderConfig {
    fn default() -> Self {
        Self {
            crossover_fraction_of_alias_cutoff: 0.5,
            crossover_width_min_hz: 400.0,
            crossover_width_fraction: 0.15,
            sound_speed_mps: crate::dsp_math::SPEED_OF_SOUND_MPS,
        }
    }
}

#[allow(dead_code)] // provenance fields read once the call site lands
pub struct UnsteeredBandSplitRender {
    pub samples: Vec<f32>,
    pub reference_channel_index: usize,
    pub crossover_hz: f32,
    pub alias_cutoff_hz: f32,
}

/// Channel mean below the unsteered crossover, reference mic above it.
/// Replaces `render_omni_pcm16le` when the reference-mic setting is on and the
/// geometry is known (`dsp_render_output::compute_render_bytes`).
pub fn render_unsteered_band_split_f32(
    channels: &[Vec<f32>],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    config: UnsteeredBandSplitRenderConfig,
) -> UnsteeredBandSplitRender {
    let n_channels = channels.len().min(mic_positions_m.len());
    let alias_cutoff_hz =
        alias_cutoff_from_positions(&mic_positions_m[..n_channels], config.sound_speed_mps);
    let crossover_hz = config.crossover_fraction_of_alias_cutoff * alias_cutoff_hz;
    let n = channels[..n_channels]
        .iter()
        .map(Vec::len)
        .min()
        .unwrap_or(0);
    if n_channels <= 1 || n == 0 {
        return UnsteeredBandSplitRender {
            samples: channels
                .first()
                .map(|channel| channel[..n].to_vec())
                .unwrap_or_default(),
            reference_channel_index: 0,
            crossover_hz,
            alias_cutoff_hz,
        };
    }

    let (fft, ifft) = COMPLEX_FFT_PLANNER.with(|planner| {
        let mut planner = planner.borrow_mut();
        (planner.plan_fft_forward(n), planner.plan_fft_inverse(n))
    });
    let spectra: Vec<Vec<Complex32>> = channels[..n_channels]
        .iter()
        .map(|channel| {
            let mut buffer: Vec<Complex32> = channel[..n]
                .iter()
                .map(|s| Complex32::new(*s, 0.0))
                .collect();
            fft.process(&mut buffer);
            buffer
        })
        .collect();
    let reference_index =
        select_unsteered_reference_channel(&spectra, sample_rate_hz, crossover_hz);
    let crossover_width_hz = config
        .crossover_width_min_hz
        .max(config.crossover_width_fraction * crossover_hz);
    let scale = 1.0 / n_channels as f32;

    let mut blended = vec![Complex32::new(0.0, 0.0); n];
    for (bin, value) in blended.iter_mut().enumerate() {
        let freq_hz = super::signed_bin_frequency_hz(bin, n, sample_rate_hz).abs();
        let omni_bin: Complex32 = spectra.iter().map(|s| s[bin]).sum::<Complex32>() * scale;
        let reference_weight =
            raised_cosine_rising_weight(freq_hz, crossover_hz, crossover_width_hz);
        *value =
            omni_bin * (1.0 - reference_weight) + spectra[reference_index][bin] * reference_weight;
    }
    ifft.process(&mut blended);
    let inv_n = 1.0 / n as f32;
    UnsteeredBandSplitRender {
        samples: blended.iter().map(|v| v.re * inv_n).collect(),
        reference_channel_index: reference_index,
        crossover_hz,
        alias_cutoff_hz,
    }
}
