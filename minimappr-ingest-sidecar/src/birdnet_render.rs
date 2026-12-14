use num_complex::Complex32;
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};

use crate::dsp_math::{alias_cutoff_from_positions, raised_cosine_band_weight, steering_delays_s};

pub mod high_band_reference;
#[cfg(test)]
mod high_band_reference_parity_tests;
#[cfg(test)]
mod real_fft_render_equivalence_tests;

use high_band_reference::{select_steered_reference_channel, steered_render_complement_bin};

/// What the classifier hears above the alias cutoff (contract §2a). Kept out of
/// `BandSplitRenderConfig` so existing struct-literal call sites stay valid;
/// the `classifier_render_high_band_reference_mic_enabled` setting selects it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClassifierHighBandSource {
    /// Nearest-to-steer microphone, aligned to the steered band.
    ReferenceMicrophone,
    /// Legacy unsteered channel mean (comb-filters high bird song). Default
    /// until the bird chorus gate passes (contract §2a "Rollout").
    #[default]
    ChannelMean,
}

impl ClassifierHighBandSource {
    pub fn from_reference_mic_enabled(enabled: bool) -> Self {
        if enabled {
            Self::ReferenceMicrophone
        } else {
            Self::ChannelMean
        }
    }
}

/// Band-split delay-and-sum render config (BEAMFORMED_RENDER_CONTRACT.md).
#[derive(Clone, Copy, Debug)]
pub struct BandSplitRenderConfig {
    pub highpass_hz: f32,
    pub low_crossover_width_hz: f32,
    pub high_crossover_width_min_hz: f32,
    pub high_crossover_width_fraction: f32,
    pub sound_speed_mps: f32,
    /// Optional legacy clamp: effective steered-band top = min(clamp, alias cutoff).
    pub band_max_clamp_hz: Option<f32>,
}

impl Default for BandSplitRenderConfig {
    fn default() -> Self {
        Self {
            highpass_hz: 100.0,
            low_crossover_width_hz: 100.0,
            high_crossover_width_min_hz: 400.0,
            high_crossover_width_fraction: 0.15,
            sound_speed_mps: crate::dsp_math::SPEED_OF_SOUND_MPS,
            band_max_clamp_hz: None,
        }
    }
}

/// Output of the band-split render: PCM bytes plus provenance per contract §6.
#[cfg(test)]
pub struct BandSplitRenderOutput {
    pub pcm_bytes: Vec<u8>,
    pub effective_spatial_band: [f32; 2],
    pub alias_cutoff_hz: f32,
    /// Channel index used above the alias cutoff; None when the channel mean was.
    #[allow(dead_code)]
    pub high_band_reference_channel: Option<usize>,
}

/// Float-sample variant used by the beamform-oracle parity harness.
pub struct BandSplitRenderSamples {
    pub samples: Vec<f32>,
    pub effective_spatial_band: [f32; 2],
    pub alias_cutoff_hz: f32,
    #[allow(dead_code)] // provenance; read by tests and the oracle harness
    pub high_band_reference_channel: Option<usize>,
}

#[cfg(test)]
pub fn render_band_split_pcm16le(
    channels: &[Vec<f32>],
    steer_position_m: [f32; 3],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    config: BandSplitRenderConfig,
) -> BandSplitRenderOutput {
    render_band_split_pcm16le_with_high_band_source(
        channels,
        steer_position_m,
        mic_positions_m,
        sample_rate_hz,
        config,
        ClassifierHighBandSource::default(),
    )
}

#[cfg(test)]
pub fn render_band_split_pcm16le_with_high_band_source(
    channels: &[Vec<f32>],
    steer_position_m: [f32; 3],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    config: BandSplitRenderConfig,
    high_band_source: ClassifierHighBandSource,
) -> BandSplitRenderOutput {
    let out = render_band_split_f32_with_high_band_source(
        channels,
        steer_position_m,
        mic_positions_m,
        sample_rate_hz,
        config,
        high_band_source,
    );
    BandSplitRenderOutput {
        pcm_bytes: f32_to_pcm16le(&out.samples),
        effective_spatial_band: out.effective_spatial_band,
        alias_cutoff_hz: out.alias_cutoff_hz,
        high_band_reference_channel: out.high_band_reference_channel,
    }
}

pub fn render_band_split_f32(
    channels: &[Vec<f32>],
    steer_position_m: [f32; 3],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    config: BandSplitRenderConfig,
) -> BandSplitRenderSamples {
    render_band_split_f32_with_high_band_source(
        channels,
        steer_position_m,
        mic_positions_m,
        sample_rate_hz,
        config,
        ClassifierHighBandSource::default(),
    )
}

/// Contract §4 reference algorithm: one FFT per channel, omni = mean spectrum,
/// steered = mean of phase-advanced spectra (exp(+j2πfτ)), raised-cosine
/// blend, single inverse FFT. Near-field point-source steering toward
/// `steer_position_m` in the node-local mic frame. The non-steered complement
/// is the omni mean below the highpass and, per §2a, the aligned nearest mic
/// above the alias cutoff (or the mean everywhere for `ChannelMean`).
pub fn render_band_split_f32_with_high_band_source(
    channels: &[Vec<f32>],
    steer_position_m: [f32; 3],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    config: BandSplitRenderConfig,
    high_band_source: ClassifierHighBandSource,
) -> BandSplitRenderSamples {
    let n_channels = channels.len().min(mic_positions_m.len());
    let frame_count = channels[..n_channels.min(channels.len())]
        .iter()
        .map(Vec::len)
        .min()
        .unwrap_or(0);
    let alias_cutoff_hz =
        alias_cutoff_from_positions(&mic_positions_m[..n_channels], config.sound_speed_mps);
    let effective_cutoff_hz = match config.band_max_clamp_hz {
        Some(clamp) if clamp > 0.0 => alias_cutoff_hz.min(clamp),
        _ => alias_cutoff_hz,
    };
    let effective_band = [config.highpass_hz, effective_cutoff_hz];

    if frame_count == 0 || n_channels == 0 {
        return BandSplitRenderSamples {
            samples: Vec::new(),
            effective_spatial_band: effective_band,
            alias_cutoff_hz,
            high_band_reference_channel: None,
        };
    }
    if n_channels == 1 {
        return BandSplitRenderSamples {
            samples: channels[0][..frame_count].to_vec(),
            effective_spatial_band: effective_band,
            alias_cutoff_hz,
            high_band_reference_channel: Some(0),
        };
    }

    let delays = steering_delays_s(
        &mic_positions_m[..n_channels],
        steer_position_m,
        config.sound_speed_mps,
    );
    let high_band_reference_channel = match high_band_source {
        ClassifierHighBandSource::ReferenceMicrophone => {
            Some(select_steered_reference_channel(&delays))
        }
        ClassifierHighBandSource::ChannelMean => None,
    };

    let n = frame_count;
    let (forward, inverse) = REAL_FFT_PLANNER.with(|planner| {
        let mut planner = planner.borrow_mut();
        (planner.plan_fft_forward(n), planner.plan_fft_inverse(n))
    });
    // Real input: the spectrum is Hermitian, so only bins 0..=n/2 are
    // computed; every per-bin weight depends on |f|, so the blend stays
    // Hermitian and the inverse is a c2r.
    let bin_count = n / 2 + 1;

    let scale = 1.0 / n_channels as f32;
    let mut omni_spectrum = vec![Complex32::new(0.0, 0.0); bin_count];
    let mut steered_spectrum = vec![Complex32::new(0.0, 0.0); bin_count];
    // Aligned (phase-advanced) reference spectrum: same time base as the
    // steered band, so the alias crossover blends in-phase signals.
    let mut reference_spectrum = vec![Complex32::new(0.0, 0.0); bin_count];
    let mut time_buffer = forward.make_input_vec();
    let mut spectrum = forward.make_output_vec();
    let mut forward_scratch = forward.make_scratch_vec();
    let mut rotations = vec![Complex32::new(0.0, 0.0); bin_count];
    for channel_index in 0..n_channels {
        time_buffer.copy_from_slice(&channels[channel_index][..n]);
        forward
            .process_with_scratch(&mut time_buffer, &mut spectrum, &mut forward_scratch)
            .expect("real FFT buffers are sized by the plan");
        // Phase advance exp(+j2πfτ) compensates the propagation delay.
        fill_steering_phasors(
            &mut rotations,
            n,
            sample_rate_hz,
            delays[channel_index],
        );
        let is_reference = high_band_reference_channel == Some(channel_index);
        for bin in 0..bin_count {
            let value = spectrum[bin];
            let rotation = rotations[bin];
            omni_spectrum[bin] += value * scale;
            steered_spectrum[bin] += value * rotation * scale;
            if is_reference {
                reference_spectrum[bin] = value * rotation;
            }
        }
    }

    let high_width_hz = config
        .high_crossover_width_min_hz
        .max(config.high_crossover_width_fraction * effective_cutoff_hz);
    let mut blended = inverse.make_input_vec();
    for (bin, blended_bin) in blended.iter_mut().enumerate() {
        let freq_hz = signed_bin_frequency_hz(bin, n, sample_rate_hz).abs();
        let w = raised_cosine_band_weight(
            freq_hz,
            config.highpass_hz,
            config.low_crossover_width_hz,
            effective_cutoff_hz,
            high_width_hz,
        );
        let complement = match high_band_reference_channel {
            Some(_) => steered_render_complement_bin(
                omni_spectrum[bin],
                reference_spectrum[bin],
                freq_hz,
                config.highpass_hz,
                config.low_crossover_width_hz,
            ),
            None => omni_spectrum[bin],
        };
        *blended_bin = steered_spectrum[bin] * w + complement * (1.0 - w);
    }
    // The complex-FFT reference kept only the real part of its inverse, which
    // is what a c2r computes when the DC and Nyquist imaginary parts are dropped.
    blended[0].im = 0.0;
    if n % 2 == 0 {
        blended[bin_count - 1].im = 0.0;
    }
    let mut samples = inverse.make_output_vec();
    let mut inverse_scratch = inverse.make_scratch_vec();
    inverse
        .process_with_scratch(&mut blended, &mut samples, &mut inverse_scratch)
        .expect("real FFT buffers are sized by the plan");
    let inv_n = 1.0 / n as f32;
    samples.iter_mut().for_each(|sample| *sample *= inv_n);

    BandSplitRenderSamples {
        samples,
        effective_spatial_band: effective_band,
        alias_cutoff_hz,
        high_band_reference_channel,
    }
}

fn signed_bin_frequency_hz(bin: usize, n: usize, sample_rate_hz: u32) -> f32 {
    let k = if bin <= n / 2 {
        bin as f32
    } else {
        bin as f32 - n as f32
    };
    k * sample_rate_hz as f32 / n as f32
}

thread_local! {
    static REAL_FFT_PLANNER: std::cell::RefCell<RealFftPlanner<f32>> =
        std::cell::RefCell::new(RealFftPlanner::new());
}

/// Bins between exact cos/sin re-seeds of the steering phasor recurrence. The
/// recurrence runs in f64, so its drift over this many steps (~K·1e-16) stays
/// far under f32 roundoff; re-seeding bounds it for any FFT length.
const STEERING_PHASOR_RESEED_INTERVAL_BINS: usize = 256;

/// `rotations[k] = exp(+j·2π·f_k·τ)` for the non-negative bins `f_k = k·sr/n`,
/// by phasor recurrence instead of one cos/sin per bin.
fn fill_steering_phasors(rotations: &mut [Complex32], n: usize, sample_rate_hz: u32, tau_s: f32) {
    let bin_phase_step_rad =
        2.0 * std::f64::consts::PI * f64::from(sample_rate_hz) * f64::from(tau_s) / n as f64;
    let step = num_complex::Complex64::from_polar(1.0, bin_phase_step_rad);
    let mut phasor = num_complex::Complex64::new(1.0, 0.0);
    for (bin, rotation) in rotations.iter_mut().enumerate() {
        if bin % STEERING_PHASOR_RESEED_INTERVAL_BINS == 0 {
            phasor = num_complex::Complex64::from_polar(1.0, bin as f64 * bin_phase_step_rad);
        }
        *rotation = Complex32::new(phasor.re as f32, phasor.im as f32);
        phasor *= step;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct ClassifierRenderPayload {
    pub render_id: String,
    pub render_kind: String,
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub sample_count: usize,
    pub sample_format: String,
    pub effective_spatial_band: Option<[f32; 2]>,
    pub source_channel_count: usize,
    pub fallback_reason: Option<String>,
}

/// No-localization classifier render with the reference mic above half the
/// alias cutoff (`high_band_reference::render_unsteered_band_split_f32`);
/// returns the samples and the reference channel index.
pub fn render_unsteered_band_split_samples(
    channels: &[Vec<f32>],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    sound_speed_mps: f32,
) -> (Vec<f32>, usize) {
    let render = high_band_reference::render_unsteered_band_split_f32(
        channels,
        mic_positions_m,
        sample_rate_hz,
        high_band_reference::UnsteeredBandSplitRenderConfig {
            sound_speed_mps,
            ..Default::default()
        },
    );
    (render.samples, render.reference_channel_index)
}

#[cfg(test)]
pub fn render_omni_pcm16le(channels: &[Vec<f32>]) -> Vec<u8> {
    let mono = render_omni_samples(channels);
    f32_to_pcm16le(&mono)
}

/// Unsteered channel mean, truncated to the shortest channel.
pub fn render_omni_samples(channels: &[Vec<f32>]) -> Vec<f32> {
    let frame_count = channels.iter().map(Vec::len).min().unwrap_or(0);
    if frame_count == 0 || channels.is_empty() {
        return Vec::new();
    }
    let scale = 1.0 / channels.len() as f32;
    let mut mono = vec![0.0_f32; frame_count];
    for channel in channels {
        for (out, sample) in mono.iter_mut().zip(channel.iter()) {
            *out += *sample * scale;
        }
    }
    mono
}

#[cfg(test)]
fn f32_to_pcm16le(samples: &[f32]) -> Vec<u8> {
    crate::dsp_render_output::classifier_render_sample_encoding::legacy_pcm16le(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omni_render_preserves_mono_pcm_shape() {
        let bytes = render_omni_pcm16le(&[vec![0.0, 0.5], vec![0.0, -0.5]]);
        assert_eq!(bytes.len(), 4);
        assert_eq!(i16::from_le_bytes([bytes[0], bytes[1]]), 0);
        assert_eq!(i16::from_le_bytes([bytes[2], bytes[3]]), 0);
    }

    const SIRITH: [[f32; 3]; 4] = [
        [0.0, 0.050, 0.0],
        [0.0433, 0.025, 0.0],
        [0.0, 0.0, 0.0],
        [0.02165, 0.025, 0.04082],
    ];

    fn pcm_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32767.0)
            .collect()
    }

    #[test]
    fn band_split_tetra_cutoff_near_3432() {
        let n = 4096usize;
        let sr = 44_100u32;
        let channels: Vec<Vec<f32>> = (0..4)
            .map(|c| {
                (0..n)
                    .map(|i| (0.1 * (i as f32 * 0.01 + c as f32)).sin() * 0.1)
                    .collect()
            })
            .collect();
        let out = render_band_split_pcm16le(
            &channels,
            [10.0, 0.0, 1.0],
            &SIRITH,
            sr,
            BandSplitRenderConfig::default(),
        );
        assert!((out.alias_cutoff_hz - 3266.0).abs() < 5.0);
        assert_eq!(out.effective_spatial_band[0], 100.0);
        assert!((out.effective_spatial_band[1] - out.alias_cutoff_hz).abs() < 1e-3);
        assert_eq!(out.pcm_bytes.len(), n * 2);
    }

    #[test]
    fn band_split_clamp_limits_band_top() {
        let channels: Vec<Vec<f32>> = (0..4).map(|_| vec![0.01_f32; 1024]).collect();
        let config = BandSplitRenderConfig {
            band_max_clamp_hz: Some(2000.0),
            ..Default::default()
        };
        let out = render_band_split_pcm16le(&channels, [5.0, 0.0, 0.0], &SIRITH, 44_100, config);
        assert!((out.effective_spatial_band[1] - 2000.0).abs() < 1e-3);
        // alias cutoff still reported unclamped
        assert!(out.alias_cutoff_hz > 3000.0);
    }

    #[test]
    fn band_split_near_field_delay_alignment_boosts_steered_tone() {
        // In-band tone (1.5 kHz) from a near-field point source: steering at the
        // source should reconstruct amplitude near the coherent mean; steering
        // opposite should reduce it.
        let sr = 44_100u32;
        let n = 8192usize;
        let c = 343.2_f32;
        let f0 = 1500.0_f32;
        let src = [3.0_f32, 1.0, 0.5];
        let channels: Vec<Vec<f32>> = SIRITH
            .iter()
            .map(|mic| {
                let d = ((src[0] - mic[0]).powi(2)
                    + (src[1] - mic[1]).powi(2)
                    + (src[2] - mic[2]).powi(2))
                .sqrt();
                let tau = d / c;
                (0..n)
                    .map(|i| {
                        let t = i as f32 / sr as f32;
                        0.25 * (2.0 * std::f32::consts::PI * f0 * (t - tau)).sin()
                    })
                    .collect()
            })
            .collect();
        let steered = render_band_split_pcm16le(
            &channels,
            src,
            &SIRITH,
            sr,
            BandSplitRenderConfig::default(),
        );
        let away = render_band_split_pcm16le(
            &channels,
            [-3.0, -1.0, -0.5],
            &SIRITH,
            sr,
            BandSplitRenderConfig::default(),
        );
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let steered_rms = rms(&pcm_to_f32(&steered.pcm_bytes)[1000..7000]);
        let away_rms = rms(&pcm_to_f32(&away.pcm_bytes)[1000..7000]);
        assert!(
            steered_rms > away_rms,
            "steered {steered_rms} should exceed off-target {away_rms}"
        );
        // 0.25-amplitude sine → RMS ≈ 0.177 when coherently reconstructed.
        assert!(
            steered_rms > 0.15,
            "steered RMS {steered_rms} should stay near 0.177"
        );
    }

    #[test]
    fn band_split_single_channel_passthrough() {
        let signal: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.1).sin() * 0.3).collect();
        let out = render_band_split_pcm16le(
            &[signal.clone()],
            [1.0, 0.0, 0.0],
            &SIRITH[..1],
            16_000,
            BandSplitRenderConfig::default(),
        );
        let round_trip = pcm_to_f32(&out.pcm_bytes);
        for (a, b) in round_trip.iter().zip(signal.iter()) {
            assert!((a - b).abs() < 1e-3);
        }
    }

    #[test]
    fn band_split_empty_inputs() {
        let out = render_band_split_pcm16le(
            &[],
            [1.0, 0.0, 0.0],
            &SIRITH,
            16_000,
            BandSplitRenderConfig::default(),
        );
        assert!(out.pcm_bytes.is_empty());
    }
}
