//! Capture-rate -> 32 kHz resampler for BirdNET V3 input.
//!
//! Kaiser-windowed sinc with a precomputed phase table, so any capture rate
//! (48 kHz requested; Safari may deliver 44.1 kHz) works without per-sample
//! trig. Linear interpolation (what the metal-detecting PWA used) aliases
//! 16-24 kHz energy into the 8-16 kHz band BirdNET scores, so it is not used.

//!
//! Shared by the PWA (wasm) and the phone FFI (`classification_window_pcm`),
//! so both feed BirdNET bit-identical input from the same capture.

use super::config::WindowedSincResamplerConfig;

#[derive(Debug, Clone)]
pub struct WindowedSincResampler {
    input_rate_hz: f64,
    output_rate_hz: f64,
    half_width_taps: usize,
    phase_count: usize,
    /// `phase_kernels[phase][tap]`, tap 0 at offset `-(half_width - 1)`.
    phase_kernels: Vec<Vec<f32>>,
}

impl WindowedSincResampler {
    pub fn new(input_rate_hz: u32, output_rate_hz: u32) -> Self {
        Self::with_config(input_rate_hz, output_rate_hz, &WindowedSincResamplerConfig::default())
    }

    pub fn with_config(input_rate_hz: u32, output_rate_hz: u32, config: &WindowedSincResamplerConfig) -> Self {
        let input_rate_hz = f64::from(input_rate_hz);
        let output_rate_hz = f64::from(output_rate_hz);
        let half_width_taps = config.half_width_taps;
        let phase_count = config.phase_count;
        // Cutoff in cycles per input sample; below both Nyquists.
        let cutoff = 0.5 * (output_rate_hz / input_rate_hz).min(1.0) * config.cutoff_fraction_of_nyquist;
        let half_width = half_width_taps as f64;
        let phase_kernels = (0..phase_count)
            .map(|phase| {
                let fraction = phase as f64 / phase_count as f64;
                let taps: Vec<f64> = (0..2 * half_width_taps)
                    .map(|tap| {
                        let offset = tap as f64 - (half_width - 1.0) - fraction;
                        let window = kaiser_window(offset / half_width, config.kaiser_beta);
                        2.0 * cutoff * normalized_sinc(2.0 * cutoff * offset) * window
                    })
                    .collect();
                // Unity DC gain per phase, so level is preserved exactly.
                let gain: f64 = taps.iter().sum();
                taps.iter().map(|tap| (tap / gain) as f32).collect()
            })
            .collect();
        Self {
            input_rate_hz,
            output_rate_hz,
            half_width_taps,
            phase_count,
            phase_kernels,
        }
    }

    /// Output samples `resample` produces from `input_sample_count` inputs.
    pub fn output_length_for(&self, input_sample_count: usize) -> usize {
        ((input_sample_count as f64) / (self.input_rate_hz / self.output_rate_hz)).floor() as usize
    }

    pub fn resample(&self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        let step = self.input_rate_hz / self.output_rate_hz;
        let output_length = self.output_length_for(input.len());
        let last_input_index = input.len() as i64 - 1;
        let first_tap_offset = self.half_width_taps as i64 - 1;
        (0..output_length)
            .map(|output_index| {
                let position = output_index as f64 * step;
                let base = position.floor();
                let phase = (((position - base) * self.phase_count as f64).round() as usize).min(self.phase_count - 1);
                let kernel = &self.phase_kernels[phase];
                let base_index = base as i64;
                kernel
                    .iter()
                    .enumerate()
                    .map(|(tap, weight)| {
                        // Edge samples are held, not zeroed: zero padding
                        // would put a step transient into the window edge.
                        let source = (base_index - first_tap_offset + tap as i64).clamp(0, last_input_index);
                        input[source as usize] * weight
                    })
                    .sum()
            })
            .collect()
    }
}

fn normalized_sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
    }
}

/// Kaiser window at normalized position `x` in [-1, 1].
fn kaiser_window(x: f64, beta: f64) -> f64 {
    if x.abs() > 1.0 {
        return 0.0;
    }
    modified_bessel_first_kind_order_zero(beta * (1.0 - x * x).sqrt())
        / modified_bessel_first_kind_order_zero(beta)
}

fn modified_bessel_first_kind_order_zero(x: f64) -> f64 {
    const SERIES_CONVERGENCE_TOLERANCE: f64 = 1e-12;
    const MAXIMUM_SERIES_TERMS: u32 = 64;
    let half_x = x / 2.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for order in 1..MAXIMUM_SERIES_TERMS {
        term *= (half_x / f64::from(order)).powi(2);
        sum += term;
        if term < sum * SERIES_CONVERGENCE_TOLERANCE {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAPTURE_RATE_HZ: u32 = 48_000;
    const BIRDNET_RATE_HZ: u32 = 32_000;

    #[test]
    fn three_seconds_at_48_khz_become_96000_samples_and_keep_dc_level() {
        let resampler = WindowedSincResampler::new(CAPTURE_RATE_HZ, BIRDNET_RATE_HZ);
        let output = resampler.resample(&vec![0.25; 144_000]);
        assert_eq!(output.len(), 96_000);
        assert!(output.iter().all(|sample| (sample - 0.25).abs() < 1e-5));
    }

    #[test]
    fn in_band_tone_passes_and_alias_band_tone_is_suppressed() {
        let resampler = WindowedSincResampler::new(CAPTURE_RATE_HZ, BIRDNET_RATE_HZ);
        let tone = |frequency_hz: f64| -> Vec<f32> {
            (0..48_000).map(|n| (std::f64::consts::TAU * frequency_hz * n as f64 / f64::from(CAPTURE_RATE_HZ)).sin() as f32).collect()
        };
        let rms = |samples: &[f32]| (samples[1_000..samples.len() - 1_000].iter().map(|s| s * s).sum::<f32>() / (samples.len() - 2_000) as f32).sqrt();
        let in_band = resampler.resample(&tone(4_000.0));
        let alias_band = resampler.resample(&tone(20_000.0));
        assert!((rms(&in_band) - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01);
        assert!(rms(&alias_band) < 1e-3, "20 kHz must not alias into 12 kHz: rms {}", rms(&alias_band));
    }
}
