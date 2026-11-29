//! First-order ambisonics encoders for offline capture rendering.
//!
//! Output convention (mirrors `minimappr/spatial_audio/ambisonic_convention.py`):
//! AmbiX -- ACN channel order `[W, Y, Z, X]`, SN3D normalisation (a unit plane
//! wave from unit direction u gives W = 1, X/Y/Z = u), listener frame +X front,
//! +Y left, +Z up. The A-to-B pressure-gradient model is
//! `p(r, f) ~= W + j k r.[X, Y, Z]`: with a forward FFT a capsule displaced
//! toward the source hears it earlier, i.e. times `e^{+j k r.u}`. The previous
//! `-j`/`sqrt(2) W` model put every source 180 deg away and FuMa-scaled W.

use std::f64::consts::PI;

use num_complex::Complex64;
use rustfft::{FftDirection, FftPlanner};
use serde::Deserialize;

pub const SPEED_OF_SOUND_MPS: f64 = crate::dsp_math::SPEED_OF_SOUND_MPS_F64;
pub const TIKHONOV_LAMBDA_0: f64 = 1e-3;
pub const TIKHONOV_F_REF_HZ: f64 = 120.0;

/// ACN row of the omni (W) component.
pub const ACN_W: usize = 0;
/// ACN rows holding the velocity components in x, y, z order.
pub const FIRST_ORDER_ACN_ROWS_FOR_XYZ: [usize; 3] = [3, 1, 2];

/// Reorder model-order `[W, X, Y, Z]` component rows into ACN `[W, Y, Z, X]`.
fn model_order_to_acn<T>(mut model_order_rows: Vec<T>) -> Vec<T> {
    assert_eq!(model_order_rows.len(), 4, "first-order rows expected");
    // [W, X, Y, Z] -> rotate the last three left by one -> [W, Y, Z, X].
    model_order_rows[1..4].rotate_left(1);
    model_order_rows
}

#[derive(Clone, Debug)]
pub struct AmbisonicsRenderRequest {
    pub channels: Vec<Vec<f32>>,
    pub mic_positions_m: Vec<[f64; 3]>,
    pub sample_rate_hz: u32,
    pub block_size: usize,
    pub hop_size: usize,
}

#[derive(Clone, Debug)]
pub struct AmbisonicsRenderOutput {
    pub bformat: Vec<Vec<f32>>,
    pub sample_rate_hz: u32,
}

#[derive(Clone, Debug)]
pub struct AmbisonicsProfile {
    pub frame_duration_ms: f64,
    pub hop_fraction: f64,
    pub min_parametric_hz: f64,
    pub max_parametric_fraction_of_nyquist: f64,
    pub intensity_smoothing_ms: f64,
    pub diffuseness_smoothing_ms: f64,
    pub max_parametric_blend: f64,
    pub min_confidence_for_blend: f64,
    pub output_peak_target: f64,
}

impl AmbisonicsProfile {
    pub fn from_name(name: &str) -> Result<Self, String> {
        let profiles: std::collections::HashMap<String, AmbisonicsProfileJson> =
            serde_json::from_str(include_str!(
                "../../minimappr/spatial_audio/ambisonics_profiles.json"
            ))
            .map_err(|error| format!("failed to parse ambisonics profile JSON: {error}"))?;
        profiles
            .get(name)
            .map(AmbisonicsProfileJson::to_profile)
            .ok_or_else(|| format!("unknown ambisonics profile {name}"))
    }
}

#[derive(Clone, Debug, Deserialize)]
struct AmbisonicsProfileJson {
    frame_duration_ms: f64,
    hop_fraction: f64,
    min_parametric_hz: f64,
    max_parametric_fraction_of_nyquist: f64,
    intensity_smoothing_ms: f64,
    diffuseness_smoothing_ms: f64,
    max_parametric_blend: f64,
    min_confidence_for_blend: f64,
    output_peak_target: f64,
}

impl AmbisonicsProfileJson {
    fn to_profile(&self) -> AmbisonicsProfile {
        AmbisonicsProfile {
            frame_duration_ms: self.frame_duration_ms,
            hop_fraction: self.hop_fraction,
            min_parametric_hz: self.min_parametric_hz,
            max_parametric_fraction_of_nyquist: self.max_parametric_fraction_of_nyquist,
            intensity_smoothing_ms: self.intensity_smoothing_ms,
            diffuseness_smoothing_ms: self.diffuseness_smoothing_ms,
            max_parametric_blend: self.max_parametric_blend,
            min_confidence_for_blend: self.min_confidence_for_blend,
            output_peak_target: self.output_peak_target,
        }
    }
}

pub fn encode_ambisonics(
    request: AmbisonicsRenderRequest,
    profile: &AmbisonicsProfile,
) -> AmbisonicsRenderOutput {
    let frame_size = frame_size_for_rate(request.sample_rate_hz, profile.frame_duration_ms);
    let hop_size = (frame_size / 4).max(1);
    let linear = atob_foa_linear(AmbisonicsRenderRequest {
        channels: request.channels,
        mic_positions_m: request.mic_positions_m,
        sample_rate_hz: request.sample_rate_hz,
        block_size: frame_size,
        hop_size,
    });
    if profile.max_parametric_blend <= 0.0 {
        return AmbisonicsRenderOutput {
            bformat: scale_true_peak(linear.bformat, profile.output_peak_target),
            sample_rate_hz: linear.sample_rate_hz,
        };
    }
    let enhanced =
        enhance_foa_parametric(&linear.bformat, linear.sample_rate_hz, profile, frame_size);
    AmbisonicsRenderOutput {
        bformat: scale_true_peak(enhanced, profile.output_peak_target),
        sample_rate_hz: linear.sample_rate_hz,
    }
}

pub fn atob_foa_linear(request: AmbisonicsRenderRequest) -> AmbisonicsRenderOutput {
    let mic_count = request.channels.len().min(request.mic_positions_m.len());
    if mic_count < 4 || request.channels.is_empty() {
        return AmbisonicsRenderOutput {
            bformat: vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            sample_rate_hz: request.sample_rate_hz,
        };
    }
    let n_samples = request.channels[0].len();
    if n_samples == 0 {
        return AmbisonicsRenderOutput {
            bformat: vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            sample_rate_hz: request.sample_rate_hz,
        };
    }
    for channel in &request.channels {
        assert_eq!(
            channel.len(),
            n_samples,
            "all channels must have equal length"
        );
    }

    let block_size = request.block_size.max(2).next_power_of_two();
    let hop_size = request.hop_size.max(1).min(block_size);
    let bin_count = (block_size / 2) + 1;
    let positions = centroid_corrected_positions(&request.mic_positions_m[..mic_count]);
    let alias_cutoff_hz = alias_cutoff_from_positions(&request.mic_positions_m[..mic_count]);
    let freqs: Vec<f64> = (0..bin_count)
        .map(|bin| bin as f64 * request.sample_rate_hz as f64 / block_size as f64)
        .collect();
    let window = hanning_window(block_size);

    let mut output = vec![vec![0.0f64; n_samples]; 4];
    let mut norm = vec![0.0f64; n_samples];
    let n_blocks = n_samples.div_ceil(hop_size);

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft(block_size, FftDirection::Forward);
    let ifft = planner.plan_fft(block_size, FftDirection::Inverse);

    for block_index in 0..n_blocks {
        let start = block_index * hop_size;
        let end = (start + block_size).min(n_samples);
        let actual = end - start;

        let mut a_freq = vec![vec![Complex64::new(0.0, 0.0); bin_count]; mic_count];
        for channel_index in 0..mic_count {
            let mut buffer = vec![Complex64::new(0.0, 0.0); block_size];
            for sample_index in 0..actual {
                buffer[sample_index].re = request.channels[channel_index][start + sample_index]
                    as f64
                    * window[sample_index];
            }
            fft.process(&mut buffer);
            a_freq[channel_index][..bin_count].copy_from_slice(&buffer[..bin_count]);
        }

        let mut b_freq = apply_atob_matrix(&a_freq, &positions, &freqs);
        apply_alias_lowpass(&mut b_freq, &freqs, alias_cutoff_hz);
        let b_freq = model_order_to_acn(b_freq);

        for component_index in 0..4 {
            let mut spectrum = vec![Complex64::new(0.0, 0.0); block_size];
            spectrum[..bin_count].copy_from_slice(&b_freq[component_index][..bin_count]);
            for bin in 1..(block_size / 2) {
                spectrum[block_size - bin] = spectrum[bin].conj();
            }
            ifft.process(&mut spectrum);
            for sample_index in 0..actual {
                let value = spectrum[sample_index].re / block_size as f64;
                output[component_index][start + sample_index] += value * window[sample_index];
            }
        }
        for sample_index in 0..actual {
            norm[start + sample_index] += window[sample_index] * window[sample_index];
        }
    }

    let bformat = output
        .into_iter()
        .map(|mut component| {
            for (sample, normalizer) in component.iter_mut().zip(norm.iter()) {
                if *normalizer > 1e-12 {
                    *sample /= *normalizer;
                }
                *sample = sample.clamp(-1.0, 1.0);
            }
            component.into_iter().map(|sample| sample as f32).collect()
        })
        .collect();

    AmbisonicsRenderOutput {
        bformat,
        sample_rate_hz: request.sample_rate_hz,
    }
}


fn hanning_window(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|i| 0.5 - (0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos()))
        .collect()
}










fn frame_size_for_rate(sample_rate_hz: u32, frame_duration_ms: f64) -> usize {
    let target = (sample_rate_hz as f64 * frame_duration_ms / 1000.0)
        .round()
        .max(256.0) as usize;
    target.next_power_of_two()
}

fn scale_true_peak(mut channels: Vec<Vec<f32>>, target_peak: f64) -> Vec<Vec<f32>> {
    let peak = channels
        .iter()
        .flatten()
        .map(|sample| sample.abs() as f64)
        .fold(0.0f64, f64::max);
    if peak <= target_peak || peak <= 1e-12 {
        return channels;
    }
    let scale = (target_peak / peak) as f32;
    for sample in channels.iter_mut().flatten() {
        *sample *= scale;
    }
    channels
}

fn centroid_corrected_positions(positions: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let inv_count = 1.0 / positions.len().max(1) as f64;
    let centroid = positions.iter().fold([0.0; 3], |mut acc, position| {
        acc[0] += position[0] * inv_count;
        acc[1] += position[1] * inv_count;
        acc[2] += position[2] * inv_count;
        acc
    });
    positions
        .iter()
        .map(|position| {
            [
                position[0] - centroid[0],
                position[1] - centroid[1],
                position[2] - centroid[2],
            ]
        })
        .collect()
}

fn alias_cutoff_from_positions(positions: &[[f64; 3]]) -> f64 {
    crate::dsp_math::alias_cutoff_from_positions_f64(positions, SPEED_OF_SOUND_MPS)
}

fn apply_atob_matrix(
    a_freq: &[Vec<Complex64>],
    corrected_positions_m: &[[f64; 3]],
    freqs: &[f64],
) -> Vec<Vec<Complex64>> {
    let mic_count = corrected_positions_m.len();
    let bin_count = freqs.len();
    let mut b_freq = vec![vec![Complex64::new(0.0, 0.0); bin_count]; 4];
    for (bin_index, freq_hz) in freqs.iter().enumerate() {
        let encoding = build_pressure_gradient_matrix(corrected_positions_m, *freq_hz);
        let lambda = tikhonov_lambda(*freq_hz);
        let mut regularized = vec![vec![Complex64::new(0.0, 0.0); mic_count]; mic_count];
        for row in 0..mic_count {
            for col in 0..mic_count {
                let mut sum = Complex64::new(0.0, 0.0);
                for component in 0..4 {
                    sum += encoding[row][component] * encoding[col][component].conj();
                }
                if row == col {
                    sum += Complex64::new(lambda, 0.0);
                }
                regularized[row][col] = sum;
            }
        }
        let rhs: Vec<Complex64> = (0..mic_count).map(|mic| a_freq[mic][bin_index]).collect();
        let solved = solve_complex_linear_system(regularized, rhs);
        for component in 0..4 {
            let mut sum = Complex64::new(0.0, 0.0);
            for mic in 0..mic_count {
                sum += encoding[mic][component].conj() * solved[mic];
            }
            b_freq[component][bin_index] = sum;
        }
    }
    b_freq
}

fn build_pressure_gradient_matrix(
    corrected_positions_m: &[[f64; 3]],
    freq_hz: f64,
) -> Vec<[Complex64; 4]> {
    let wavenumber = 2.0 * PI * freq_hz.max(0.0) / SPEED_OF_SOUND_MPS;
    corrected_positions_m
        .iter()
        .map(|position| {
            // Columns in model order W, X, Y, Z (see module docs for the +j sign).
            [
                Complex64::new(1.0, 0.0),
                Complex64::new(0.0, wavenumber * position[0]),
                Complex64::new(0.0, wavenumber * position[1]),
                Complex64::new(0.0, wavenumber * position[2]),
            ]
        })
        .collect()
}

fn tikhonov_lambda(freq_hz: f64) -> f64 {
    let clamped = freq_hz.abs().max(TIKHONOV_F_REF_HZ);
    TIKHONOV_LAMBDA_0 * (TIKHONOV_F_REF_HZ / clamped).powi(2)
}

fn apply_alias_lowpass(b_freq: &mut [Vec<Complex64>], freqs: &[f64], cutoff_hz: f64) {
    for (bin_index, freq_hz) in freqs.iter().enumerate() {
        let ratio = freq_hz.abs() / cutoff_hz.max(1e-9);
        let gain = 1.0 / (1.0 + ratio.powi(8)).sqrt();
        for component in b_freq.iter_mut().take(4).skip(1) {
            component[bin_index] *= gain;
        }
    }
}

fn solve_complex_linear_system(
    mut matrix: Vec<Vec<Complex64>>,
    mut rhs: Vec<Complex64>,
) -> Vec<Complex64> {
    let n = rhs.len();
    for pivot_index in 0..n {
        let mut best_row = pivot_index;
        let mut best_norm = matrix[pivot_index][pivot_index].norm_sqr();
        for row in (pivot_index + 1)..n {
            let norm = matrix[row][pivot_index].norm_sqr();
            if norm > best_norm {
                best_norm = norm;
                best_row = row;
            }
        }
        if best_norm < 1e-24 {
            continue;
        }
        if best_row != pivot_index {
            matrix.swap(best_row, pivot_index);
            rhs.swap(best_row, pivot_index);
        }
        let pivot = matrix[pivot_index][pivot_index];
        let pivot_row = matrix[pivot_index].clone();
        let pivot_rhs = rhs[pivot_index];
        for row in (pivot_index + 1)..n {
            let factor = matrix[row][pivot_index] / pivot;
            for col in pivot_index..n {
                matrix[row][col] -= factor * pivot_row[col];
            }
            rhs[row] -= factor * pivot_rhs;
        }
    }

    let mut output = vec![Complex64::new(0.0, 0.0); n];
    for row in (0..n).rev() {
        let mut sum = rhs[row];
        for col in (row + 1)..n {
            sum -= matrix[row][col] * output[col];
        }
        let pivot = matrix[row][row];
        output[row] = if pivot.norm_sqr() > 1e-24 {
            sum / pivot
        } else {
            Complex64::new(0.0, 0.0)
        };
    }
    output
}

#[path = "spatial_audio_parametric.rs"]
mod spatial_audio_parametric;
use spatial_audio_parametric::enhance_foa_parametric;

#[cfg(test)]
#[path = "spatial_audio_tests.rs"]
mod spatial_audio_tests;
