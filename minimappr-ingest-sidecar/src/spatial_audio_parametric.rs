//! Parametric first-order enhancement (mirror of
//! `minimappr/spatial_audio/parametric.py`). Input/output are AmbiX ACN rows
//! `[W, Y, Z, X]`, SN3D: a plane wave's velocity rows are exactly `u * W`.

use num_complex::Complex64;
use rustfft::{FftDirection, FftPlanner};

use super::{hanning_window, AmbisonicsProfile, ACN_W, FIRST_ORDER_ACN_ROWS_FOR_XYZ};

pub(super) fn enhance_foa_parametric(
    foa_linear: &[Vec<f32>],
    sample_rate_hz: u32,
    profile: &AmbisonicsProfile,
    frame_size: usize,
) -> Vec<Vec<f32>> {
    if foa_linear.len() != 4 || foa_linear[0].is_empty() {
        return foa_linear.to_vec();
    }
    let hop_size = ((frame_size as f64 * profile.hop_fraction).round() as usize).max(1);
    let window = sqrt_hann_window(frame_size);
    let spectra = stft_channels(foa_linear, frame_size, hop_size, &window);
    let frame_count = spectra[0].len();
    let bin_count = spectra[0][0].len();
    let freqs: Vec<f64> = (0..bin_count)
        .map(|bin| bin as f64 * sample_rate_hz as f64 / frame_size as f64)
        .collect();
    let directions = smoothed_intensity_directions(
        &spectra,
        hop_size,
        sample_rate_hz,
        profile.intensity_smoothing_ms,
    );
    let diffuseness = smoothed_diffuseness(
        &spectra,
        &directions,
        hop_size,
        sample_rate_hz,
        profile.diffuseness_smoothing_ms,
    );

    let mut output_spectra = spectra.clone();
    let mut energy_values = Vec::with_capacity(frame_count * bin_count);
    for frame in 0..frame_count {
        for bin in 0..bin_count {
            let mut energy = spectra[0][frame][bin].norm_sqr();
            for component in spectra.iter().take(4).skip(1) {
                energy += component[frame][bin].norm_sqr();
            }
            energy_values.push(energy);
        }
    }
    let energy_floor = percentile(&mut energy_values, 35.0);
    let low_hz = profile.min_parametric_hz;
    let high_hz = 0.5 * sample_rate_hz as f64 * profile.max_parametric_fraction_of_nyquist;

    for frame in 0..frame_count {
        for (bin, freq_hz) in freqs.iter().enumerate() {
            let mut energy = spectra[0][frame][bin].norm_sqr();
            for component in spectra.iter().take(4).skip(1) {
                energy += component[frame][bin].norm_sqr();
            }
            let confidence = energy / (energy + energy_floor + 1e-12);
            let mut blend =
                profile.max_parametric_blend * (1.0 - diffuseness[frame][bin]) * confidence;
            if confidence < profile.min_confidence_for_blend
                || *freq_hz < low_hz
                || *freq_hz > high_hz
            {
                blend = 0.0;
            }
            blend = blend.clamp(0.0, profile.max_parametric_blend);
            output_spectra[ACN_W][frame][bin] = spectra[ACN_W][frame][bin];
            for (axis, &row) in FIRST_ORDER_ACN_ROWS_FOR_XYZ.iter().enumerate() {
                // SN3D: a plane wave's velocity rows are exactly u * W.
                let parametric_xyz = spectra[ACN_W][frame][bin] * directions[frame][axis];
                output_spectra[row][frame][bin] =
                    spectra[row][frame][bin] * (1.0 - blend) + parametric_xyz * blend;
            }
        }
    }

    istft_channels(
        &output_spectra,
        frame_size,
        hop_size,
        foa_linear[0].len(),
        &window,
    )
}

fn sqrt_hann_window(n: usize) -> Vec<f64> {
    hanning_window(n).into_iter().map(f64::sqrt).collect()
}

fn stft_channels(
    channels: &[Vec<f32>],
    frame_size: usize,
    hop_size: usize,
    window: &[f64],
) -> Vec<Vec<Vec<Complex64>>> {
    let channel_count = channels.len();
    let n_samples = channels[0].len();
    let frame_count = ((n_samples.saturating_sub(frame_size)).max(1) as f64 / hop_size as f64)
        .ceil() as usize
        + 1;
    let bin_count = (frame_size / 2) + 1;
    let mut spectra =
        vec![vec![vec![Complex64::new(0.0, 0.0); bin_count]; frame_count]; channel_count];
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft(frame_size, FftDirection::Forward);
    for channel_index in 0..channel_count {
        for frame_index in 0..frame_count {
            let start = frame_index * hop_size;
            let end = (start + frame_size).min(n_samples);
            let actual = end.saturating_sub(start);
            let mut buffer = vec![Complex64::new(0.0, 0.0); frame_size];
            for sample_index in 0..actual {
                buffer[sample_index].re =
                    channels[channel_index][start + sample_index] as f64 * window[sample_index];
            }
            fft.process(&mut buffer);
            spectra[channel_index][frame_index][..bin_count].copy_from_slice(&buffer[..bin_count]);
        }
    }
    spectra
}

fn istft_channels(
    spectra: &[Vec<Vec<Complex64>>],
    frame_size: usize,
    hop_size: usize,
    n_samples: usize,
    window: &[f64],
) -> Vec<Vec<f32>> {
    let channel_count = spectra.len();
    let frame_count = spectra[0].len();
    let bin_count = (frame_size / 2) + 1;
    let mut output = vec![vec![0.0f64; n_samples]; channel_count];
    let mut norm = vec![0.0f64; n_samples];
    let mut planner = FftPlanner::<f64>::new();
    let ifft = planner.plan_fft(frame_size, FftDirection::Inverse);

    for frame_index in 0..frame_count {
        let start = frame_index * hop_size;
        let end = (start + frame_size).min(n_samples);
        let actual = end.saturating_sub(start);
        if actual == 0 {
            continue;
        }
        for channel_index in 0..channel_count {
            let mut spectrum = vec![Complex64::new(0.0, 0.0); frame_size];
            spectrum[..bin_count]
                .copy_from_slice(&spectra[channel_index][frame_index][..bin_count]);
            for bin in 1..(frame_size / 2) {
                spectrum[frame_size - bin] = spectrum[bin].conj();
            }
            ifft.process(&mut spectrum);
            for sample_index in 0..actual {
                output[channel_index][start + sample_index] +=
                    (spectrum[sample_index].re / frame_size as f64) * window[sample_index];
            }
        }
        for sample_index in 0..actual {
            norm[start + sample_index] += window[sample_index] * window[sample_index];
        }
    }

    output
        .into_iter()
        .map(|mut channel| {
            for (sample, normalizer) in channel.iter_mut().zip(norm.iter()) {
                if *normalizer > 1e-12 {
                    *sample /= *normalizer;
                }
            }
            channel.into_iter().map(|sample| sample as f32).collect()
        })
        .collect()
}

fn smoothed_intensity_directions(
    spectra: &[Vec<Vec<Complex64>>],
    hop_size: usize,
    sample_rate_hz: u32,
    smoothing_ms: f64,
) -> Vec<[f64; 3]> {
    let frame_count = spectra[0].len();
    let bin_count = spectra[0][0].len();
    let alpha = ema_alpha(hop_size, sample_rate_hz, smoothing_ms);
    let mut previous = [1.0, 0.0, 0.0];
    let mut directions = vec![[1.0, 0.0, 0.0]; frame_count];
    for frame in 0..frame_count {
        let mut vector = [0.0, 0.0, 0.0];
        for bin in 0..bin_count {
            let w_conj = spectra[ACN_W][frame][bin].conj();
            for (axis, &row) in FIRST_ORDER_ACN_ROWS_FOR_XYZ.iter().enumerate() {
                vector[axis] += (w_conj * spectra[row][frame][bin]).re;
            }
        }
        if vector_norm(vector) > 1e-12 {
            previous = [
                alpha * previous[0] + (1.0 - alpha) * vector[0],
                alpha * previous[1] + (1.0 - alpha) * vector[1],
                alpha * previous[2] + (1.0 - alpha) * vector[2],
            ];
        }
        directions[frame] = normalize_vec3_f64(previous);
    }
    directions
}

fn smoothed_diffuseness(
    spectra: &[Vec<Vec<Complex64>>],
    directions: &[[f64; 3]],
    hop_size: usize,
    sample_rate_hz: u32,
    smoothing_ms: f64,
) -> Vec<Vec<f64>> {
    let frame_count = spectra[0].len();
    let bin_count = spectra[0][0].len();
    let alpha = ema_alpha(hop_size, sample_rate_hz, smoothing_ms);
    let mut raw = vec![vec![0.0; bin_count]; frame_count];
    for frame in 0..frame_count {
        for bin in 0..bin_count {
            let [x_row, y_row, z_row] = FIRST_ORDER_ACN_ROWS_FOR_XYZ;
            let projected = spectra[x_row][frame][bin] * directions[frame][0]
                + spectra[y_row][frame][bin] * directions[frame][1]
                + spectra[z_row][frame][bin] * directions[frame][2];
            let directional_energy = projected.norm_sqr();
            let total_velocity_energy = spectra[1][frame][bin].norm_sqr()
                + spectra[2][frame][bin].norm_sqr()
                + spectra[3][frame][bin].norm_sqr();
            raw[frame][bin] =
                (1.0 - (directional_energy / (total_velocity_energy + 1e-12))).clamp(0.0, 1.0);
        }
    }
    let mut previous = raw[0].clone();
    let mut smoothed = vec![vec![0.0; bin_count]; frame_count];
    for frame in 0..frame_count {
        for bin in 0..bin_count {
            previous[bin] = alpha * previous[bin] + (1.0 - alpha) * raw[frame][bin];
            smoothed[frame][bin] = previous[bin];
        }
    }
    smoothed
}

fn ema_alpha(hop_size: usize, sample_rate_hz: u32, smoothing_ms: f64) -> f64 {
    let tau_s = (smoothing_ms / 1000.0).max(1e-3);
    let hop_s = hop_size as f64 / sample_rate_hz as f64;
    (-hop_s / tau_s).exp()
}

fn percentile(values: &mut [f64], percentile: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    let position = (values.len() - 1) as f64 * (percentile / 100.0);
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    if low == high {
        values[low]
    } else {
        let fraction = position - low as f64;
        values[low] * (1.0 - fraction) + values[high] * fraction
    }
}

fn vector_norm(vector: [f64; 3]) -> f64 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt()
}

fn normalize_vec3_f64(vector: [f64; 3]) -> [f64; 3] {
    let norm = vector_norm(vector);
    if norm <= 1e-12 {
        [1.0, 0.0, 0.0]
    } else {
        [vector[0] / norm, vector[1] / norm, vector[2] / norm]
    }
}
