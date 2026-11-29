//! Spatially coherent noise for the late reverberant tail of one device.
//!
//! A diffuse (isotropic) reverberant field is not independent between
//! nearby microphones: the cross-spectrum of two omnis d metres apart is
//! Γ(f) = sinc(k d) = sin(k d) / (k d), k = 2π f / c, so a 5 cm tetra's
//! capsules are strongly coherent below ~3 kHz. Independent noise per mic
//! would make the late tail look like spatially white noise, which wrongly
//! helps any beamformer (it gets the full N-fold white-noise gain on the
//! reverberation). Here N independent white noises are mixed per FFT bin
//! by the lower Cholesky factor of Γ(f), giving outputs whose expected
//! cross-spectral coherence is exactly sinc(k d_ij) at every frequency and
//! whose expected variance is one.

use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

use crate::physics::geometry::{distance, Vec3};
use crate::signals::noise::{derive_stream_rng, standard_normal_approx};

const DIFFUSE_TAIL_RNG_PURPOSE: &str = "room_diffuse_late_tail";

/// Numerical settings of the coherence synthesis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffuseFieldCoherenceConfig {
    /// Added to Γ's diagonal before factoring. At low frequency Γ tends to
    /// the all-ones (rank-one) matrix, so a tiny loading keeps the factor
    /// defined; it lowers every coherence by a relative 1e-9 (unmeasurable).
    pub cholesky_diagonal_loading: f64,
}

impl Default for DiffuseFieldCoherenceConfig {
    fn default() -> Self {
        Self {
            cholesky_diagonal_loading: 1e-9,
        }
    }
}

/// sinc(k d): coherence of an ideal 3-D diffuse field between two omnis.
pub fn diffuse_field_coherence(
    separation_m: f64,
    frequency_hz: f64,
    speed_of_sound_mps: f64,
) -> f64 {
    let argument = std::f64::consts::TAU * frequency_hz * separation_m / speed_of_sound_mps;
    if argument.abs() < f64::EPSILON {
        1.0
    } else {
        argument.sin() / argument
    }
}

/// Lower Cholesky factor of a symmetric positive-definite matrix (row-major).
fn cholesky_lower(matrix: &[f64], size: usize) -> Result<Vec<f64>, String> {
    let mut lower = vec![0.0f64; size * size];
    for row in 0..size {
        for column in 0..=row {
            let partial: f64 = (0..column)
                .map(|k| lower[row * size + k] * lower[column * size + k])
                .sum();
            let value = matrix[row * size + column] - partial;
            if row == column {
                if !(value > 0.0) {
                    return Err(format!(
                        "diffuse coherence matrix is not positive definite (pivot {value:e}); \
                         raise cholesky_diagonal_loading"
                    ));
                }
                lower[row * size + column] = value.sqrt();
            } else {
                lower[row * size + column] = value / lower[column * size + column];
            }
        }
    }
    Ok(lower)
}

/// Request for one device's coherent tail noise.
pub struct DiffuseCoherentNoiseRequest<'a> {
    /// Mic positions (any common frame); only their separations matter.
    pub mic_positions_m: &'a [Vec3],
    pub sample_count: usize,
    pub sample_rate_hz: f64,
    pub speed_of_sound_mps: f64,
    pub scenario_seed: u64,
    /// Keys this device's streams; mic j draws from (stream_index, j).
    pub stream_index: u64,
    pub coherence: DiffuseFieldCoherenceConfig,
}

/// One unit-variance noise sequence per mic, mutually coherent as sinc(k d).
pub fn generate_diffuse_coherent_noise(
    request: &DiffuseCoherentNoiseRequest,
) -> Result<Vec<Vec<f64>>, String> {
    let mic_count = request.mic_positions_m.len();
    if mic_count == 0 || request.sample_count == 0 {
        return Ok(vec![Vec::new(); mic_count]);
    }
    if !(request.sample_rate_hz > 0.0 && request.speed_of_sound_mps > 0.0) {
        return Err("diffuse noise needs positive sample rate and speed of sound".into());
    }
    // Circular synthesis: the inter-mic delays (< 1 ms) are far below the
    // FFT length, so the wrap-around is immaterial.
    let fft_length = request.sample_count.next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(fft_length);
    let inverse = planner.plan_fft_inverse(fft_length);

    let independent_spectra: Vec<Vec<Complex64>> = (0..mic_count)
        .map(|mic_index| {
            let purpose = format!("{DIFFUSE_TAIL_RNG_PURPOSE}/mic{mic_index}");
            let mut rng = derive_stream_rng(request.scenario_seed, &purpose, request.stream_index);
            let mut spectrum: Vec<Complex64> = (0..fft_length)
                .map(|_| Complex64::new(standard_normal_approx(&mut rng) as f64, 0.0))
                .collect();
            forward.process(&mut spectrum);
            spectrum
        })
        .collect();

    let separations: Vec<f64> = (0..mic_count * mic_count)
        .map(|index| {
            distance(
                request.mic_positions_m[index / mic_count],
                request.mic_positions_m[index % mic_count],
            )
        })
        .collect();
    let mut mixed: Vec<Vec<Complex64>> =
        vec![vec![Complex64::new(0.0, 0.0); fft_length]; mic_count];
    let mut coherence_matrix = vec![0.0f64; mic_count * mic_count];
    for bin in 0..=fft_length / 2 {
        let frequency_hz = bin as f64 * request.sample_rate_hz / fft_length as f64;
        for (slot, &separation_m) in coherence_matrix.iter_mut().zip(&separations) {
            *slot = diffuse_field_coherence(separation_m, frequency_hz, request.speed_of_sound_mps);
        }
        for diagonal in 0..mic_count {
            coherence_matrix[diagonal * mic_count + diagonal] +=
                request.coherence.cholesky_diagonal_loading;
        }
        let lower = cholesky_lower(&coherence_matrix, mic_count)?;
        // Γ depends on |f| only, so the same real factor serves the mirrored
        // bin and the output stays Hermitian (real in time).
        let mirrored = (fft_length - bin) % fft_length;
        for target in [bin, mirrored] {
            for mic in 0..mic_count {
                mixed[mic][target] = (0..=mic)
                    .map(|source| {
                        independent_spectra[source][target] * lower[mic * mic_count + source]
                    })
                    .sum();
            }
        }
    }
    let normalization = 1.0 / fft_length as f64;
    Ok(mixed
        .into_iter()
        .map(|mut spectrum| {
            inverse.process(&mut spectrum);
            spectrum
                .iter()
                .take(request.sample_count)
                .map(|value| value.re * normalization)
                .collect()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coherence_is_one_at_dc_and_follows_sinc() {
        assert_eq!(diffuse_field_coherence(0.05, 0.0, 343.0), 1.0);
        // First zero of sinc(kd) at kd = π → f = c / (2 d).
        assert!(diffuse_field_coherence(0.05, 343.0 / 0.1, 343.0).abs() < 1e-12);
    }

    #[test]
    fn cholesky_reconstructs_and_rejects_indefinite() {
        let matrix = [4.0, 2.0, 2.0, 3.0];
        let lower = cholesky_lower(&matrix, 2).unwrap();
        let rebuilt = [
            lower[0] * lower[0],
            lower[2] * lower[0],
            lower[2] * lower[0],
            lower[2] * lower[2] + lower[3] * lower[3],
        ];
        for (a, b) in matrix.iter().zip(rebuilt) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(cholesky_lower(&[1.0, 2.0, 2.0, 1.0], 2).is_err());
    }
}
