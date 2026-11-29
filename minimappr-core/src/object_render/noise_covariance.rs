//! Per-target noise covariance from target-silent frames, with explicit tiers.
//!
//! Port of `minimappr/object_render/noise_covariance.py`. Tiers are reported
//! per stem, never chosen silently:
//! * `target_silent_frames`: trace-relative loading of the configured size;
//! * `target_silent_frames_leak_robust`: same frames, leak-robust loading;
//! * `spatially_white`: too few silent frames -> identity covariance and no
//!   post-filter noise estimate.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use super::complex_linear_algebra::invert_complex_matrix;
use super::ObjectRenderError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CovarianceTier {
    TargetSilentFrames,
    TargetSilentFramesLeakRobust,
    SpatiallyWhite,
}

/// Streaming sum of `x x^H` per bin over selected frames: (bins x M x M).
#[derive(Debug, Clone)]
pub struct NoiseCovarianceAccumulator {
    channel_count: usize,
    bin_count: usize,
    outer_product_sum: Vec<Complex64>,
    frame_count: usize,
}

impl NoiseCovarianceAccumulator {
    pub fn new(bin_count: usize, channel_count: usize) -> Self {
        Self {
            channel_count,
            bin_count,
            outer_product_sum: vec![Complex64::new(0.0, 0.0); bin_count * channel_count * channel_count],
            frame_count: 0,
        }
    }

    pub fn frame_count(&self) -> usize {
        self.frame_count
    }

    /// `spectra` is `[channel][frame][bin]` for `block_frame_count` frames;
    /// `frame_selected(offset)` picks which frames of the block to add.
    pub fn add_frames(&mut self, spectra: &[Complex64], block_frame_count: usize, frame_selected: impl Fn(usize) -> bool) {
        let channels = self.channel_count;
        let bins = self.bin_count;
        for frame_offset in 0..block_frame_count {
            if !frame_selected(frame_offset) {
                continue;
            }
            for bin in 0..bins {
                let matrix = &mut self.outer_product_sum[bin * channels * channels..][..channels * channels];
                for row in 0..channels {
                    let row_value = spectra[(row * block_frame_count + frame_offset) * bins + bin];
                    for column in 0..channels {
                        let column_value = spectra[(column * block_frame_count + frame_offset) * bins + bin];
                        matrix[row * channels + column] += row_value * column_value.conj();
                    }
                }
            }
            self.frame_count += 1;
        }
    }

    pub fn mean_covariance(&self) -> Result<Vec<Complex64>, ObjectRenderError> {
        if self.frame_count == 0 {
            return Err(ObjectRenderError::InvalidInput("no frames accumulated".into()));
        }
        let scale = 1.0 / self.frame_count as f64;
        Ok(self.outer_product_sum.iter().map(|value| value * scale).collect())
    }
}

/// `R + loading * (tr(R)/M) * I` per bin (`apply_trace_relative_loading`).
pub fn apply_trace_relative_loading(covariance: &[Complex64], channel_count: usize, loading: f64) -> Vec<Complex64> {
    let mut loaded = covariance.to_vec();
    for matrix in loaded.chunks_mut(channel_count * channel_count) {
        let mean_diagonal_power =
            (0..channel_count).map(|index| matrix[index * channel_count + index].re).sum::<f64>() / channel_count as f64;
        for index in 0..channel_count {
            matrix[index * channel_count + index] += Complex64::new(loading * mean_diagonal_power, 0.0);
        }
    }
    loaded
}

#[derive(Debug, Clone)]
pub struct NoiseCovarianceEstimate {
    pub tier: CovarianceTier,
    pub target_silent_frame_count: usize,
    /// Loading actually applied (0.0 for the spatially white tier).
    pub diagonal_loading_trace_relative: f64,
    /// Unloaded covariance (bins x M x M) for the post-filter; None when white.
    pub covariance: Option<Vec<Complex64>>,
    /// Inverse of the loaded covariance (bins x M x M).
    pub loaded_inverse: Vec<Complex64>,
    /// Bins whose target-silent frames had exactly zero energy (identity used there).
    pub zero_energy_bin_count: usize,
}

pub struct NoiseCovarianceResolution {
    pub channel_count: usize,
    pub bin_count: usize,
    pub min_target_silent_frames: usize,
    pub diagonal_loading_trace_relative: f64,
    pub leak_robust_enabled: bool,
}

fn identity_matrices(bin_count: usize, channel_count: usize) -> Vec<Complex64> {
    let mut matrices = vec![Complex64::new(0.0, 0.0); bin_count * channel_count * channel_count];
    for bin in 0..bin_count {
        for index in 0..channel_count {
            matrices[bin * channel_count * channel_count + index * channel_count + index] = Complex64::new(1.0, 0.0);
        }
    }
    matrices
}

pub fn resolve_noise_covariance(
    accumulator: &NoiseCovarianceAccumulator,
    resolution: &NoiseCovarianceResolution,
) -> Result<NoiseCovarianceEstimate, ObjectRenderError> {
    let channels = resolution.channel_count;
    let silent_frame_count = accumulator.frame_count();
    if silent_frame_count < resolution.min_target_silent_frames {
        return Ok(NoiseCovarianceEstimate {
            tier: CovarianceTier::SpatiallyWhite,
            target_silent_frame_count: silent_frame_count,
            diagonal_loading_trace_relative: 0.0,
            covariance: None,
            loaded_inverse: identity_matrices(resolution.bin_count, channels),
            zero_energy_bin_count: 0,
        });
    }
    let tier = if resolution.leak_robust_enabled {
        CovarianceTier::TargetSilentFramesLeakRobust
    } else {
        CovarianceTier::TargetSilentFrames
    };
    let covariance = accumulator.mean_covariance()?;
    let mut loaded = apply_trace_relative_loading(&covariance, channels, resolution.diagonal_loading_trace_relative);
    let mut zero_energy_bin_count = 0;
    let mut loaded_inverse = Vec::with_capacity(loaded.len());
    for (bin, matrix) in loaded.chunks_mut(channels * channels).enumerate() {
        let trace: f64 = (0..channels).map(|index| covariance[bin * channels * channels + index * channels + index].re).sum();
        // Zero-energy silent frames carry no noise information: identity is the only defined choice.
        if trace <= 0.0 {
            zero_energy_bin_count += 1;
            matrix.iter_mut().for_each(|value| *value = Complex64::new(0.0, 0.0));
            for index in 0..channels {
                matrix[index * channels + index] = Complex64::new(1.0, 0.0);
            }
        }
        let inverse = invert_complex_matrix(matrix, channels).map_err(|_| {
            ObjectRenderError::Numerical(format!(
                "loaded noise covariance is singular (loading {}); loading must be > 0 for rank-deficient \
                 target-silent data",
                resolution.diagonal_loading_trace_relative
            ))
        })?;
        loaded_inverse.extend_from_slice(&inverse);
    }
    Ok(NoiseCovarianceEstimate {
        tier,
        target_silent_frame_count: silent_frame_count,
        diagonal_loading_trace_relative: resolution.diagonal_loading_trace_relative,
        covariance: Some(covariance),
        loaded_inverse,
        zero_energy_bin_count,
    })
}
