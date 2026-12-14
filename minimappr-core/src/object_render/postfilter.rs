//! Floor-limited single-channel Wiener post-filter on one LCMV output.
//!
//! Residual noise power is `phi_n = w^H R_n w` from the target's own unloaded
//! target-silent covariance; output power is recursively smoothed with state
//! carried across STFT blocks (the first evaluated block seeds it with its
//! first frame, as `scipy.signal.lfilter` with `zi = alpha * state` does in
//! the reference Python implementation).

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use super::complex_linear_algebra::hermitian_quadratic_form;
use super::ObjectRenderError;

pub fn recursive_smoothing_coefficient(smoothing_ms: f64, stft_hop: usize, sample_rate_hz: f64) -> f64 {
    if smoothing_ms <= 0.0 {
        return 0.0;
    }
    let hop_ms = 1000.0 * stft_hop as f64 / sample_rate_hz;
    (-hop_ms / smoothing_ms).exp()
}

/// Why the post-filter did not run (same wording as the reference implementation's summary note).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostfilterDisabledReason {
    NoTargetSilentNoiseEstimate,
    FloorZeroDecibels,
}

pub struct FloorLimitedWienerPostfilter {
    noise_covariance: Option<Vec<Complex64>>,
    channel_count: usize,
    pub floor_gain: f64,
    smoothing_coefficient: f64,
    smoothing_state: Option<Vec<f64>>,
    pub floor_limited_cell_count: usize,
    pub evaluated_cell_count: usize,
}

impl FloorLimitedWienerPostfilter {
    pub fn new(
        noise_covariance: Option<Vec<Complex64>>,
        channel_count: usize,
        floor_db: f64,
        smoothing_coefficient: f64,
    ) -> Result<Self, ObjectRenderError> {
        if floor_db > 0.0 {
            return Err(ObjectRenderError::InvalidInput("post-filter floor must be <= 0 dB".into()));
        }
        Ok(Self {
            noise_covariance,
            channel_count,
            floor_gain: 10f64.powf(floor_db / 20.0),
            smoothing_coefficient,
            smoothing_state: None,
            floor_limited_cell_count: 0,
            evaluated_cell_count: 0,
        })
    }

    pub fn disabled_reason(&self) -> Option<PostfilterDisabledReason> {
        if self.noise_covariance.is_none() {
            Some(PostfilterDisabledReason::NoTargetSilentNoiseEstimate)
        } else if self.floor_gain >= 1.0 {
            Some(PostfilterDisabledReason::FloorZeroDecibels)
        } else {
            None
        }
    }

    /// Gains (frames x bins) for output `beamformer_output` (frames x bins) and
    /// `weights` (frames x bins x M). `counted_frames` marks frames that count
    /// towards the floor-hit statistics.
    pub fn gains(
        &mut self,
        beamformer_output: &[Complex64],
        weights: &[Complex64],
        bin_count: usize,
        counted_frames: &[bool],
    ) -> Vec<f64> {
        let frame_count = counted_frames.len();
        if self.disabled_reason().is_some() {
            return vec![1.0; frame_count * bin_count];
        }
        let noise_covariance = self.noise_covariance.as_ref().expect("enabled implies covariance");
        let channels = self.channel_count;
        let alpha = self.smoothing_coefficient;
        let mut state = self.smoothing_state.take().unwrap_or_else(|| {
            if frame_count > 0 {
                beamformer_output[..bin_count].iter().map(|value| value.norm_sqr()).collect()
            } else {
                vec![0.0; bin_count]
            }
        });
        let mut gains = vec![0.0f64; frame_count * bin_count];
        for frame in 0..frame_count {
            for bin in 0..bin_count {
                let cell = frame * bin_count + bin;
                let smoothed = (1.0 - alpha) * beamformer_output[cell].norm_sqr() + alpha * state[bin];
                state[bin] = smoothed;
                let residual_noise_power = hermitian_quadratic_form(
                    &weights[cell * channels..][..channels],
                    &noise_covariance[bin * channels * channels..][..channels * channels],
                );
                let wiener = 1.0 - residual_noise_power / smoothed;
                let wiener = if wiener.is_finite() { wiener } else { self.floor_gain };
                let gain = wiener.clamp(self.floor_gain, 1.0);
                gains[cell] = gain;
                if counted_frames[frame] {
                    self.evaluated_cell_count += 1;
                    if gain <= self.floor_gain {
                        self.floor_limited_cell_count += 1;
                    }
                }
            }
        }
        self.smoothing_state = Some(state);
        gains
    }
}
