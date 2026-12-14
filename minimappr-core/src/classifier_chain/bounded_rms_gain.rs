//! One scalar gain chosen from an RMS target, a gain cap and peak headroom,
//! applied to a mono audio window (f32 samples, full scale ±1). YAMNet
//! over-predicts "Silence" on quiet input, so its window is boosted (never cut)
//! towards the target before inference, the same way the MinimapPR server
//! conditions it and the drone head was trained (gain cap 32). An exact port of
//! the reference Python implementation in the MinimapPR repository, so phone
//! and server scores agree.
//!
//! Precision follows numpy: samples, mean centring and the output are f32;
//! RMS accumulates squared f32 samples in f64.

use super::classifier_chain_error::ClassifierChainError;

/// levels.py `_EPSILON`: keeps RMS/peak finite on digital silence.
const LEVEL_EPSILON: f64 = 1e-12;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundedRmsGainConfig {
    pub target_rms_dbfs: f64,
    pub max_gain_db: f64,
    pub peak_ceiling_dbfs: f64,
    /// Subtract the window mean first (`mean_center` stage).
    pub mean_center: bool,
    /// Never attenuate below unity unless the peak ceiling forces it.
    pub boost_only: bool,
}

impl BoundedRmsGainConfig {
    /// The server's `yamnet` profile (data/audio_processing.json): -20 dBFS
    /// RMS target (0.1), +30.103 dB cap (32x), 0.98 peak ceiling.
    pub fn yamnet_server_profile() -> Self {
        Self {
            target_rms_dbfs: -20.0,
            max_gain_db: 30.10299956639812,
            peak_ceiling_dbfs: -0.175478486150103,
            mean_center: true,
            boost_only: true,
        }
    }

    pub fn target_rms(&self) -> f64 {
        decibels_to_amplitude(self.target_rms_dbfs)
    }

    pub fn max_gain(&self) -> f64 {
        decibels_to_amplitude(self.max_gain_db)
    }

    pub fn peak_ceiling(&self) -> f64 {
        decibels_to_amplitude(self.peak_ceiling_dbfs)
    }
}

impl Default for BoundedRmsGainConfig {
    fn default() -> Self {
        Self::yamnet_server_profile()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundedRmsGainReport {
    /// Linear gain applied (1.0 for an empty window).
    pub applied_gain: f64,
    pub input_rms: f64,
    pub input_peak: f64,
}

/// Conditions `samples` in place.
pub fn apply_bounded_rms_gain(
    samples: &mut [f32],
    config: &BoundedRmsGainConfig,
) -> Result<BoundedRmsGainReport, ClassifierChainError> {
    let target_rms = config.target_rms();
    let max_gain = config.max_gain();
    let peak_ceiling = config.peak_ceiling();
    if samples.is_empty() {
        return Ok(BoundedRmsGainReport { applied_gain: 1.0, input_rms: 0.0, input_peak: 0.0 });
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(ClassifierChainError::InvalidAudioConditioning {
            detail: "audio level conditioning requires finite samples".to_string(),
        });
    }
    if target_rms <= 0.0 || max_gain <= 0.0 || !(peak_ceiling > 0.0 && peak_ceiling <= 1.0) {
        return Err(ClassifierChainError::InvalidAudioConditioning {
            detail: "target_rms and max_gain must be positive; peak_ceiling must be in (0, 1]".to_string(),
        });
    }
    if config.mean_center {
        let mean = (samples.iter().map(|sample| f64::from(*sample)).sum::<f64>() / samples.len() as f64) as f32;
        samples.iter_mut().for_each(|sample| *sample -= mean);
    }
    let input_rms = root_mean_square(samples);
    let input_peak = f64::from(samples.iter().fold(0.0_f32, |peak, sample| peak.max(sample.abs()))) + LEVEL_EPSILON;
    let mut requested_gain = target_rms / input_rms.max(LEVEL_EPSILON);
    if config.boost_only {
        requested_gain = requested_gain.max(1.0);
    }
    let peak_limited_gain = peak_ceiling / input_peak;
    let mut gain = max_gain.min(requested_gain).min(peak_limited_gain);
    if config.boost_only {
        gain = gain.max(peak_limited_gain.min(1.0));
    }
    // numpy multiplies a float32 array by a Python float in float32.
    let gain_f32 = gain as f32;
    samples.iter_mut().for_each(|sample| *sample *= gain_f32);
    Ok(BoundedRmsGainReport { applied_gain: gain, input_rms, input_peak })
}

fn root_mean_square(samples: &[f32]) -> f64 {
    let sum_of_squares: f64 = samples.iter().map(|sample| f64::from(sample * sample)).sum();
    (sum_of_squares / samples.len() as f64 + LEVEL_EPSILON).sqrt()
}

fn decibels_to_amplitude(decibels: f64) -> f64 {
    10.0_f64.powf(decibels / 20.0)
}
