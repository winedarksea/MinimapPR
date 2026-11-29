//! Stage 1 configuration at an arbitrary sample rate (plan package 2B).
//!
//! `Stage1Configuration::for_mode` is tuned at the 48 kHz device rate, but
//! server-side detectors (the sustained narrowband family) run on whatever
//! rate a node streams (16 kHz Pico tetras, 44.1 kHz phones). Rescaling keeps
//! every duration (hop, analysis window) and every band edge in Hz, so the
//! band layout, FFT bin width and per-frame floor smoothing mean the same at
//! every rate; only the top edges are clamped below Nyquist.
//!
//! Mirrored by `minimappr/core/stage1_band_analysis.py::configuration_at_sample_rate`.

use super::configuration::Stage1Configuration;

/// Band edges above this fraction of Nyquist are clamped: the anti-alias
/// roll-off makes the top bins unreliable.
pub const STAGE1_USABLE_NYQUIST_FRACTION: f64 = 0.95;
/// An FFT window needs at least two samples (one positive-frequency bin).
const MINIMUM_ANALYSIS_WINDOW_SAMPLES: usize = 2;

impl Stage1Configuration {
    /// The same configuration at `sample_rate_hz`: hop and window keep their
    /// durations (rounded half away from zero), band edges keep their Hz,
    /// with the history and trigger top edges clamped to the usable band.
    /// Errors when no band remains (the lowest edge is above the usable top).
    pub fn at_sample_rate(&self, sample_rate_hz: u32) -> Result<Self, String> {
        if sample_rate_hz == 0 {
            return Err("sample rate must be > 0".to_string());
        }
        let scale = f64::from(sample_rate_hz) / f64::from(self.input_sample_rate_hz);
        let usable_top_hz = STAGE1_USABLE_NYQUIST_FRACTION * f64::from(sample_rate_hz) / 2.0;
        let history_highest_band_edge_hz = self.history_highest_band_edge_hz.min(usable_top_hz);
        if self.history_lowest_band_edge_hz >= history_highest_band_edge_hz {
            return Err(format!(
                "lowest band edge {} Hz is not below the usable top {} Hz at {} Hz",
                self.history_lowest_band_edge_hz, history_highest_band_edge_hz, sample_rate_hz
            ));
        }
        let rescaled_samples = |samples: usize, minimum: usize| {
            ((samples as f64 * scale).round() as usize).max(minimum)
        };
        Ok(Self {
            input_sample_rate_hz: sample_rate_hz,
            hop_length_samples: rescaled_samples(self.hop_length_samples, 1),
            analysis_window_samples: rescaled_samples(
                self.analysis_window_samples,
                MINIMUM_ANALYSIS_WINDOW_SAMPLES,
            ),
            history_highest_band_edge_hz,
            trigger_band_high_hz: self.trigger_band_high_hz.min(usable_top_hz),
            ..self.clone()
        })
    }
}

#[cfg(test)]
#[path = "configuration_at_sample_rate_tests.rs"]
mod configuration_at_sample_rate_tests;
