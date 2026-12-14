//! Tunables of the sustained narrowband detector
//! ([`super::sustained_narrowband_detector`]) and the Stage 1 band analyzer /
//! noise-floor configuration they imply at any sample rate.

use serde::{Deserialize, Serialize};

use crate::stage1::{Stage1Configuration, Stage1DetectionMode};

/// The rate the `*_at_base_rate` sample counts are stated at.
pub const SUSTAINED_NARROWBAND_BASE_SAMPLE_RATE_HZ: u32 = 48_000;

/// Tunables of the sustained narrowband detector. Defaults equal the reference
/// Python implementation's (a parity test asserts this); its field comments
/// in the MinimapPR repository explain each value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SustainedNarrowbandDetectorConfiguration {
    /// 20 ms hop, 85 ms window at 48 kHz: ~12 Hz bins concentrate a tone.
    pub hop_samples_at_base_rate: usize,
    pub analysis_window_samples_at_base_rate: usize,
    /// 200 Hz-4 kHz: howl fundamentals and low harmonics, most FM tones.
    pub band_count: usize,
    pub lowest_band_edge_hz: f64,
    pub highest_band_edge_hz: f64,
    pub minimum_band_width_bins: usize,
    /// 100 ms band-energy averaging against chi-square flicker.
    pub band_energy_smoothing_frames: usize,
    pub noise_floor_warmup_frames: u64,
    pub noise_floor_warmup_smoothing: f64,
    pub noise_floor_tracking_smoothing: f64,
    /// Near-frozen rise above the gate: a call does not lift its own floor.
    pub noise_floor_rise_while_active_smoothing: f64,
    pub noise_floor_fall_smoothing: f64,
    pub noise_floor_update_gate_db: f64,
    /// Bands next to the peak skipped by the flank reference (a vibrato
    /// tone spreads into its neighbour), then how many bands each side form it.
    pub flank_guard_bands: usize,
    pub flank_width_bands: usize,
    pub frame_contrast_ceiling_db: f64,
    /// CUSUM drift: noise contrast (max-over-bands flicker) drains evidence.
    pub evidence_reference_contrast_db: f64,
    pub open_evidence_db_seconds: f64,
    pub minimum_call_seconds_to_open: f64,
    /// A frame at or above this is part of the call: it starts the span,
    /// extends it and holds it open (well above noise flicker).
    pub call_contrast_db: f64,
    pub close_release_seconds: f64,
    pub max_open_seconds: f64,
}

impl Default for SustainedNarrowbandDetectorConfiguration {
    fn default() -> Self {
        Self {
            hop_samples_at_base_rate: 960,
            analysis_window_samples_at_base_rate: 4096,
            band_count: 48,
            lowest_band_edge_hz: 200.0,
            highest_band_edge_hz: 4_000.0,
            minimum_band_width_bins: 3,
            band_energy_smoothing_frames: 5,
            noise_floor_warmup_frames: 50,
            noise_floor_warmup_smoothing: 0.1,
            noise_floor_tracking_smoothing: 0.01,
            noise_floor_rise_while_active_smoothing: 0.0005,
            noise_floor_fall_smoothing: 0.05,
            noise_floor_update_gate_db: 3.0,
            flank_guard_bands: 1,
            flank_width_bands: 3,
            frame_contrast_ceiling_db: 15.0,
            evidence_reference_contrast_db: 3.0,
            open_evidence_db_seconds: 3.0,
            minimum_call_seconds_to_open: 0.5,
            call_contrast_db: 5.0,
            close_release_seconds: 0.3,
            max_open_seconds: 4.0,
        }
    }
}

impl SustainedNarrowbandDetectorConfiguration {
    /// The Stage 1 band analyzer / floor configuration at `sample_rate_hz`.
    pub fn stage1_configuration(
        &self,
        sample_rate_hz: u32,
    ) -> Result<Stage1Configuration, String> {
        let base = Stage1Configuration {
            input_sample_rate_hz: SUSTAINED_NARROWBAND_BASE_SAMPLE_RATE_HZ,
            hop_length_samples: self.hop_samples_at_base_rate,
            analysis_window_samples: self.analysis_window_samples_at_base_rate,
            band_count: self.band_count,
            history_lowest_band_edge_hz: self.lowest_band_edge_hz,
            history_highest_band_edge_hz: self.highest_band_edge_hz,
            minimum_band_width_bins: self.minimum_band_width_bins,
            trigger_band_low_hz: self.lowest_band_edge_hz,
            trigger_band_high_hz: self.highest_band_edge_hz,
            noise_floor_warmup_frames: self.noise_floor_warmup_frames,
            noise_floor_warmup_smoothing: self.noise_floor_warmup_smoothing,
            noise_floor_tracking_smoothing: self.noise_floor_tracking_smoothing,
            noise_floor_rise_while_active_smoothing: self.noise_floor_rise_while_active_smoothing,
            noise_floor_fall_smoothing: self.noise_floor_fall_smoothing,
            noise_floor_update_gate_db: self.noise_floor_update_gate_db,
            ..Stage1Configuration::for_mode(Stage1DetectionMode::LowBand)
        };
        base.at_sample_rate(sample_rate_hz)
    }
}
