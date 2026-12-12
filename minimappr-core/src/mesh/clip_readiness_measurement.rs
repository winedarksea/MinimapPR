//! A node's own measurement of a readiness window: in-band level over the
//! window's noise floor (ranks the clip) and handling noise (excludes it).
//!
//! Both come from the audio. Handling is recognised by its shape, a sudden
//! transient that rises in the rumble band, every band around the call band
//! and the requested band itself at once, and never by the window being
//! quiet: a faint long-range call keeps its clip. A low-frequency-only event
//! (gust, engine, boom) never reaches the call band, so it never excludes.
//!
//! The whole window counts: when the call has an onset, the host's query
//! window is already the onset-centred clip the solve uses
//! (`call_pipeline_intake::clip_span`), so a transient anywhere in it is in
//! the solved span.

use crate::butterworth_biquad::{butter_highpass_sos, butter_lowpass_sos, BiquadCoefficients, BiquadState};
use crate::protocol::detection_messages::WindowContaminationCheck;
use crate::protocol::wire_codes::FrequencyBandHz;
use crate::stage1::noise_floor::energy_ratio_db;

use super::config::ClipReadinessMeasurementConfig;

const PCM16_FULL_SCALE: f32 = 32_768.0;

#[derive(Debug, Clone, PartialEq)]
pub struct WindowReadinessMeasurement {
    pub in_band_level_over_floor_db: f32,
    pub handling_noise: WindowContaminationCheck,
}

/// `None` (answered as "not measured", never as clear) when the window is
/// too short to measure or the band is not a valid band below Nyquist.
pub fn measure_readiness_window(
    samples: &[i16],
    sample_rate_hz: f64,
    band: FrequencyBandHz,
    config: &ClipReadinessMeasurementConfig,
) -> Option<WindowReadinessMeasurement> {
    let nyquist_hz = sample_rate_hz / 2.0;
    let (band_low_hz, band_high_hz) = (f64::from(band.low_hz), f64::from(band.high_hz));
    let band_is_valid = sample_rate_hz.is_finite()
        && band_low_hz.is_finite()
        && band_high_hz.is_finite()
        && band_low_hz > 0.0
        && band_low_hz < band_high_hz
        && band_high_hz < nyquist_hz;
    if !band_is_valid {
        return None;
    }
    let frame_length = ((config.frame_duration_s * sample_rate_hz).round() as usize).max(1);
    let signal_frame_count = frames_for_duration(config.signal_loudest_duration_s, config.frame_duration_s);
    let onset_lookback_frames = frames_for_duration(config.handling_rumble_onset_lookback_s, config.frame_duration_s);
    // One frame beyond the signal span, so a floor frame always exists.
    let fewest_frames = config.minimum_frames_for_measurement.max(signal_frame_count + 1);
    if samples.len() / frame_length < fewest_frames {
        return None;
    }
    let unit: Vec<f32> = samples.iter().map(|&sample| f32::from(sample) / PCM16_FULL_SCALE).collect();
    let band_frames = |low_hz: f64, high_hz: f64| frame_energies_db(&unit, low_hz, high_hz, sample_rate_hz, frame_length, config);

    let in_band_db = band_frames(band_low_hz, band_high_hz);
    let floor_db = percentile(&in_band_db, config.noise_floor_frame_percentile);
    let signal_db = mean_of_loudest(&in_band_db, signal_frame_count);

    let evidence_bands_db: Vec<Vec<f64>> = [
        (config.rumble_band_high_hz, band_low_hz),
        (band_high_hz, nyquist_hz * config.above_band_high_fraction_of_nyquist),
    ]
    .into_iter()
    .filter(|(low, high)| high - low >= config.minimum_evidence_band_width_hz)
    .map(|(low, high)| band_frames(low, high))
    .collect();
    // With no band around the call band, a transient that rises in band
    // and rumble cannot be told from a call over a gust: say so.
    let handling_noise = if evidence_bands_db.is_empty() {
        WindowContaminationCheck::NotMeasured
    } else {
        let rumble_db = band_frames(config.rumble_band_low_hz, config.rumble_band_high_hz);
        let bands = HandlingEvidenceBands { rumble_db: &rumble_db, in_band_db: &in_band_db, around_band_db: &evidence_bands_db };
        if handling_frame_present(&bands, onset_lookback_frames, config) {
            WindowContaminationCheck::Detected
        } else {
            WindowContaminationCheck::Clear
        }
    };
    Some(WindowReadinessMeasurement { in_band_level_over_floor_db: (signal_db - floor_db) as f32, handling_noise })
}

fn frames_for_duration(duration_s: f64, frame_duration_s: f64) -> usize {
    ((duration_s / frame_duration_s).ceil() as usize).max(1)
}

/// Per-frame energies (dBFS) of the bands the handling test compares.
struct HandlingEvidenceBands<'a> {
    rumble_db: &'a [f64],
    in_band_db: &'a [f64],
    around_band_db: &'a [Vec<f64>],
}

/// A frame is handling when the rumble band reaches a real mechanical level
/// and rises suddenly, and in that same frame every band around the call
/// band and the call band itself rise too: a broadband knock or rub that
/// reaches the requested band. A call rises in its own band only; a gust,
/// engine or boom rises in the rumble band only (or swells too slowly).
fn handling_frame_present(bands: &HandlingEvidenceBands<'_>, onset_lookback_frames: usize, config: &ClipReadinessMeasurementConfig) -> bool {
    let rise_db = config.broadband_transient_rise_over_median_db;
    let rumble_median_db = percentile(bands.rumble_db, 0.5);
    let in_band_median_db = percentile(bands.in_band_db, 0.5);
    let around_medians_db: Vec<f64> = bands.around_band_db.iter().map(|frames| percentile(frames, 0.5)).collect();
    (0..bands.rumble_db.len()).any(|frame| {
        let rumble_db = bands.rumble_db[frame];
        if rumble_db < config.handling_minimum_rumble_level_dbfs || rumble_db - rumble_median_db < rise_db {
            return false;
        }
        let lookback_start = frame.saturating_sub(onset_lookback_frames);
        let quietest_before_db = bands.rumble_db[lookback_start..frame].iter().copied().fold(f64::INFINITY, f64::min);
        // The first frame has no look-back: it cannot show a sudden rise.
        let sudden = frame > 0 && rumble_db - quietest_before_db >= rise_db;
        sudden
            && bands.in_band_db[frame] - in_band_median_db >= rise_db
            && bands
                .around_band_db
                .iter()
                .zip(&around_medians_db)
                .all(|(frames, median_db)| frames[frame] - median_db >= rise_db)
    })
}

/// Mean-square energy (dBFS) of each whole frame after a Butterworth
/// band-pass. Each section starts in its steady state for the first sample
/// so a DC offset does not ring into frame 0 and read as a transient.
fn frame_energies_db(
    unit_samples: &[f32],
    low_hz: f64,
    high_hz: f64,
    sample_rate_hz: f64,
    frame_length: usize,
    config: &ClipReadinessMeasurementConfig,
) -> Vec<f64> {
    let rate = sample_rate_hz.round() as u32;
    let mut cascade = butter_highpass_sos(low_hz, rate, config.band_filter_order);
    cascade.extend(butter_lowpass_sos(high_hz, rate, config.band_filter_order));
    let mut states = steady_states(&cascade, unit_samples.first().copied().unwrap_or(0.0));
    let frame_count = unit_samples.len() / frame_length;
    let mut energies_db = Vec::with_capacity(frame_count);
    for frame in unit_samples.chunks_exact(frame_length) {
        let mut sum_of_squares = 0.0_f64;
        for &sample in frame {
            let filtered = cascade
                .iter()
                .zip(states.iter_mut())
                .fold(sample, |value, (section, state)| section.process(value, state));
            sum_of_squares += f64::from(filtered) * f64::from(filtered);
        }
        energies_db.push(energy_ratio_db(sum_of_squares / frame_length as f64, 1.0));
    }
    energies_db
}

fn steady_states(cascade: &[BiquadCoefficients], first_sample: f32) -> Vec<BiquadState> {
    let mut value = first_sample;
    cascade
        .iter()
        .map(|section| {
            let (state, settled_output) = section.steady_state_for_constant_input(value);
            value = settled_output;
            state
        })
        .collect()
}

/// Mean (dB) of the `count` loudest frames; `count` ≤ `values.len()`.
fn mean_of_loudest(values: &[f64], count: usize) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted[..count].iter().sum::<f64>() / count as f64
}

/// Nearest-rank percentile, `fraction` in [0, 1].
fn percentile(values: &[f64], fraction: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = (fraction.clamp(0.0, 1.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank]
}

#[cfg(test)]
#[path = "clip_readiness_measurement_tests.rs"]
mod tests;
