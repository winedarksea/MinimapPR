//! A node's own measurement of a readiness window: in-band level over the
//! window's noise floor (ranks the clip) and handling noise (excludes it).
//!
//! Both come from the audio. Handling is recognised by its shape, a
//! low-frequency thump or a transient that rises in every band at once, and
//! never by the window being quiet: a faint long-range call keeps its clip.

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

/// `None` when the window is too short to measure (fewer than
/// `minimum_frames_for_measurement` frames).
pub fn measure_readiness_window(
    samples: &[i16],
    sample_rate_hz: f64,
    band: FrequencyBandHz,
    config: &ClipReadinessMeasurementConfig,
) -> Option<WindowReadinessMeasurement> {
    let frame_length = ((config.frame_duration_s * sample_rate_hz).round() as usize).max(1);
    if samples.len() / frame_length < config.minimum_frames_for_measurement.max(1) {
        return None;
    }
    let unit: Vec<f32> = samples.iter().map(|&sample| f32::from(sample) / PCM16_FULL_SCALE).collect();
    let nyquist_hz = sample_rate_hz / 2.0;
    let band_frames = |low_hz: f64, high_hz: f64| frame_energies_db(&unit, low_hz, high_hz, sample_rate_hz, frame_length, config);

    let in_band_db = band_frames(f64::from(band.low_hz), f64::from(band.high_hz));
    let floor_db = percentile(&in_band_db, config.noise_floor_frame_percentile);
    let signal_db = percentile(&in_band_db, config.signal_frame_percentile);

    let rumble_db = band_frames(config.rumble_band_low_hz, config.rumble_band_high_hz);
    let evidence_bands_db: Vec<Vec<f64>> = [
        (config.rumble_band_high_hz, f64::from(band.low_hz)),
        (f64::from(band.high_hz), nyquist_hz * config.above_band_high_fraction_of_nyquist),
    ]
    .into_iter()
    .filter(|(low, high)| high - low >= config.minimum_evidence_band_width_hz)
    .map(|(low, high)| band_frames(low, high))
    .collect();

    let handled = handling_frame_present(&rumble_db, &in_band_db, &evidence_bands_db, config);
    Some(WindowReadinessMeasurement {
        in_band_level_over_floor_db: (signal_db - floor_db) as f32,
        handling_noise: if handled { WindowContaminationCheck::Detected } else { WindowContaminationCheck::Clear },
    })
}

/// A frame is handling when the rumble band reaches a real mechanical level
/// and either thumps (sudden, and louder than the call band in that frame)
/// or rises with every out-of-call-band band at once (a broadband tap or
/// rub). A call rises in its own band only, so neither fires on birdsong.
fn handling_frame_present(
    rumble_db: &[f64],
    in_band_db: &[f64],
    evidence_bands_db: &[Vec<f64>],
    config: &ClipReadinessMeasurementConfig,
) -> bool {
    let rumble_median_db = percentile(rumble_db, 0.5);
    let evidence_medians_db: Vec<f64> = evidence_bands_db.iter().map(|frames| percentile(frames, 0.5)).collect();
    (0..rumble_db.len()).any(|frame| {
        let rumble_rise_db = rumble_db[frame] - rumble_median_db;
        if rumble_db[frame] < config.handling_minimum_rumble_level_dbfs {
            return false;
        }
        let thump = rumble_rise_db >= config.rumble_burst_rise_over_median_db
            && rumble_db[frame] - in_band_db[frame] >= config.rumble_burst_over_in_band_db;
        let broadband = !evidence_bands_db.is_empty()
            && rumble_rise_db >= config.broadband_transient_rise_over_median_db
            && evidence_bands_db
                .iter()
                .zip(&evidence_medians_db)
                .all(|(frames, median_db)| frames[frame] - median_db >= config.broadband_transient_rise_over_median_db);
        thump || broadband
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
