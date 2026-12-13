//! The detection review's trigger test (field_app_detection_review.md): a
//! 1 s smoothly tapered tone after 3 s of noise. The Birds trigger stays
//! closed at 700 Hz and opens at 3 kHz; with a low-band category selected
//! the bank opens for both. The Birds detector itself is unchanged.

mod common;

use common::{decibels_to_amplitude, SeededGaussianNoise, DEVICE_SAMPLE_RATE_HZ};
use minimappr_core::field_classification::{stage1_detection_modes_for_categories, ReportableSoundCategory};
use minimappr_core::stage1::{Stage1DetectionMode, Stage1DetectorBank, Stage1DetectorBankConfiguration, Stage1Event};

const NOISE_RMS_DBFS: f64 = -50.0;
const NOISE_LEAD_SECONDS: f64 = 3.0;
const TONE_SECONDS: f64 = 1.0;
const TRAILING_NOISE_SECONDS: f64 = 2.0;
/// Raised-cosine edges: no click, so only the tone's own band can trigger.
const TONE_TAPER_SECONDS: f64 = 0.1;
/// Rise times over which one note's two stamps were measured to pair.
const MEASURED_TAPER_SECONDS: [f64; 3] = [0.005, 0.02, 0.1];
const BLOCK_SAMPLES: usize = 960;

fn tone_after_noise(tone_hz: f64) -> Vec<i16> {
    tapered_tone_after_noise(tone_hz, TONE_TAPER_SECONDS)
}

fn tapered_tone_after_noise(tone_hz: f64, taper_seconds: f64) -> Vec<i16> {
    let total_samples = ((NOISE_LEAD_SECONDS + TONE_SECONDS + TRAILING_NOISE_SECONDS) * DEVICE_SAMPLE_RATE_HZ) as usize;
    let mut signal = SeededGaussianNoise::new(700).samples(total_samples, decibels_to_amplitude(NOISE_RMS_DBFS));
    let tone_start = (NOISE_LEAD_SECONDS * DEVICE_SAMPLE_RATE_HZ) as usize;
    let tone_length = (TONE_SECONDS * DEVICE_SAMPLE_RATE_HZ) as usize;
    let taper_length = taper_seconds * DEVICE_SAMPLE_RATE_HZ;
    // Tone RMS equal to the broadband noise RMS.
    let tone_amplitude = decibels_to_amplitude(NOISE_RMS_DBFS) * std::f64::consts::SQRT_2;
    for offset in 0..tone_length {
        let edge_distance = offset.min(tone_length - 1 - offset) as f64;
        let taper = if edge_distance >= taper_length { 1.0 } else { 0.5 - 0.5 * (std::f64::consts::PI * edge_distance / taper_length).cos() };
        let phase = 2.0 * std::f64::consts::PI * tone_hz * offset as f64 / DEVICE_SAMPLE_RATE_HZ;
        signal[tone_start + offset] += taper * tone_amplitude * phase.sin();
    }
    signal.iter().map(|value| (value * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16).collect()
}

/// Trigger openings (device sample indices) for `categories`.
fn trigger_openings(categories: &[ReportableSoundCategory], tone_hz: f64) -> Vec<u64> {
    let modes = stage1_detection_modes_for_categories(categories);
    let mut bank = Stage1DetectorBank::for_modes(&modes, Stage1DetectorBankConfiguration::default());
    let mut openings = Vec::new();
    for (block_index, block) in tone_after_noise(tone_hz).chunks(BLOCK_SAMPLES).enumerate() {
        for event in bank.process_pcm16_block((block_index * BLOCK_SAMPLES) as u64, block) {
            if let Stage1Event::TriggerOpened { device_sample_index, .. } = event {
                openings.push(device_sample_index);
            }
        }
    }
    openings
}

fn opens_during_the_tone(openings: &[u64]) -> bool {
    let tone_start = (NOISE_LEAD_SECONDS * DEVICE_SAMPLE_RATE_HZ) as u64;
    let tone_end = ((NOISE_LEAD_SECONDS + TONE_SECONDS) * DEVICE_SAMPLE_RATE_HZ) as u64;
    openings.iter().any(|&opening| (tone_start..tone_end).contains(&opening))
}

#[test]
fn a_700_hz_tone_opens_a_window_only_with_a_low_band_category() {
    let birds_only = trigger_openings(&[ReportableSoundCategory::Birds], 700.0);
    assert!(birds_only.is_empty(), "the Birds trigger stays closed at 700 Hz: {birds_only:?}");
    let birds_and_drone = trigger_openings(&[ReportableSoundCategory::Birds, ReportableSoundCategory::Drone], 700.0);
    assert!(opens_during_the_tone(&birds_and_drone), "the low-band trigger opens at 700 Hz: {birds_and_drone:?}");
    let gunshot_only = trigger_openings(&[ReportableSoundCategory::GunshotExplosion], 700.0);
    assert!(opens_during_the_tone(&gunshot_only), "{gunshot_only:?}");
}

#[test]
fn a_3_khz_tone_opens_a_window_with_or_without_the_low_band() {
    for categories in [vec![ReportableSoundCategory::Birds], vec![ReportableSoundCategory::Birds, ReportableSoundCategory::Drone]] {
        let openings = trigger_openings(&categories, 3_000.0);
        assert!(opens_during_the_tone(&openings), "{categories:?}: {openings:?}");
    }
}

#[test]
fn one_note_in_both_bands_lists_exactly_one_onset() {
    let modes = stage1_detection_modes_for_categories(&[ReportableSoundCategory::Birds, ReportableSoundCategory::Drone]);
    for tone_hz in [2_000.0, 3_000.0] {
        for taper_seconds in MEASURED_TAPER_SECONDS {
            let mut bank = Stage1DetectorBank::for_modes(&modes, Stage1DetectorBankConfiguration::default());
            let signal = tapered_tone_after_noise(tone_hz, taper_seconds);
            for (block_index, block) in signal.chunks(BLOCK_SAMPLES).enumerate() {
                bank.process_pcm16_block((block_index * BLOCK_SAMPLES) as u64, block);
            }
            let end = signal.len() as u64;
            let per_detector: Vec<usize> = bank.detectors().iter().map(|detector| detector.onsets_in_device_range(0, end).len()).collect();
            assert_eq!(per_detector, vec![1, 1], "{tone_hz} Hz, {taper_seconds} s rise: each band marks the note");
            let onsets = bank.onsets_in_device_range(0, end);
            assert_eq!(onsets.len(), 1, "{tone_hz} Hz, {taper_seconds} s rise: {onsets:?}");
            let birds_onset = bank.detectors()[0].onsets_in_device_range(0, end)[0];
            assert_eq!(onsets[0].device_sample_index, birds_onset.device_sample_index, "timed by the Birds stamp");
        }
    }
}

#[test]
fn adding_a_mode_keeps_the_running_birds_detector() {
    let mut bank = Stage1DetectorBank::for_modes(&[Stage1DetectionMode::Birds], Stage1DetectorBankConfiguration::default());
    let signal = tone_after_noise(3_000.0);
    for (block_index, block) in signal.chunks(BLOCK_SAMPLES).enumerate() {
        bank.process_pcm16_block((block_index * BLOCK_SAMPLES) as u64, block);
    }
    let end = signal.len() as u64;
    let before = bank.detectors()[0].counters();
    bank.set_detection_modes(&[Stage1DetectionMode::Birds, Stage1DetectionMode::LowBand]);
    assert_eq!(bank.detection_modes(), vec![Stage1DetectionMode::Birds, Stage1DetectionMode::LowBand]);
    assert_eq!(bank.detectors()[0].counters(), before, "the Birds detector kept its state");
    assert_eq!(bank.onsets_in_device_range(0, end).len(), 1, "its onsets survive the change");
    assert_eq!(bank.detectors()[1].counters().frames_evaluated, 0, "the low band starts fresh");
    bank.set_detection_modes(&[Stage1DetectionMode::Birds]);
    assert_eq!(bank.detectors()[0].counters(), before);
}
