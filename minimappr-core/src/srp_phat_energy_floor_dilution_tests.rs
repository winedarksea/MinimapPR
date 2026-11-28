//! Solver energy-floor dilution on long spans (plan 2A): a short impulse in a
//! long solve window is diluted below the reference floor by the window's
//! noise; judging the loudest short block instead admits it, while a long
//! window of noise alone is still rejected.

use super::*;

const SAMPLE_RATE_HZ: u32 = 16_000;
const SOUND_SPEED_MPS: f32 = 343.2;
const TETRA_MICS_M: [[f32; 3]; 4] = [
    [0.0, 0.050, 0.0],
    [0.0433, 0.025, 0.0],
    [0.0, 0.0, 0.0],
    [0.02165, 0.025, 0.04082],
];
const NOISE_FLOOR_RMS: f32 = 2.0e-5;
/// A km-wide cross-node span.
const LONG_SPAN_SECONDS: f32 = 1.5;
const IMPULSE_SECONDS: f32 = 0.03;
/// The shot over the floor: far above any trigger bar.
const IMPULSE_DB_OVER_FLOOR: f32 = 20.0;
/// Whole-window RMS of the span: sqrt(1 + 100 x 0.03 / 1.5) = 1.73 x floor,
/// i.e. 4.8 dB, under this bar; the shot's own blocks clear it by 14 dB.
const SOLVER_FLOOR_RELATIVE_DB: f32 = 6.0;
const SHORT_BLOCK_SECONDS: f64 = 0.005;

fn noise(mut seed: u32, len: usize, rms: f32) -> Vec<f32> {
    // Uniform in [-1, 1] has RMS 1/sqrt(3).
    let unit_rms_scale = 3f32.sqrt() * rms;
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 as f32) / (i32::MAX as f32) * unit_rms_scale
        })
        .collect()
}

/// Independent floor noise on each mic, plus (optionally) a broadband shot
/// from a far point source in the middle of the span.
fn long_span_windows(with_impulse: bool) -> Vec<Vec<f32>> {
    let span_samples = (LONG_SPAN_SECONDS * SAMPLE_RATE_HZ as f32) as usize;
    let impulse_samples = (IMPULSE_SECONDS * SAMPLE_RATE_HZ as f32) as usize;
    let impulse_rms = NOISE_FLOOR_RMS * 10f32.powf(IMPULSE_DB_OVER_FLOOR / 20.0);
    let shot = noise(0x5407_0001, impulse_samples, impulse_rms);
    let source_m = [60.0_f32, 35.0, 4.0];
    let onset_sample = span_samples / 2;
    let arrival_samples: Vec<f32> = TETRA_MICS_M
        .iter()
        .map(|mic| {
            let distance_m = (0..3).map(|axis| (source_m[axis] - mic[axis]).powi(2)).sum::<f32>().sqrt();
            distance_m / SOUND_SPEED_MPS * SAMPLE_RATE_HZ as f32
        })
        .collect();
    let earliest = arrival_samples.iter().copied().fold(f32::INFINITY, f32::min);
    TETRA_MICS_M
        .iter()
        .enumerate()
        .map(|(channel, _)| {
            let mut window = noise(0x0f10_0000 + channel as u32 * 7919, span_samples, NOISE_FLOOR_RMS);
            if with_impulse {
                let delay_samples = (arrival_samples[channel] - earliest).round() as usize;
                for (index, sample) in shot.iter().enumerate() {
                    window[onset_sample + delay_samples + index] += sample;
                }
            }
            window
        })
        .collect()
}

fn floor(reference_level_short_block_seconds: Option<f64>) -> SolverReferenceChannelFloor {
    SolverReferenceChannelFloor {
        noise_floor_relative: Some(NoiseFloorRelativeReference {
            noise_floor_rms: NOISE_FLOOR_RMS,
            relative_db: SOLVER_FLOOR_RELATIVE_DB,
        }),
        reference_level_short_block_seconds,
        ..SolverReferenceChannelFloor::default()
    }
}

fn resolved_algorithm(windows: &[Vec<f32>], reference_channel_floor: SolverReferenceChannelFloor) -> String {
    estimate_tetrahedral_steering(
        windows,
        &[0, 1, 2, 3],
        &TETRA_MICS_M,
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        SrpPhatConfig { reference_channel_floor, ..SrpPhatConfig::default() },
    )
    .localization
    .resolved_algorithm
}

#[test]
fn a_short_impulse_in_a_long_span_is_diluted_below_the_whole_window_floor() {
    let windows = long_span_windows(true);
    let whole_window_rms = windows.iter().map(|window| window_rms(window)).fold(0.0, f32::max);
    let bar_rms = floor(None).minimum_reference_rms();
    assert!(whole_window_rms < bar_rms, "diluted span {whole_window_rms} vs bar {bar_rms}");
    assert_eq!(resolved_algorithm(&windows, floor(None)), "srp_phat_degraded_low_energy");
}

#[test]
fn judging_the_loudest_short_block_admits_the_impulse() {
    let windows = long_span_windows(true);
    assert_eq!(resolved_algorithm(&windows, floor(Some(SHORT_BLOCK_SECONDS))), "srp_phat");
}

#[test]
fn a_long_span_of_noise_alone_is_still_rejected_by_the_short_block_level() {
    let windows = long_span_windows(false);
    assert_eq!(
        resolved_algorithm(&windows, floor(Some(SHORT_BLOCK_SECONDS))),
        "srp_phat_degraded_low_energy"
    );
}
