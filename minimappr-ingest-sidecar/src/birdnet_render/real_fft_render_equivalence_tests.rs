//! The real-FFT + phasor-recurrence band-split render against the previous
//! complex-FFT, cos/sin-per-bin implementation (kept here verbatim as the
//! reference): outputs agree to f32 roundoff.

use num_complex::Complex32;
use rustfft::FftPlanner;

use super::high_band_reference::{select_steered_reference_channel, steered_render_complement_bin};
use super::*;
use crate::dsp_math::{raised_cosine_band_weight, steering_delays_s};

/// Pre-realfft implementation of `render_band_split_f32_with_high_band_source`
/// (multi-channel path only).
fn complex_fft_reference_render(
    channels: &[Vec<f32>],
    steer_position_m: [f32; 3],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
    config: BandSplitRenderConfig,
    high_band_source: ClassifierHighBandSource,
) -> Vec<f32> {
    let n_channels = channels.len().min(mic_positions_m.len());
    let n = channels[..n_channels].iter().map(Vec::len).min().unwrap();
    let alias_cutoff_hz =
        alias_cutoff_from_positions(&mic_positions_m[..n_channels], config.sound_speed_mps);
    let effective_cutoff_hz = match config.band_max_clamp_hz {
        Some(clamp) if clamp > 0.0 => alias_cutoff_hz.min(clamp),
        _ => alias_cutoff_hz,
    };
    let delays = steering_delays_s(&mic_positions_m[..n_channels], steer_position_m, config.sound_speed_mps);
    let high_band_reference_channel = match high_band_source {
        ClassifierHighBandSource::ReferenceMicrophone => Some(select_steered_reference_channel(&delays)),
        ClassifierHighBandSource::ChannelMean => None,
    };
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    let ifft = planner.plan_fft_inverse(n);
    let scale = 1.0 / n_channels as f32;
    let mut omni_spectrum = vec![Complex32::new(0.0, 0.0); n];
    let mut steered_spectrum = vec![Complex32::new(0.0, 0.0); n];
    let mut reference_spectrum = vec![Complex32::new(0.0, 0.0); n];
    let mut buffer = vec![Complex32::new(0.0, 0.0); n];
    for channel_index in 0..n_channels {
        for (dst, sample) in buffer.iter_mut().zip(channels[channel_index][..n].iter()) {
            *dst = Complex32::new(*sample, 0.0);
        }
        fft.process(&mut buffer);
        let tau = delays[channel_index];
        for (bin, value) in buffer.iter().enumerate() {
            let signed_freq_hz = signed_bin_frequency_hz(bin, n, sample_rate_hz);
            let phase = 2.0 * std::f32::consts::PI * signed_freq_hz * tau;
            let rotation = Complex32::new(phase.cos(), phase.sin());
            omni_spectrum[bin] += *value * scale;
            steered_spectrum[bin] += *value * rotation * scale;
            if high_band_reference_channel == Some(channel_index) {
                reference_spectrum[bin] = *value * rotation;
            }
        }
    }
    let high_width_hz = config
        .high_crossover_width_min_hz
        .max(config.high_crossover_width_fraction * effective_cutoff_hz);
    let mut blended = vec![Complex32::new(0.0, 0.0); n];
    for bin in 0..n {
        let freq_hz = signed_bin_frequency_hz(bin, n, sample_rate_hz).abs();
        let w = raised_cosine_band_weight(
            freq_hz,
            config.highpass_hz,
            config.low_crossover_width_hz,
            effective_cutoff_hz,
            high_width_hz,
        );
        let complement = match high_band_reference_channel {
            Some(_) => steered_render_complement_bin(
                omni_spectrum[bin],
                reference_spectrum[bin],
                freq_hz,
                config.highpass_hz,
                config.low_crossover_width_hz,
            ),
            None => omni_spectrum[bin],
        };
        blended[bin] = steered_spectrum[bin] * w + complement * (1.0 - w);
    }
    ifft.process(&mut blended);
    let inv_n = 1.0 / n as f32;
    blended.iter().map(|v| v.re * inv_n).collect()
}

const SIRITH: [[f32; 3]; 4] = [
    [0.0, 0.050, 0.0],
    [0.0433, 0.025, 0.0],
    [0.0, 0.0, 0.0],
    [0.02165, 0.025, 0.04082],
];

fn noise_channels(channel_count: usize, n: usize, seed: u32) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..channel_count)
        .map(|_| {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.4
                })
                .collect()
        })
        .collect()
}

fn max_abs_difference(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter().zip(right).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
fn real_fft_render_matches_complex_fft_reference_to_f32_roundoff() {
    // Even and odd lengths (the odd one has no Nyquist bin), a 3 s window at
    // 48 kHz (long enough for the phasor re-seeding to matter), both
    // high-band sources and a clamped band.
    let cases: [(usize, u32, [f32; 3], ClassifierHighBandSource, Option<f32>); 5] = [
        (4096, 44_100, [10.0, 0.0, 1.0], ClassifierHighBandSource::ChannelMean, None),
        (4095, 16_000, [-2.0, 3.0, 0.5], ClassifierHighBandSource::ReferenceMicrophone, None),
        (144_000, 48_000, [3.0, 1.0, 0.5], ClassifierHighBandSource::ReferenceMicrophone, None),
        (48_001, 48_000, [0.2, -0.1, 0.05], ClassifierHighBandSource::ChannelMean, Some(2_000.0)),
        (1_000, 24_000, [1_000.0, 50.0, 2.0], ClassifierHighBandSource::ReferenceMicrophone, None),
    ];
    for (index, (n, sample_rate_hz, steer, source, clamp)) in cases.into_iter().enumerate() {
        let channels = noise_channels(4, n, 7 + index as u32);
        let config = BandSplitRenderConfig { band_max_clamp_hz: clamp, ..Default::default() };
        let expected =
            complex_fft_reference_render(&channels, steer, &SIRITH, sample_rate_hz, config, source);
        let actual = render_band_split_f32_with_high_band_source(
            &channels, steer, &SIRITH, sample_rate_hz, config, source,
        )
        .samples;
        let peak = expected.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let difference = max_abs_difference(&expected, &actual);
        println!("case {index} (n={n}): max |diff| {difference:e}, peak {peak}");
        // f32 FFT roundoff grows ~log2(n)·eps; the reference's own f32 phase
        // (2π·f·τ rounded) contributes eps·|phase|. 1e-5 of peak is far
        // inside 16-bit PCM quantisation (3e-5 of full scale).
        assert!(
            difference <= 1e-5 * peak.max(1.0),
            "case {index} (n={n}): max |diff| {difference} vs peak {peak}"
        );
    }
}

/// `cargo test -p minimappr-ingest-sidecar --release -- --ignored --nocapture
/// birdnet_render_timing` prints old vs new per-render cost.
#[test]
#[ignore]
fn birdnet_render_timing() {
    let n = 144_000;
    let channels = noise_channels(4, n, 3);
    let config = BandSplitRenderConfig::default();
    let source = ClassifierHighBandSource::ReferenceMicrophone;
    let steer = [3.0, 1.0, 0.5];
    let repeats = 20;
    let time = |render: &dyn Fn() -> Vec<f32>| {
        render();
        let start = std::time::Instant::now();
        for _ in 0..repeats {
            std::hint::black_box(render());
        }
        start.elapsed().as_secs_f64() * 1e3 / repeats as f64
    };
    let old_ms = time(&|| complex_fft_reference_render(&channels, steer, &SIRITH, 48_000, config, source));
    let new_ms = time(&|| {
        render_band_split_f32_with_high_band_source(&channels, steer, &SIRITH, 48_000, config, source).samples
    });
    println!("band-split render 4ch x 3 s @ 48 kHz: complex FFT {old_ms:.3} ms -> real FFT {new_ms:.3} ms");
    // What `render_unsteered_band_split_f32` paid per call before its planner
    // was cached: a fresh planner planning a forward and an inverse of n.
    let planning_ms = time(&|| {
        let mut planner = FftPlanner::<f32>::new();
        std::hint::black_box((planner.plan_fft_forward(n), planner.plan_fft_inverse(n)));
        Vec::new()
    });
    let unsteered_ms = time(&|| {
        high_band_reference::render_unsteered_band_split_f32(
            &channels, &SIRITH, 48_000, Default::default(),
        )
        .samples
    });
    println!("unsteered render (cached plans) {unsteered_ms:.3} ms; per-call planning it no longer pays {planning_ms:.3} ms");
}
