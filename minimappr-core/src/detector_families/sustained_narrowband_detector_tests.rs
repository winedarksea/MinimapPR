//! Tests for `sustained_narrowband_detector`.

use super::*;

/// Deterministic white noise (xorshift64* + Box-Muller): no rand dependency.
struct GaussianNoise {
    state: u64,
}

impl GaussianNoise {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    fn uniform(&mut self) -> f64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let bits = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn sample(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        radius * (2.0 * std::f64::consts::PI * self.uniform()).cos()
    }
}

const NOISE_RMS: f64 = 1.0e-3;
const CHANNEL_COUNT: usize = 4;

/// `seconds` of 4-channel white noise; `tone` adds a vibrato tone of the
/// given RMS between `start` and `end` seconds (same on every channel).
fn scene(
    sample_rate_hz: u32,
    seconds: f64,
    tone: Option<(f64, f64, f64)>,
    seed: u64,
) -> Vec<Vec<f32>> {
    let sample_count = (seconds * f64::from(sample_rate_hz)) as usize;
    let mut noise = GaussianNoise::new(seed);
    let mut phase = 0.0_f64;
    let mut channels = vec![Vec::with_capacity(sample_count); CHANNEL_COUNT];
    for sample_index in 0..sample_count {
        let time_seconds = sample_index as f64 / f64::from(sample_rate_hz);
        let frequency_hz = 850.0 + 25.0 * (2.0 * std::f64::consts::PI * 5.0 * time_seconds).sin();
        phase += 2.0 * std::f64::consts::PI * frequency_hz / f64::from(sample_rate_hz);
        let tone_sample = match tone {
            Some((start, end, rms)) if time_seconds >= start && time_seconds < end => {
                rms * std::f64::consts::SQRT_2 * phase.sin()
            }
            _ => 0.0,
        };
        for channel in channels.iter_mut() {
            channel.push((NOISE_RMS * noise.sample() + tone_sample) as f32);
        }
    }
    channels
}

/// Feeds `channels` in 20 ms blocks and returns every event.
fn run(
    detector: &mut SustainedNarrowbandDetector,
    channels: &[Vec<f32>],
    sample_rate_hz: u32,
) -> Vec<SustainedNarrowbandEvent> {
    let block = (sample_rate_hz / 50) as usize;
    let mut events = Vec::new();
    let mut start = 0;
    while start < channels[0].len() {
        let end = (start + block).min(channels[0].len());
        let blocks: Vec<&[f32]> = channels
            .iter()
            .map(|channel| &channel[start..end])
            .collect();
        events.extend(detector.process_block(start as u64, &blocks));
        start = end;
    }
    events
}

fn closed_spans_seconds(
    events: &[SustainedNarrowbandEvent],
    sample_rate_hz: u32,
) -> Vec<(f64, f64, bool)> {
    events
        .iter()
        .filter_map(|event| match event {
            SustainedNarrowbandEvent::Closed {
                call_start_sample_index,
                call_end_sample_index,
                reached_max_open_seconds,
                ..
            } => Some((
                *call_start_sample_index as f64 / f64::from(sample_rate_hz),
                *call_end_sample_index as f64 / f64::from(sample_rate_hz),
                *reached_max_open_seconds,
            )),
            _ => None,
        })
        .collect()
}

/// RMS of a tone whose power is `in_band_snr_db` over the white noise's
/// power in 300-3000 Hz (the ladder's howl SNR band).
fn tone_rms_for_in_band_snr(sample_rate_hz: u32, in_band_snr_db: f64) -> f64 {
    let in_band_noise_power = NOISE_RMS * NOISE_RMS * 2_700.0 / (f64::from(sample_rate_hz) / 2.0);
    (in_band_noise_power * 10f64.powf(in_band_snr_db / 10.0)).sqrt()
}

#[test]
fn noise_alone_never_opens() {
    for sample_rate_hz in [16_000, 48_000] {
        let mut detector = SustainedNarrowbandDetector::new(
            SustainedNarrowbandDetectorConfiguration::default(),
            sample_rate_hz,
        )
        .unwrap();
        let events = run(
            &mut detector,
            &scene(sample_rate_hz, 30.0, None, 3),
            sample_rate_hz,
        );
        assert!(events.is_empty(), "{sample_rate_hz} Hz: {events:?}");
    }
}

#[test]
fn a_faint_sustained_tone_opens_and_closes_around_the_call() {
    for sample_rate_hz in [16_000, 44_100, 48_000] {
        let tone_rms = tone_rms_for_in_band_snr(sample_rate_hz, 3.0);
        let channels = scene(sample_rate_hz, 8.0, Some((3.0, 5.5, tone_rms)), 5);
        let mut detector = SustainedNarrowbandDetector::new(
            SustainedNarrowbandDetectorConfiguration::default(),
            sample_rate_hz,
        )
        .unwrap();
        let events = run(&mut detector, &channels, sample_rate_hz);
        assert!(
            matches!(
                events.first(),
                Some(SustainedNarrowbandEvent::Opened { .. })
            ),
            "{events:?}"
        );
        let spans = closed_spans_seconds(&events, sample_rate_hz);
        assert_eq!(spans.len(), 1, "{sample_rate_hz} Hz: {events:?}");
        let (start, end, capped) = spans[0];
        assert!(!capped);
        // The span starts at the call (within one analysis window) and ends at its end.
        assert!(
            (2.85..=3.1).contains(&start),
            "{sample_rate_hz} Hz start {start}"
        );
        assert!((5.4..=5.7).contains(&end), "{sample_rate_hz} Hz end {end}");
        if let SustainedNarrowbandEvent::Closed {
            band_low_hz,
            band_high_hz,
            ..
        } = events[1]
        {
            assert!(
                band_low_hz <= 850.0 && band_high_hz >= 850.0,
                "{band_low_hz}-{band_high_hz}"
            );
        }
    }
}

#[test]
fn broadband_clicks_do_not_open() {
    let sample_rate_hz = 16_000;
    let mut channels = scene(sample_rate_hz, 20.0, None, 9);
    // A loud 2 ms click every 100 ms from 5 s on: every band lifts together.
    let click_samples = 32;
    for click_start in (5 * sample_rate_hz as usize..channels[0].len()).step_by(1_600) {
        for channel in channels.iter_mut() {
            for sample in channel.iter_mut().skip(click_start).take(click_samples) {
                *sample += 0.05;
            }
        }
    }
    let mut detector = SustainedNarrowbandDetector::new(
        SustainedNarrowbandDetectorConfiguration::default(),
        sample_rate_hz,
    )
    .unwrap();
    let events = run(&mut detector, &channels, sample_rate_hz);
    assert!(events.is_empty(), "{events:?}");
}

#[test]
fn a_long_call_closes_at_the_cap_and_reopens_for_its_next_segment() {
    let sample_rate_hz = 16_000;
    let tone_rms = tone_rms_for_in_band_snr(sample_rate_hz, 10.0);
    let channels = scene(sample_rate_hz, 14.0, Some((2.0, 13.0, tone_rms)), 11);
    let configuration = SustainedNarrowbandDetectorConfiguration::default();
    let max_open_seconds = configuration.max_open_seconds;
    let mut detector = SustainedNarrowbandDetector::new(configuration, sample_rate_hz).unwrap();
    let spans = closed_spans_seconds(
        &run(&mut detector, &channels, sample_rate_hz),
        sample_rate_hz,
    );
    assert!(spans.len() >= 2, "{spans:?}");
    let (start, end, capped) = spans[0];
    assert!(capped);
    assert!((end - start - max_open_seconds).abs() < 0.03, "{spans:?}");
    // The next segment starts at its first evidence frame's window start.
    let analysis_window_seconds =
        detector.stage1_configuration().analysis_window_samples as f64 / f64::from(sample_rate_hz);
    assert!(spans[1].0 >= end - analysis_window_seconds, "{spans:?}");
}

#[test]
fn a_gap_restarts_the_analysis_window_and_is_counted() {
    let sample_rate_hz = 16_000;
    let channels = scene(sample_rate_hz, 2.0, None, 13);
    let mut detector = SustainedNarrowbandDetector::new(
        SustainedNarrowbandDetectorConfiguration::default(),
        sample_rate_hz,
    )
    .unwrap();
    let half = channels[0].len() / 2;
    let first: Vec<&[f32]> = channels.iter().map(|channel| &channel[..half]).collect();
    let second: Vec<&[f32]> = channels.iter().map(|channel| &channel[half..]).collect();
    detector.process_block(0, &first);
    detector.process_block(half as u64 + 1_000, &second);
    assert_eq!(detector.stream_discontinuities(), 1);
}

#[test]
fn configuration_round_trips_through_json_with_defaults_for_missing_fields() {
    let parsed: SustainedNarrowbandDetectorConfiguration =
        serde_json::from_str(r#"{"max_open_seconds": 2.5}"#).unwrap();
    assert_eq!(parsed.max_open_seconds, 2.5);
    assert_eq!(
        parsed.band_count,
        SustainedNarrowbandDetectorConfiguration::default().band_count
    );
    assert!(
        serde_json::from_str::<SustainedNarrowbandDetectorConfiguration>(r#"{"bogus": 1}"#)
            .is_err()
    );
}

#[test]
fn a_sample_rate_without_a_usable_band_is_rejected() {
    // 0.95 * 200 Hz Nyquist is below the 200 Hz lowest edge.
    assert!(SustainedNarrowbandDetector::new(
        SustainedNarrowbandDetectorConfiguration::default(),
        400
    )
    .is_err());
}
