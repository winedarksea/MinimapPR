//! False triggers of the live broadband trigger on hours of independent noise
//! per microphone, the sidecar half of the trigger noise gate (Python half:
//! `minimappr/sim/trigger_noise_replay.py`, same backgrounds). A report, not a
//! unit test:
//!
//! `NOISE_REPLAY_HOURS=4 cargo test --release -p minimappr-ingest-sidecar
//!  noise_replay_report -- --ignored --nocapture`
//!
//! `NOISE_REPLAY_SEGMENT_MS=20,112` picks segment lengths; `NOISE_REPLAY_CHANNELS=2`
//! reports a two-microphone node, which is not checked; `NOISE_REPLAY_DEAD=1`
//! silences that many of the node's microphones; `NOISE_REPLAY_EDGE_M=6` spaces
//! them that far apart.

use super::super::dsp_localization_trigger::{
    window_rms, LocalizationTriggerEvidence, OpenedLocalizationTrigger, TriggerFrame,
};
use super::*;
use crate::{
    derived_cache::{DerivedCache, DerivedCacheConfig},
    dsp_detection_funnel_counters::TriggerRejectionReason,
    dsp_worker::solve_layout_test_fixture::tetra_nodes_layout,
    manifests::ManifestStore,
};
use minimappr_core::sirith_array_geometry::SIRITH_MIC_POSITIONS_M;

const NODE: &str = "node-a";
const SAMPLE_RATE_HZ: u32 = 48_000;
const MAX_CHANNEL_COUNT: usize = 4;
const STREAM: &str = "noise-replay";
/// `trigger_rms`, which the server forwards as the sidecar's absolute gate.
const ABSOLUTE_RMS_GATE: f32 = 0.001;
const PCM16_FULL_SCALE: f64 = 32_768.0;
const WINDOW_SAMPLES: usize = 3_840;
const SIRITH_TETRA_EDGE_M: f64 = 0.05;

#[derive(Clone, Copy)]
struct NodeMicrophones {
    count: usize,
    dead_count: usize,
    /// Between microphones; `None`: the fixture's 15 cm line.
    edge_m: Option<f64>,
}

/// The backgrounds of `minimappr/sim/synthetic_noise_backgrounds.py`.
#[derive(Clone, Copy, Debug)]
struct Background {
    name: &'static str,
    noise_rms: f64,
    raindrops_per_second: f64,
}

const RAINDROP_MEDIAN_AMPLITUDE: f64 = 3.5e-4;
const RAINDROP_LOG_SIGMA: f64 = 0.6;
const RAINDROP_DECAY_SECONDS: f64 = 0.0015;
const BACKGROUNDS: [Background; 3] = [
    Background { name: "quiet", noise_rms: 2.5e-5, raindrops_per_second: 0.0 },
    Background { name: "white", noise_rms: 1.0e-3, raindrops_per_second: 0.0 },
    Background { name: "rain", noise_rms: 1.0e-4, raindrops_per_second: 150.0 },
];

struct NoiseSource {
    state: u64,
    drop_envelope: [f64; MAX_CHANNEL_COUNT],
}

impl NoiseSource {
    fn uniform(&mut self) -> f64 {
        // SplitMix64.
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((mixed ^ (mixed >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }

    fn frame(&mut self, background: Background, channel_count: usize, sample_count: usize) -> Vec<Vec<f32>> {
        let rate = f64::from(SAMPLE_RATE_HZ);
        let decay = (-1.0 / (RAINDROP_DECAY_SECONDS * rate)).exp();
        let drop_probability = background.raindrops_per_second / rate;
        (0..channel_count)
            .map(|channel| {
                (0..sample_count)
                    .map(|_| {
                        let mut sample = background.noise_rms * self.normal();
                        if drop_probability > 0.0 {
                            self.drop_envelope[channel] *= decay;
                            if self.uniform() < drop_probability {
                                self.drop_envelope[channel] +=
                                    RAINDROP_MEDIAN_AMPLITUDE * (RAINDROP_LOG_SIGMA * self.normal()).exp();
                            }
                            sample += self.drop_envelope[channel] * self.normal();
                        }
                        ((sample * PCM16_FULL_SCALE).round() / PCM16_FULL_SCALE) as f32
                    })
                    .collect()
            })
            .collect()
    }
}

#[derive(Default)]
struct ReplayCounts {
    triggers: usize,
    judged: usize,
    highest_scores: [f64; 3],
    closest_score_to_threshold: f64,
}

async fn replay(background: Background, microphones: NodeMicrophones, segment_samples: usize, hours: f64, seed: u64, same_sound_trigger: bool) -> ReplayCounts {
    let channel_count = microphones.count;
    let mut config = DspWorkerConfig {
        localization_rms_gate: ABSOLUTE_RMS_GATE,
        ..DspWorkerConfig::default()
    };
    config.localization_solve.localization_trigger_noise_floor_relative_enabled = true;
    config.localization_solve.localization_trigger_median_channel_level_enabled = same_sound_trigger;
    config.localization_solve.localization_trigger_cross_channel_similarity_enabled = same_sound_trigger;
    let storage = tempfile::tempdir().unwrap();
    let cache_config = DerivedCacheConfig { budget_bytes: 16_777_216, admission_reserve_bytes: 0 };
    let mut worker = DspWorker::new(
        ManifestStore::new(storage.path()),
        DerivedCache::new(storage.path(), cache_config),
        config,
        Arc::new(RwLock::new(Default::default())),
    );
    let mut layout = tetra_nodes_layout(&[(NODE, [0.0, 0.0, 1.5])]);
    layout.sensors.truncate(channel_count);
    if let Some(edge_m) = microphones.edge_m {
        for (sensor, position) in layout.sensors.iter_mut().zip(SIRITH_MIC_POSITIONS_M) {
            sensor.position_m = position.map(|axis| f64::from(axis) / SIRITH_TETRA_EDGE_M * edge_m);
        }
    }
    let mut noise = NoiseSource { state: seed, drop_envelope: [0.0; MAX_CHANNEL_COUNT] };
    let mut windows = vec![vec![0.0_f32; WINDOW_SAMPLES]; channel_count];
    let mut counts = ReplayCounts::default();
    let segment_ns = segment_samples as u128 * 1_000_000_000 / u128::from(SAMPLE_RATE_HZ);
    let segments = (hours * 3_600.0 * f64::from(SAMPLE_RATE_HZ) / segment_samples as f64) as u128;
    for index in 0..segments {
        let audio_ns = (index + 1) * segment_ns;
        let mut frame = noise.frame(background, channel_count, segment_samples);
        frame[..microphones.dead_count].iter_mut().for_each(|channel| channel.fill(0.0));
        let node_frame = worker.localization_trigger.observe_node_frame(NODE, &frame, SAMPLE_RATE_HZ, array_crossing_seconds(&layout));
        worker.localization_trigger.observe_node_audio(&frame, SAMPLE_RATE_HZ, &layout, audio_ns as i128);
        for (window, channel) in windows.iter_mut().zip(&frame) {
            window.extend_from_slice(channel);
            window.drain(..window.len() - WINDOW_SAMPLES);
        }
        let evidence = LocalizationTriggerEvidence {
            windows: &windows,
            frame: TriggerFrame { audio_end_ns: audio_ns, node_frame, ..TriggerFrame::default() },
            layout: &layout,
            sound_speed_mps: 343.0,
        };
        let opening: Result<OpenedLocalizationTrigger, TriggerRejectionReason> =
            worker.localization_trigger_opening(STREAM, evidence);
        let decision = worker.localization_trigger.same_sound_gate.as_mut().and_then(|gate| gate.last_decision.take());
        if let Some(decision) = decision {
            counts.judged += 1;
            for ((highest, score), threshold) in
                counts.highest_scores.iter_mut().zip(decision.band_scores).zip(decision.band_thresholds)
            {
                let score = score.unwrap_or(-1.0);
                *highest = highest.max(score);
                counts.closest_score_to_threshold = counts.closest_score_to_threshold.max(score / threshold);
            }
        }
        if let Ok(opened) = opening {
            counts.triggers += 1;
            worker.commit_localization_trigger(STREAM, opened.frame.audio_end_ns, NODE);
        }
    }
    // The white background is meant to hold the absolute gate open.
    assert!(background.name != "white" || windows.iter().any(|window| window_rms(window) >= 0.9 * ABSOLUTE_RMS_GATE));
    counts
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "hours of simulated noise; the sidecar half of the trigger noise gate"]
async fn noise_replay_report() {
    let hours: f64 = std::env::var("NOISE_REPLAY_HOURS").ok().and_then(|text| text.parse().ok()).unwrap_or(4.0);
    let dead_count: usize = std::env::var("NOISE_REPLAY_DEAD").ok().and_then(|text| text.parse().ok()).unwrap_or(0);
    let edge_m: Option<f64> = std::env::var("NOISE_REPLAY_EDGE_M").ok().and_then(|text| text.parse().ok());
    let shares = 8_u64;
    let channel_count: usize =
        std::env::var("NOISE_REPLAY_CHANNELS").ok().and_then(|text| text.parse().ok()).unwrap_or(MAX_CHANNEL_COUNT);
    // One 20 ms firmware frame, the usual 80 ms upload segment, a 112 ms one, and backlogs.
    let segment_ms: Vec<usize> = std::env::var("NOISE_REPLAY_SEGMENT_MS")
        .map(|text| text.split(',').filter_map(|part| part.parse().ok()).collect())
        .unwrap_or_else(|_| vec![20, 80, 112, 320, 1_000]);
    for segment_samples in segment_ms.into_iter().map(|ms| ms * SAMPLE_RATE_HZ as usize / 1_000) {
        for background in BACKGROUNDS {
            // false: the relative trigger as it was, on the strongest channel and with no check.
            for same_sound_trigger in [false, true] {
                let replays: Vec<_> = (0..shares)
                    .map(|share| {
                        tokio::spawn(replay(background, NodeMicrophones { count: channel_count, dead_count, edge_m }, segment_samples, hours / shares as f64, 77 + share, same_sound_trigger))
                    })
                    .collect();
                let mut total = ReplayCounts::default();
                for handle in replays {
                    let counts = handle.await.expect("replay");
                    total.triggers += counts.triggers;
                    total.judged += counts.judged;
                    total.closest_score_to_threshold = total.closest_score_to_threshold.max(counts.closest_score_to_threshold);
                    for (highest, score) in total.highest_scores.iter_mut().zip(counts.highest_scores) {
                        *highest = highest.max(score);
                    }
                }
                println!(
                    "{} channels={channel_count} dead={dead_count} edge_m={edge_m:?} segment={segment_samples} same_sound_check={same_sound_trigger} hours={hours} triggers={} judged={} highest_scores={:.3?} highest_score_over_threshold={:.3}",
                    background.name, total.triggers, total.judged, total.highest_scores, total.closest_score_to_threshold
                );
                if same_sound_trigger && channel_count >= MINIMUM_COMPARED_CHANNELS {
                    assert_eq!(total.triggers, 0, "{} noise opened a trigger", background.name);
                }
            }
        }
    }
}
