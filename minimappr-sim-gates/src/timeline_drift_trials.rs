//! Cross-node lag error under per-node crystal drift, fitted-rate timeline
//! off vs on (use-case plan 4F gate prep; 4K runs it as the flip bar).
//!
//! Two GPS-disciplined nodes hear the same chirps. `minimappr-sim` renders
//! each node's audio on its own crystal (one drifting by `drift_ppm`), and
//! every 32 ms frame is stamped with the true time of its first sample
//! (`ClockTruth::disciplined_packet_timestamp_ns`) plus deterministic jitter,
//! as GPS firmware stamps them. Frames go into core `SensorStreamBuffer`s
//! driven by the same per-frame order the sidecar's node tracker uses (step
//! re-anchor, residual window, rate fit, drift slew:
//! `dsp_node_timeline_rate.rs`), composed here from the core pieces because
//! the tracker itself lives in the sidecar binary. Each chirp's cross-node lag
//! is then measured with core GCC-PHAT on windows read back at packet time
//! and compared with the true TDOA.

use std::collections::VecDeque;
use std::f64::consts::TAU;
use std::sync::Arc;

use minimappr_core::gcc_phat::gcc_phat;
use minimappr_core::sensor_stream_buffer::SensorStreamBuffer;
use minimappr_core::timeline_discipline::{TimelineDiscipline, TimelineDisciplinePolicy};
use minimappr_core::timeline_rate_fit::{TimelineRateFitOutcome, TimelineRateFitPolicy, TimelineRateFitter};
use minimappr_core::timestamp_step_detector::{FrameTimelinePoint, TimestampStepDetector, TimingDiscontinuity};
use minimappr_sim::physics::geometry::{distance, Trajectory};
use minimappr_sim::render::render_world;
use minimappr_sim::scenario::devices::{ClockConfig, DeviceConfig, DeviceKind, LimiterConfig, MicResponseConfig};
use minimappr_sim::scenario::Scenario;
use minimappr_sim::world::{plan_world, BirdCallRecord, EmissionRecord, PlannedEmission, WorldPlan};

/// Scene and timing knobs of one run.
#[derive(Clone, Debug, PartialEq)]
pub struct TimelineDriftScene {
    pub sample_rate_hz: u32,
    pub duration_s: f64,
    pub frame_samples: usize,
    pub node_positions_m: [[f64; 3]; 2],
    pub node_drift_ppm: [f64; 2],
    pub source_position_m: [f64; 3],
    pub first_chirp_s: f64,
    pub chirp_interval_s: f64,
    pub chirp_duration_s: f64,
    pub chirp_band_hz: [f64; 2],
    /// Uniform packet-stamp jitter amplitude (firmware IRQ latency).
    pub packet_jitter_ns: i128,
    /// Chirps before this are not scored (the fit needs its span first).
    pub score_after_s: f64,
    pub buffer_seconds: f64,
    pub correlation_window_s: f64,
}

impl Default for TimelineDriftScene {
    fn default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            duration_s: 600.0,
            frame_samples: 512,
            node_positions_m: [[0.0, 0.0, 1.5], [30.0, 0.0, 1.5]],
            node_drift_ppm: [0.0, 20.0],
            source_position_m: [10.0, 20.0, 1.5],
            first_chirp_s: 2.0,
            chirp_interval_s: 5.0,
            chirp_duration_s: 0.04,
            chirp_band_hz: [300.0, 4_000.0],
            packet_jitter_ns: 500_000,
            score_after_s: 60.0,
            buffer_seconds: 20.0,
            correlation_window_s: 0.5,
        }
    }
}

/// The server timeline settings under test (defaults = shipped Settings).
#[derive(Clone, Copy, Debug)]
pub struct TimelineControlSettings {
    pub discipline: TimelineDisciplinePolicy,
    pub residual_window_frames: usize,
    pub rate_fit: Option<TimelineRateFitPolicy>,
}

impl TimelineControlSettings {
    pub fn shipped(rate_fit_enabled: bool) -> Self {
        const STEP_THRESHOLD_SECONDS: f64 = 0.002;
        const STEP_CONFIRM_FRAMES: usize = 3;
        const DRIFT_SLEW_FRACTION: f64 = 0.5;
        const HARD_LIMIT_SECONDS: f64 = 0.010;
        Self {
            discipline: TimelineDisciplinePolicy::from_seconds(
                true,
                STEP_THRESHOLD_SECONDS,
                STEP_CONFIRM_FRAMES,
                DRIFT_SLEW_FRACTION,
                HARD_LIMIT_SECONDS,
            ),
            residual_window_frames: 16,
            rate_fit: rate_fit_enabled.then(TimelineRateFitPolicy::default),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LagErrorSummary {
    pub scored_chirps: usize,
    pub rms_error_s: f64,
    pub max_abs_error_s: f64,
    pub mean_error_s: f64,
    pub drift_slews: u32,
    pub rate_fits: u32,
    /// Fitted rate offset of each node at the end (0 without a fit).
    pub final_rate_offset_ppb: [i64; 2],
}

/// One node's buffer and the controller the sidecar tracker would run on it.
struct DisciplinedBuffer {
    buffer: SensorStreamBuffer,
    detector: TimestampStepDetector,
    discipline: TimelineDiscipline,
    recent_residuals_ns: VecDeque<i128>,
    residual_window_frames: usize,
    rate_fitter: Option<TimelineRateFitter>,
    drift_slews: u32,
    rate_fits: u32,
}

impl DisciplinedBuffer {
    fn new(scene: &TimelineDriftScene, settings: &TimelineControlSettings) -> Self {
        Self {
            buffer: SensorStreamBuffer::new(scene.sample_rate_hz, scene.buffer_seconds),
            detector: TimestampStepDetector::new(settings.discipline.step_threshold_ns as f64 / 1e9),
            discipline: TimelineDiscipline::new(settings.discipline),
            recent_residuals_ns: VecDeque::new(),
            residual_window_frames: settings.residual_window_frames.max(1),
            rate_fitter: settings
                .rate_fit
                .map(|policy| TimelineRateFitter::new(policy, scene.sample_rate_hz)),
            drift_slews: 0,
            rate_fits: 0,
        }
    }

    fn shift_residuals(&mut self, origin_shift_ns: i128) {
        for residual_ns in &mut self.recent_residuals_ns {
            *residual_ns -= origin_shift_ns;
        }
    }

    /// Median by magnitude (sign kept), as `residual_at_percentile(.., 50)`.
    fn windowed_residual_ns(&self) -> Option<i128> {
        let mut by_magnitude: Vec<i128> = self.recent_residuals_ns.iter().copied().collect();
        by_magnitude.sort_by_key(|residual_ns| residual_ns.abs());
        let rank = ((by_magnitude.len() as f64 - 1.0) * 0.5).round() as usize;
        by_magnitude.get(rank).copied()
    }

    fn append_frame(&mut self, start_sample_index: i64, packet_timestamp_ns: i128, samples: &[f32]) {
        self.buffer
            .append(
                packet_timestamp_ns,
                samples,
                Some(start_sample_index),
                Some(start_sample_index + samples.len() as i64),
            )
            .expect("contiguous frames append");
        let point = FrameTimelinePoint {
            start_sample_index,
            packet_timestamp_ns,
            boot_session: Some(1),
        };
        let sample_rate_hz = self.buffer.sample_rate_hz_value();
        let detected_step_ns = match self.detector.observe(point, sample_rate_hz) {
            Some(TimingDiscontinuity::TimestampStep { step_ns }) => Some(step_ns),
            _ => None,
        };
        let timeline = self.buffer.timeline_mapping().expect("anchored");
        if let Some(correction) = self.discipline.observe_frame(timeline.residual_ns(&point), detected_step_ns) {
            self.buffer.shift_timeline_origin(correction.origin_shift_ns);
            self.recent_residuals_ns.clear();
            if let Some(fitter) = self.rate_fitter.as_mut() {
                fitter.reset();
            }
        }
        if self.recent_residuals_ns.len() == self.residual_window_frames {
            self.recent_residuals_ns.pop_front();
        }
        let timeline = self.buffer.timeline_mapping().expect("anchored");
        self.recent_residuals_ns.push_back(timeline.residual_ns(&point));
        if let Some(TimelineRateFitOutcome::Fitted(fitted)) = self
            .rate_fitter
            .as_mut()
            .and_then(|fitter| fitter.observe_frame(start_sample_index, packet_timestamp_ns))
        {
            self.shift_residuals(
                fitted.time_at_sample_index_ns(start_sample_index) - timeline.time_at_sample_index_ns(start_sample_index),
            );
            self.buffer.apply_timeline_mapping(fitted);
            self.rate_fits += 1;
        }
        if let Some(correction) = self.discipline.drift_slew(self.windowed_residual_ns()) {
            self.buffer.shift_timeline_origin(correction.origin_shift_ns);
            self.shift_residuals(correction.origin_shift_ns);
            self.drift_slews += 1;
        }
    }
}

fn ideal_node(device_id: &str, position_m: [f64; 3], drift_ppm: f64) -> DeviceConfig {
    DeviceConfig {
        device_id: device_id.into(),
        kind: DeviceKind::Phone,
        position_m,
        trajectory: None,
        clock: Some(ClockConfig::Fixed { offset_s: 0.0, drift_ppm }),
        mic_response: Some(MicResponseConfig {
            highpass_hz: None,
            lowpass_hz: None,
            self_noise_db_spl: -200.0,
            ..MicResponseConfig::default()
        }),
        second_mic: None,
        speaker: Default::default(),
        limiter: Some(LimiterConfig { enabled: false, ..LimiterConfig::default() }),
    }
}

/// Hann-windowed linear chirp (Pa at 1 m): broadband, one sharp GCC peak.
fn chirp_waveform(scene: &TimelineDriftScene) -> Vec<f32> {
    let sample_rate_hz = f64::from(scene.sample_rate_hz);
    let length = (scene.chirp_duration_s * sample_rate_hz).round() as usize;
    let [start_hz, end_hz] = scene.chirp_band_hz;
    let sweep_rate = (end_hz - start_hz) / scene.chirp_duration_s;
    (0..length)
        .map(|index| {
            let t = index as f64 / sample_rate_hz;
            let window = 0.5 - 0.5 * (TAU * index as f64 / (length - 1) as f64).cos();
            (window * (TAU * (start_hz * t + 0.5 * sweep_rate * t * t)).sin()) as f32
        })
        .collect()
}

fn planned_world(scene: &TimelineDriftScene) -> WorldPlan {
    let mut scenario = Scenario {
        duration_s: scene.duration_s,
        sample_rate_hz: scene.sample_rate_hz,
        devices: vec![
            ideal_node("node-a", scene.node_positions_m[0], scene.node_drift_ppm[0]),
            ideal_node("node-b", scene.node_positions_m[1], scene.node_drift_ppm[1]),
        ],
        ..Scenario::default()
    };
    scenario.ambient_noise.enabled = false;
    scenario.ground.enabled = false;
    scenario.environment.absorption_enabled = false;
    let mut plan = plan_world(&scenario).expect("valid drift scene");
    let waveform = Arc::new(chirp_waveform(scene));
    let mut start_time_s = scene.first_chirp_s;
    while start_time_s + 2.0 * scene.correlation_window_s < scene.duration_s {
        let index = plan.emissions.len();
        plan.emissions.push(PlannedEmission {
            emission_id: format!("drift-chirp-{index}"),
            samples_pa_at_1m: Arc::clone(&waveform),
            start_time_s,
            trajectory: Trajectory::stationary(scene.source_position_m),
            emitting_device_index: None,
            record: EmissionRecord::BirdCall(BirdCallRecord {
                event_id: format!("drift-chirp-{index}"),
                individual_id: "drift-chirp".into(),
                species: vec!["chirp".into()],
                label: "chirp".into(),
                label_category: "test".into(),
                generator_kind: "linear_chirp".into(),
                level_db_spl_at_1m: 94.0,
                origin: "timeline_drift_trials",
            }),
        });
        start_time_s += scene.chirp_interval_s;
    }
    plan
}

/// Deterministic jitter in `[-amplitude, amplitude]` ns per (node, frame).
fn packet_jitter_ns(node: usize, frame: u64, amplitude_ns: i128) -> i128 {
    let hashed = (frame ^ ((node as u64) << 40))
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let unit = (hashed >> 11) as f64 / (1_u64 << 53) as f64;
    ((unit * 2.0 - 1.0) * amplitude_ns as f64).round() as i128
}

/// Rendered once, scored under any number of timeline settings.
pub struct RenderedDriftScene {
    scene: TimelineDriftScene,
    plan: WorldPlan,
    audio: [Vec<f32>; 2],
}

impl RenderedDriftScene {
    pub fn render(scene: TimelineDriftScene) -> Self {
        let plan = planned_world(&scene);
        let mut rendered = render_world(&plan).into_iter();
        let audio = [
            rendered.next().expect("node a").channels.swap_remove(0),
            rendered.next().expect("node b").channels.swap_remove(0),
        ];
        Self { scene, plan, audio }
    }

    pub fn score(&self, settings: TimelineControlSettings) -> LagErrorSummary {
        let scene = &self.scene;
        let session_start_ns = i128::from(Scenario::default().site.start_time_ns);
        let nominal_rate = f64::from(scene.sample_rate_hz);
        let speed_of_sound = self.plan.speed_of_sound_mps;
        let chirp_center_s = scene.chirp_duration_s / 2.0;
        let ranges_m = scene.node_positions_m.map(|node| distance(node, scene.source_position_m));
        let true_tdoa_s = (ranges_m[1] - ranges_m[0]) / speed_of_sound;
        let max_lag_samples = ((distance(scene.node_positions_m[0], scene.node_positions_m[1]) / speed_of_sound
            + 0.02)
            * nominal_rate)
            .ceil() as usize;
        let mut nodes = [DisciplinedBuffer::new(scene, &settings), DisciplinedBuffer::new(scene, &settings)];
        let mut pending: VecDeque<f64> = self.plan.emissions.iter().map(|emission| emission.start_time_s).collect();
        let mut errors_s = Vec::new();
        let frame_count = self.audio[0].len().min(self.audio[1].len()) / scene.frame_samples;
        for frame in 0..frame_count {
            let start = frame * scene.frame_samples;
            for (node_index, node) in nodes.iter_mut().enumerate() {
                let clock = self.plan.devices[node_index].clock;
                let packet_timestamp_ns = clock.disciplined_packet_timestamp_ns(start as u64, nominal_rate, 0)
                    + session_start_ns
                    + packet_jitter_ns(node_index, frame as u64, scene.packet_jitter_ns);
                node.append_frame(
                    start as i64,
                    packet_timestamp_ns,
                    &self.audio[node_index][start..start + scene.frame_samples],
                );
            }
            // Score each chirp once both buffers hold its whole window.
            let frame_end_true_s = (start + scene.frame_samples) as f64 / nominal_rate;
            while let Some(&emission_start_s) = pending.front() {
                let center_true_s = emission_start_s + chirp_center_s + (ranges_m[0] + ranges_m[1]) / (2.0 * speed_of_sound);
                if center_true_s + scene.correlation_window_s > frame_end_true_s {
                    break;
                }
                pending.pop_front();
                if emission_start_s < scene.score_after_s {
                    continue;
                }
                let center_ns = session_start_ns + (center_true_s * 1e9).round() as i128;
                let windows: Vec<Vec<f32>> = nodes
                    .iter()
                    .filter_map(|node| node.buffer.window_centered_at(center_ns, scene.correlation_window_s))
                    .collect();
                let [window_a, window_b] = windows.as_slice() else {
                    continue;
                };
                let result = gcc_phat(window_a, window_b, scene.sample_rate_hz, max_lag_samples);
                // "positive = ch2 leads ch1": B leading A is a negative t_B - t_A.
                errors_s.push(-f64::from(result.lag_seconds) - true_tdoa_s);
            }
        }
        let scored_chirps = errors_s.len();
        let count = scored_chirps.max(1) as f64;
        LagErrorSummary {
            scored_chirps,
            rms_error_s: (errors_s.iter().map(|error| error * error).sum::<f64>() / count).sqrt(),
            max_abs_error_s: errors_s.iter().fold(0.0_f64, |max, error| max.max(error.abs())),
            mean_error_s: errors_s.iter().sum::<f64>() / count,
            drift_slews: nodes.iter().map(|node| node.drift_slews).sum(),
            rate_fits: nodes.iter().map(|node| node.rate_fits).sum(),
            final_rate_offset_ppb: [
                nodes[0].buffer.timeline_rate_offset_ppb(),
                nodes[1].buffer.timeline_rate_offset_ppb(),
            ],
        }
    }
}
