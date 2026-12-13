//! Phone motion on the node side: the Still / Walking / Handling verdict
//! the node puts in its heartbeats, and the ring of sensor frames on the
//! audio timeline each clip carries (`walked_at_call` on the host).
//!
//! Shared by the phone (`minimappr-ffi::mesh_device_motion`, fed from the
//! Android sensors) and the simulator (fed synthetic sensors), so both
//! produce the verdict and the clip frames the same way.

use std::collections::VecDeque;

use crate::mesh::config::ClipFetchConfig;
use crate::protocol::detection_messages::SensorFrameSample;
use crate::protocol::wire_codes::MotionState;

/// Still / Walking / Handling from a few seconds of motion evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct MotionClassifierConfig {
    /// Evidence older than this (before the newest report) is dropped.
    pub classification_window_ns: i64,
    /// Fewer acceleration frames than this: handling cannot be judged, so
    /// only steps decide (Walking, else Still).
    pub minimum_frames_for_handling_verdict: usize,
    /// Walking cadence is ~1.7–2 steps/s; a few steps in the window tolerate
    /// missed detections and read Still ~2 s after the phone stops.
    pub walking_minimum_steps_in_window: usize,
    /// RMS linear acceleration above which a phone without steps is being
    /// handled. The host's walked-at-call threshold, so a phone reported as
    /// handled is also treated as moved in its clips.
    pub handling_minimum_rms_linear_acceleration_m_per_s2: f32,
}

impl Default for MotionClassifierConfig {
    fn default() -> Self {
        Self {
            classification_window_ns: 4_000_000_000,
            minimum_frames_for_handling_verdict: 4,
            walking_minimum_steps_in_window: 3,
            handling_minimum_rms_linear_acceleration_m_per_s2: ClipFetchConfig::default().walking_linear_acceleration_threshold_m_per_s2,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeviceMotionConfig {
    /// Sensor frames kept for clips: the shell sends ~4 frames/s, so 512
    /// covers the longest rolling audio buffer (120 s).
    pub sensor_frame_ring_length: usize,
    /// A clip whose end is newer than the newest frame (frames reach the
    /// device a batch later than audio) holds the newest frame forward over
    /// at most this many device samples (1 s at 48 kHz, above the shell's
    /// batch period); past that the tail stays uncovered.
    pub maximum_held_clip_tail_device_samples: u64,
    /// No motion report for this long (the shell sends one per batch): the
    /// verdict is withdrawn to Unknown rather than kept forever.
    pub report_staleness_ns: i64,
    pub classifier: MotionClassifierConfig,
}

impl Default for DeviceMotionConfig {
    fn default() -> Self {
        Self {
            sensor_frame_ring_length: 512,
            maximum_held_clip_tail_device_samples: 48_000,
            report_staleness_ns: 5_000_000_000,
            classifier: MotionClassifierConfig::default(),
        }
    }
}

/// Pure verdict over one window. Steps win: a pocketed walker and a
/// hand-held walker both step; only handling moves the phone hard without
/// steps. Without enough acceleration frames (no linear-acceleration
/// sensor) handling cannot be seen, and no steps reads Still.
pub fn classify_motion(linear_acceleration_magnitudes_m_per_s2: &[f32], steps_in_window: usize, config: &MotionClassifierConfig) -> MotionState {
    if steps_in_window >= config.walking_minimum_steps_in_window {
        return MotionState::Walking;
    }
    if linear_acceleration_magnitudes_m_per_s2.len() < config.minimum_frames_for_handling_verdict {
        return MotionState::Still;
    }
    let mean_square = linear_acceleration_magnitudes_m_per_s2.iter().map(|magnitude| magnitude * magnitude).sum::<f32>()
        / linear_acceleration_magnitudes_m_per_s2.len() as f32;
    if mean_square.sqrt() >= config.handling_minimum_rms_linear_acceleration_m_per_s2 {
        MotionState::Handling
    } else {
        MotionState::Still
    }
}

/// Sliding window of motion evidence on one monotonic clock.
#[derive(Debug, Default)]
pub struct MotionClassifier {
    config: MotionClassifierConfig,
    acceleration_magnitudes: VecDeque<(i64, f32)>,
    step_times_ns: VecDeque<i64>,
}

impl MotionClassifier {
    pub fn new(config: MotionClassifierConfig) -> Self {
        Self { config, ..Self::default() }
    }

    /// Adds `(time_ns, |a|)` frames and step times, then judges the window
    /// ending at `now_ns`.
    pub fn observe(&mut self, now_ns: i64, frames: &[(i64, f32)], steps: &[i64]) -> MotionState {
        self.acceleration_magnitudes.extend(frames.iter().copied());
        self.step_times_ns.extend(steps.iter().copied());
        let oldest_kept_ns = now_ns.saturating_sub(self.config.classification_window_ns);
        self.acceleration_magnitudes.retain(|(at_ns, _)| *at_ns >= oldest_kept_ns);
        self.step_times_ns.retain(|at_ns| *at_ns >= oldest_kept_ns);
        let magnitudes: Vec<f32> = self.acceleration_magnitudes.iter().map(|(_, magnitude)| *magnitude).collect();
        classify_motion(&magnitudes, self.step_times_ns.len(), &self.config)
    }
}

/// Recent sensor frames on the device sample timeline (oldest first; the
/// caller pushes in time order).
#[derive(Debug)]
pub struct SensorFrameRing {
    capacity: usize,
    maximum_held_tail_device_samples: u64,
    frames: VecDeque<SensorFrameSample>,
}

impl SensorFrameRing {
    pub fn new(config: &DeviceMotionConfig) -> Self {
        Self {
            capacity: config.sensor_frame_ring_length,
            maximum_held_tail_device_samples: config.maximum_held_clip_tail_device_samples,
            frames: VecDeque::with_capacity(config.sensor_frame_ring_length),
        }
    }

    pub fn push(&mut self, frame: SensorFrameSample) {
        if self.capacity == 0 {
            return;
        }
        if self.frames.len() == self.capacity {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
    }

    /// The frames of a clip's span `[start, end_exclusive)`. Frames arrive a
    /// batch after the audio, so a clip cut right after its audio would
    /// lose its newest frames (a walker read as still): the newest frame is
    /// held forward at the frames' own spacing, for at most the configured
    /// hold. A hold, not a guess: the values are the last measured ones.
    pub fn frames_for_clip(&self, start: u64, end_exclusive: u64) -> Vec<SensorFrameSample> {
        let mut frames: Vec<SensorFrameSample> =
            self.frames.iter().filter(|frame| (start..end_exclusive).contains(&frame.device_sample_index)).cloned().collect();
        let mut newest_two = self.frames.iter().rev();
        let (Some(newest), Some(previous)) = (newest_two.next(), newest_two.next()) else { return frames };
        let spacing = newest.device_sample_index.saturating_sub(previous.device_sample_index);
        if spacing == 0 {
            return frames;
        }
        let hold_end_exclusive = end_exclusive.min(newest.device_sample_index.saturating_add(self.maximum_held_tail_device_samples).saturating_add(1));
        let mut held_index = newest.device_sample_index.saturating_add(spacing);
        while held_index < hold_end_exclusive {
            if held_index >= start {
                frames.push(SensorFrameSample { device_sample_index: held_index, ..newest.clone() });
            }
            held_index = held_index.saturating_add(spacing);
        }
        frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND_NS: i64 = 1_000_000_000;
    const FRAME_INTERVAL_NS: i64 = 250_000_000;
    const STILL_ACCELERATION_M_PER_S2: f32 = 0.05;
    const HANDLING_ACCELERATION_M_PER_S2: f32 = 2.0;
    const WALKING_ACCELERATION_M_PER_S2: f32 = 1.5;
    /// ~1.8 steps/s.
    const STEP_INTERVAL_NS: i64 = 550_000_000;
    const FRAME_SPACING_SAMPLES: u64 = 12_000;

    fn frames_from(start_ns: i64, end_ns: i64, magnitude: f32) -> Vec<(i64, f32)> {
        (start_ns..end_ns).step_by(FRAME_INTERVAL_NS as usize).map(|at_ns| (at_ns, magnitude)).collect()
    }

    fn steps_from(start_ns: i64, end_ns: i64) -> Vec<i64> {
        (start_ns..end_ns).step_by(STEP_INTERVAL_NS as usize).collect()
    }

    fn frame(device_sample_index: u64, acceleration_m_per_s2: f32) -> SensorFrameSample {
        SensorFrameSample {
            device_sample_index,
            orientation_quaternion: [1.0, 0.0, 0.0, 0.0],
            linear_acceleration_m_per_s2: [acceleration_m_per_s2, 0.0, 0.0],
            pressure_hectopascal: None,
        }
    }

    #[test]
    fn a_phone_on_a_table_is_still() {
        let mut classifier = MotionClassifier::new(MotionClassifierConfig::default());
        assert_eq!(classifier.observe(4 * SECOND_NS, &frames_from(0, 4 * SECOND_NS, STILL_ACCELERATION_M_PER_S2), &[]), MotionState::Still);
    }

    #[test]
    fn steps_read_as_walking_and_stop_reading_so_after_the_window() {
        let mut classifier = MotionClassifier::new(MotionClassifierConfig::default());
        let walking = classifier.observe(4 * SECOND_NS, &frames_from(0, 4 * SECOND_NS, WALKING_ACCELERATION_M_PER_S2), &steps_from(0, 4 * SECOND_NS));
        assert_eq!(walking, MotionState::Walking);
        let stopped = classifier.observe(9 * SECOND_NS, &frames_from(4 * SECOND_NS, 9 * SECOND_NS, STILL_ACCELERATION_M_PER_S2), &[]);
        assert_eq!(stopped, MotionState::Still, "old steps and shaking leave the window");
    }

    #[test]
    fn shaking_without_steps_is_handling_and_gentle_holding_is_not() {
        let config = MotionClassifierConfig::default();
        let shaking = vec![HANDLING_ACCELERATION_M_PER_S2; 16];
        assert_eq!(classify_motion(&shaking, 0, &config), MotionState::Handling);
        let holding = vec![config.handling_minimum_rms_linear_acceleration_m_per_s2 * 0.5; 16];
        assert_eq!(classify_motion(&holding, 0, &config), MotionState::Still);
        assert_eq!(classify_motion(&shaking, config.walking_minimum_steps_in_window, &config), MotionState::Walking);
    }

    #[test]
    fn steps_alone_decide_on_a_phone_without_linear_acceleration() {
        let config = MotionClassifierConfig::default();
        assert_eq!(classify_motion(&[], config.walking_minimum_steps_in_window, &config), MotionState::Walking);
        assert_eq!(classify_motion(&[], 0, &config), MotionState::Still);
        let few_hard_frames = vec![HANDLING_ACCELERATION_M_PER_S2; config.minimum_frames_for_handling_verdict - 1];
        assert_eq!(classify_motion(&few_hard_frames, 0, &config), MotionState::Still, "too few frames to judge handling");
    }

    fn ring_with_frames(newest_index: u64) -> SensorFrameRing {
        let mut ring = SensorFrameRing::new(&DeviceMotionConfig::default());
        for device_sample_index in (0..=newest_index).step_by(FRAME_SPACING_SAMPLES as usize) {
            ring.push(frame(device_sample_index, WALKING_ACCELERATION_M_PER_S2));
        }
        ring
    }

    #[test]
    fn the_ring_keeps_its_length_and_slices_by_device_index() {
        let mut ring = SensorFrameRing::new(&DeviceMotionConfig { sensor_frame_ring_length: 3, ..DeviceMotionConfig::default() });
        for device_sample_index in [0, 10, 20, 30] {
            ring.push(frame(device_sample_index, 0.0));
        }
        let kept: Vec<u64> = ring.frames_for_clip(0, 31).iter().map(|frame| frame.device_sample_index).collect();
        assert_eq!(kept, vec![10, 20, 30]);
        assert_eq!(ring.frames_for_clip(15, 30).len(), 1);
    }

    #[test]
    fn a_clip_past_the_newest_frame_holds_it_forward_up_to_the_limit() {
        let hold_limit = DeviceMotionConfig::default().maximum_held_clip_tail_device_samples;
        let ring = ring_with_frames(96_000);
        let indices = |frames: Vec<SensorFrameSample>| frames.iter().map(|frame| frame.device_sample_index).collect::<Vec<_>>();
        assert_eq!(indices(ring.frames_for_clip(72_000, 120_000)), vec![72_000, 84_000, 96_000, 108_000], "tail held at the frame spacing");
        let far_tail = indices(ring.frames_for_clip(96_000, 300_000));
        assert_eq!(far_tail.last().copied(), Some(96_000 + hold_limit), "never held past the limit");
        assert!(ring.frames_for_clip(96_000 + hold_limit + 1, 300_000).is_empty(), "a clip wholly past the hold gets nothing");
        assert!(ring.frames_for_clip(72_000, 120_000).iter().all(|frame| frame.linear_acceleration_m_per_s2[0] == WALKING_ACCELERATION_M_PER_S2));
    }
}
