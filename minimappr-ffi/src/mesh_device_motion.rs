//! Phone motion into the core: the shell forwards decimated linear
//! acceleration frames and step-detector events (`report_motion`); the
//! device classifies them into the wire `MotionState` (heartbeats, chirp
//! round reports) and keeps the frames on the audio timeline so each clip
//! carries its span's frames (`walked_at_call` on the host).
//!
//! Without this the node always said Still and clips carried no frames, so a
//! walking phone kept a still phone's position σ and layout.

use std::collections::VecDeque;

use minimappr_core::mesh::config::MeshConfig;
use minimappr_core::mesh::node_state_machine::DeviceStatusChange;
use minimappr_core::protocol::detection_messages::SensorFrameSample;
use minimappr_core::protocol::wire_codes::MotionState;

use crate::error::FieldFfiError;
use crate::mesh_device::{FieldDeviceAction, FieldMeshDevice};

const LINEAR_ACCELERATION_COMPONENTS: usize = 3;
const QUATERNION_COMPONENTS: usize = 4;
/// Stored when the phone has no rotation-vector sensor; nothing on the host
/// reads clip orientation yet, and the classifier ignores it.
const UNKNOWN_ORIENTATION_IDENTITY_WXYZ: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

/// Still / Walking / Handling from a few seconds of motion evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct MotionClassifierConfig {
    /// Evidence older than this (before the newest report) is dropped.
    pub classification_window_ns: i64,
    /// Fewer frames than this in the window: no verdict (state unchanged).
    pub minimum_frames_for_verdict: usize,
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
            minimum_frames_for_verdict: 4,
            walking_minimum_steps_in_window: 3,
            handling_minimum_rms_linear_acceleration_m_per_s2: MeshConfig::default()
                .clip_fetch
                .walking_linear_acceleration_threshold_m_per_s2,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeviceMotionConfig {
    /// Sensor frames kept for clips: the shell sends ~4 frames/s, so 512
    /// covers the longest rolling audio buffer (120 s).
    pub sensor_frame_ring_length: usize,
    pub classifier: MotionClassifierConfig,
}

impl Default for DeviceMotionConfig {
    fn default() -> Self {
        Self { sensor_frame_ring_length: 512, classifier: MotionClassifierConfig::default() }
    }
}

/// Pure verdict over one window. Steps win over acceleration: a pocketed
/// walker and a hand-held walker both step; only handling moves the phone
/// hard without steps. `None` when there is too little evidence.
pub fn classify_motion(
    linear_acceleration_magnitudes_m_per_s2: &[f32],
    steps_in_window: usize,
    config: &MotionClassifierConfig,
) -> Option<MotionState> {
    if linear_acceleration_magnitudes_m_per_s2.len() < config.minimum_frames_for_verdict {
        return None;
    }
    if steps_in_window >= config.walking_minimum_steps_in_window {
        return Some(MotionState::Walking);
    }
    let mean_square = linear_acceleration_magnitudes_m_per_s2.iter().map(|magnitude| magnitude * magnitude).sum::<f32>()
        / linear_acceleration_magnitudes_m_per_s2.len() as f32;
    if mean_square.sqrt() >= config.handling_minimum_rms_linear_acceleration_m_per_s2 {
        Some(MotionState::Handling)
    } else {
        Some(MotionState::Still)
    }
}

/// Sliding window of motion evidence on the phone's local clock.
#[derive(Debug, Default)]
pub struct MotionClassifier {
    config: MotionClassifierConfig,
    acceleration_magnitudes: VecDeque<(i64, f32)>,
    step_local_ns: VecDeque<i64>,
}

impl MotionClassifier {
    pub fn new(config: MotionClassifierConfig) -> Self {
        Self { config, ..Self::default() }
    }

    /// Adds `(local_ns, |a|)` frames and step times, then judges the window
    /// ending at `local_now_ns`.
    pub fn observe(&mut self, local_now_ns: i64, frames: &[(i64, f32)], steps: &[i64]) -> Option<MotionState> {
        self.acceleration_magnitudes.extend(frames.iter().copied());
        self.step_local_ns.extend(steps.iter().copied());
        let oldest_kept_ns = local_now_ns.saturating_sub(self.config.classification_window_ns);
        self.acceleration_magnitudes.retain(|(at_ns, _)| *at_ns >= oldest_kept_ns);
        self.step_local_ns.retain(|at_ns| *at_ns >= oldest_kept_ns);
        let magnitudes: Vec<f32> = self.acceleration_magnitudes.iter().map(|(_, magnitude)| *magnitude).collect();
        classify_motion(&magnitudes, self.step_local_ns.len(), &self.config)
    }
}

/// Recent sensor frames on the device sample timeline (oldest first).
#[derive(Debug)]
pub struct SensorFrameRing {
    capacity: usize,
    frames: VecDeque<SensorFrameSample>,
}

impl SensorFrameRing {
    pub fn new(capacity: usize) -> Self {
        Self { capacity, frames: VecDeque::with_capacity(capacity) }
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

    /// Frames with a device index in `[start, end_exclusive)`: a clip's span.
    pub fn frames_in_device_range(&self, start: u64, end_exclusive: u64) -> Vec<SensorFrameSample> {
        self.frames
            .iter()
            .filter(|frame| (start..end_exclusive).contains(&frame.device_sample_index))
            .cloned()
            .collect()
    }
}

/// One decimated linear-acceleration frame. `orientation_wxyz` is the
/// latest rotation-vector quaternion (as for `report_attitude`), `None` on a
/// phone without one.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldMotionSample {
    pub sample_local_ns: i64,
    pub linear_acceleration_m_per_s2: Vec<f32>,
    pub orientation_wxyz: Option<Vec<f32>>,
}

struct ValidatedMotionSample {
    sample_local_ns: i64,
    linear_acceleration_m_per_s2: [f32; LINEAR_ACCELERATION_COMPONENTS],
    orientation_wxyz: [f32; QUATERNION_COMPONENTS],
}

fn validated(sample: &FieldMotionSample) -> Result<ValidatedMotionSample, FieldFfiError> {
    let linear_acceleration_m_per_s2: [f32; LINEAR_ACCELERATION_COMPONENTS] =
        sample.linear_acceleration_m_per_s2.as_slice().try_into().map_err(|_| FieldFfiError::InvalidArgument {
            detail: format!("linear acceleration needs 3 components, got {}", sample.linear_acceleration_m_per_s2.len()),
        })?;
    let orientation_wxyz = match &sample.orientation_wxyz {
        Some(quaternion) => quaternion.as_slice().try_into().map_err(|_| FieldFfiError::InvalidArgument {
            detail: format!("orientation quaternion needs 4 components, got {}", quaternion.len()),
        })?,
        None => UNKNOWN_ORIENTATION_IDENTITY_WXYZ,
    };
    if !linear_acceleration_m_per_s2.iter().chain(&orientation_wxyz).all(|value| value.is_finite()) {
        return Err(FieldFfiError::InvalidArgument { detail: "motion sample has a non-finite component".into() });
    }
    Ok(ValidatedMotionSample { sample_local_ns: sample.sample_local_ns, linear_acceleration_m_per_s2, orientation_wxyz })
}

#[uniffi::export]
impl FieldMeshDevice {
    /// Linear acceleration frames (gravity removed, m/s², decimated by the
    /// shell) and step-detector event times since the last call, all on the
    /// MONOTONIC clock the capture anchor uses. Frames land in the clip ring
    /// once capture is anchored. The verdict goes to the node on every call
    /// (it only stores it), so a node created later, or before the session
    /// clock locked, still learns it; heartbeats carry it. A phone that
    /// never calls this stays Still.
    pub fn report_motion(
        &self,
        local_now_ns: i64,
        samples: Vec<FieldMotionSample>,
        step_local_ns: Vec<i64>,
    ) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        let samples: Vec<ValidatedMotionSample> = samples.iter().map(validated).collect::<Result<_, _>>()?;
        let verdict = {
            let mut state = self.lock();
            for sample in &samples {
                let Some(device_sample_index) = state.capture_anchor.sample_index_at(sample.sample_local_ns).filter(|index| *index >= 0.0)
                else {
                    continue;
                };
                state.buffer.record_sensor_frame(SensorFrameSample {
                    device_sample_index: device_sample_index.round() as u64,
                    orientation_quaternion: sample.orientation_wxyz,
                    linear_acceleration_m_per_s2: sample.linear_acceleration_m_per_s2,
                    pressure_hectopascal: None,
                });
            }
            let magnitudes: Vec<(i64, f32)> = samples
                .iter()
                .map(|sample| (sample.sample_local_ns, sample.linear_acceleration_m_per_s2.iter().map(|a| a * a).sum::<f32>().sqrt()))
                .collect();
            state.motion_classifier.observe(local_now_ns, &magnitudes, &step_local_ns)
        };
        Ok(match verdict {
            Some(motion_state) => self.device_status(local_now_ns, DeviceStatusChange::Motion(motion_state)),
            None => Vec::new(),
        })
    }
}

#[cfg(test)]
#[path = "mesh_device_motion_tests.rs"]
mod tests;
