//! Phone motion into the core: the shell forwards decimated linear
//! acceleration frames and step-detector events (`report_motion`); the
//! device classifies them (`minimappr_core::mesh::device_motion`) into the
//! wire `MotionState` for heartbeats and keeps the frames on the audio
//! timeline so each clip carries its span's frames (`walked_at_call`).
//!
//! Without this the node always said Still and clips carried no frames, so a
//! walking phone kept a still phone's position σ and layout.

use minimappr_core::mesh::device_motion::{DeviceMotionConfig, MotionClassifier};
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

/// The device's motion state: the classifier plus report liveness.
#[derive(Debug)]
pub struct DeviceMotion {
    config: DeviceMotionConfig,
    classifier: MotionClassifier,
    last_report_local_ns: Option<i64>,
    withdrawn_as_stale: bool,
    /// Samples with a non-finite component, dropped one by one (the rest of
    /// their batch is kept).
    pub dropped_non_finite_samples: u64,
}

impl DeviceMotion {
    pub fn new(config: DeviceMotionConfig) -> Self {
        Self {
            classifier: MotionClassifier::new(config.classifier.clone()),
            config,
            last_report_local_ns: None,
            withdrawn_as_stale: false,
            dropped_non_finite_samples: 0,
        }
    }

    /// `Some(Unknown)` once, when reports stopped for longer than the
    /// staleness window: a verdict nobody refreshes is not kept forever.
    /// Unknown, not Still: the host does not count the phone as stopped
    /// (no group-stopped round on its behalf) nor as walking.
    fn stale_withdrawal(&mut self, local_now_ns: i64) -> Option<MotionState> {
        let last = self.last_report_local_ns?;
        if self.withdrawn_as_stale || local_now_ns.saturating_sub(last) <= self.config.report_staleness_ns {
            return None;
        }
        self.withdrawn_as_stale = true;
        Some(MotionState::Unknown)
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

impl ValidatedMotionSample {
    fn is_finite(&self) -> bool {
        self.linear_acceleration_m_per_s2.iter().chain(&self.orientation_wxyz).all(|value| value.is_finite())
    }
}

/// Wrong component counts are a shell bug and refuse the batch; a
/// non-finite reading is sensor noise and is dropped by the caller.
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
    Ok(ValidatedMotionSample { sample_local_ns: sample.sample_local_ns, linear_acceleration_m_per_s2, orientation_wxyz })
}

#[uniffi::export]
impl FieldMeshDevice {
    /// Linear acceleration frames (gravity removed, m/s², decimated by the
    /// shell) and step-detector event times since the last call, all on the
    /// MONOTONIC clock the capture anchor uses; call it on a fixed cadence
    /// even with nothing new (it is also the liveness signal). Frames land
    /// in the clip ring once capture is anchored. The verdict goes to the
    /// node on every call (it only stores it), so a node created later still
    /// learns it. A phone that never calls this stays Still; one that stops
    /// calling drops to Unknown (`tick`).
    pub fn report_motion(
        &self,
        local_now_ns: i64,
        samples: Vec<FieldMotionSample>,
        step_local_ns: Vec<i64>,
    ) -> Result<Vec<FieldDeviceAction>, FieldFfiError> {
        let samples: Vec<ValidatedMotionSample> = samples.iter().map(validated).collect::<Result<_, _>>()?;
        let verdict = {
            let mut state = self.lock();
            let sample_count = samples.len();
            let finite: Vec<&ValidatedMotionSample> = samples.iter().filter(|sample| sample.is_finite()).collect();
            state.motion.dropped_non_finite_samples += (sample_count - finite.len()) as u64;
            for sample in &finite {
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
            let magnitudes: Vec<(i64, f32)> = finite
                .iter()
                .map(|sample| (sample.sample_local_ns, sample.linear_acceleration_m_per_s2.iter().map(|a| a * a).sum::<f32>().sqrt()))
                .collect();
            state.motion.last_report_local_ns = Some(local_now_ns);
            state.motion.withdrawn_as_stale = false;
            state.motion.classifier.observe(local_now_ns, &magnitudes, &step_local_ns)
        };
        Ok(self.device_status(local_now_ns, DeviceStatusChange::Motion(verdict)))
    }
}

impl FieldMeshDevice {
    /// From `tick`: withdraws a verdict whose reports stopped.
    pub(crate) fn expire_stale_motion(&self, local_now_ns: i64) -> Vec<FieldDeviceAction> {
        let withdrawal = self.lock().motion.stale_withdrawal(local_now_ns);
        match withdrawal {
            Some(motion_state) => self.device_status(local_now_ns, DeviceStatusChange::Motion(motion_state)),
            None => Vec::new(),
        }
    }
}

#[cfg(test)]
#[path = "mesh_device_motion_tests.rs"]
mod tests;
