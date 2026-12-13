//! A device's motion sensors as the phone shell sees them: linear
//! acceleration frames and step-detector events synthesised from the
//! device's true trajectory, fed through the same core classifier and
//! sensor-frame ring the phone uses (`minimappr_core::mesh::device_motion`).
//! The verdict and the clip frames therefore come from the shipped code,
//! not from the simulator's walking oracle.

use minimappr_core::mesh::device_motion::{DeviceMotionConfig, MotionClassifier, SensorFrameRing};
use minimappr_core::protocol::detection_messages::SensorFrameSample;
use minimappr_core::protocol::wire_codes::MotionState;

use crate::acoustic_world::AcousticWorld;

const IDENTITY_QUATERNION_WXYZ: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
const NANOSECONDS_PER_SECOND: f64 = 1e9;

pub struct SimulatedMotionSensors {
    classifier: MotionClassifier,
    pub ring: SensorFrameRing,
    next_frame_s: f64,
    next_step_s: f64,
    /// Last verdict delivered to the node.
    pub reported: Option<MotionState>,
}

impl Default for SimulatedMotionSensors {
    fn default() -> Self {
        let config = DeviceMotionConfig::default();
        Self { classifier: MotionClassifier::new(config.classifier.clone()), ring: SensorFrameRing::new(&config), next_frame_s: 0.0, next_step_s: 0.0, reported: None }
    }
}

fn nanoseconds(time_s: f64) -> i64 {
    (time_s * NANOSECONDS_PER_SECOND) as i64
}

impl SimulatedMotionSensors {
    /// Samples the sensors up to `now_s` and returns the classifier verdict.
    pub fn advance(&mut self, world: &AcousticWorld, device: usize, now_s: f64) -> MotionState {
        let config = &world.config;
        let truth = &world.devices[device];
        let mut magnitudes = Vec::new();
        while self.next_frame_s <= now_s {
            let at_s = self.next_frame_s;
            let acceleration = if world.is_walking(device, at_s) {
                config.walking_linear_acceleration_m_per_s2
            } else {
                config.still_linear_acceleration_m_per_s2
            };
            let device_sample_index = truth.sample_index_at(at_s);
            if device_sample_index >= 0.0 {
                self.ring.push(SensorFrameSample {
                    device_sample_index: device_sample_index as u64,
                    orientation_quaternion: IDENTITY_QUATERNION_WXYZ,
                    linear_acceleration_m_per_s2: [acceleration, 0.0, 0.0],
                    pressure_hectopascal: None,
                });
            }
            magnitudes.push((nanoseconds(at_s), acceleration));
            self.next_frame_s += config.sensor_frame_interval_s;
        }
        let mut steps = Vec::new();
        while self.next_step_s <= now_s {
            if world.is_walking(device, self.next_step_s) {
                steps.push(nanoseconds(self.next_step_s));
            }
            self.next_step_s += config.walking_step_interval_s;
        }
        self.classifier.observe(nanoseconds(now_s), &magnitudes, &steps)
    }
}
