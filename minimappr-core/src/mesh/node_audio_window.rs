//! What a node's audio source answers about a window, and how a readiness
//! measurement leaves the device lock.
//!
//! The phone's rolling buffer sits under the device mutex that every 20 ms
//! capture block takes. Band-filtering a ~1.7 s window several times over
//! is too slow to run there, so the buffer only copies the window
//! (`LocalReadinessWindow::CopiedForMeasurement`); the node emits a
//! `NodeAction::MeasureReadinessWindow`, and the shell measures it after
//! releasing the lock and sends the answer it returns. The simulator
//! answers from ground truth (`Answered`) and sends inline.

use crate::protocol::detection_messages::{ClipOnset, ReadinessAnswer, SensorFrameSample, WindowContaminationCheck};
use crate::protocol::wire_codes::FrequencyBandHz;
use crate::protocol::{FieldMessage, NodeId};

use super::clip_readiness_measurement::measure_readiness_window;
use super::config::{ClipReadinessMeasurementConfig, DEVICE_SAMPLE_RATE_HZ};
use super::{MessageRecipient, OutboundMessage};

/// A window's readiness already known (no measurement left to do).
#[derive(Debug, Clone, PartialEq)]
pub struct LocalAudioReadiness {
    pub audio_still_buffered: bool,
    pub speech: WindowContaminationCheck,
    pub handling_noise: WindowContaminationCheck,
    pub in_band_level_over_floor_db: Option<f32>,
}

impl LocalAudioReadiness {
    pub fn not_buffered() -> Self {
        Self {
            audio_still_buffered: false,
            speech: WindowContaminationCheck::NotMeasured,
            handling_noise: WindowContaminationCheck::NotMeasured,
            in_band_level_over_floor_db: None,
        }
    }
}

/// What the audio source returns for a readiness query.
#[derive(Debug, Clone, PartialEq)]
pub enum LocalReadinessWindow {
    /// Nothing left to measure (not buffered, or ground truth).
    Answered(LocalAudioReadiness),
    /// The whole window is buffered; its PCM16 is copied out to be
    /// measured off the device lock.
    CopiedForMeasurement { window_pcm16: Vec<i16>, speech: WindowContaminationCheck },
}

#[derive(Debug, Clone, PartialEq)]
pub struct EncodedLocalClip {
    pub clip_container: Vec<u8>,
    pub onsets: Vec<ClipOnset>,
    pub sensor_frames: Vec<SensorFrameSample>,
}

/// The node's rolling buffer, Stage-1 history and clip encoder.
pub trait NodeAudioWindowSource {
    fn readiness_window(&self, centre_device_sample_index: u64, half_window_samples: u32) -> LocalReadinessWindow;
    fn encode_clip(&self, window_first_device_sample_index: u64, window_sample_count: u32, decimation_filter_id: u8) -> Option<EncodedLocalClip>;
    /// Is every sample of this window still in the buffer (a rescore can run)?
    fn holds_window(&self, window_first_device_sample_index: u64, window_sample_count: u32) -> bool;
}

/// A readiness answer waiting on its window's measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingReadinessMeasurement {
    /// Everything but the measured fields.
    pub unmeasured_answer: ReadinessAnswer,
    pub host_node_id: NodeId,
    pub window_pcm16: Vec<i16>,
    pub band: FrequencyBandHz,
    pub measurement_config: ClipReadinessMeasurementConfig,
}

impl PendingReadinessMeasurement {
    /// Measures the window (the slow part: run it off the device lock) and
    /// returns the answer to send. An unmeasurable window answers
    /// `NotMeasured` and no level, never clear.
    pub fn measure_into_answer(self) -> OutboundMessage {
        let measured = measure_readiness_window(&self.window_pcm16, DEVICE_SAMPLE_RATE_HZ, self.band, &self.measurement_config);
        let answer = ReadinessAnswer {
            handling_noise: measured.as_ref().map_or(WindowContaminationCheck::NotMeasured, |measurement| measurement.handling_noise),
            in_band_level_over_floor_db: measured.map(|measurement| measurement.in_band_level_over_floor_db),
            ..self.unmeasured_answer
        };
        OutboundMessage::control(MessageRecipient::Node(self.host_node_id), FieldMessage::ReadinessAnswer(answer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::config::MeshConfig;
    use crate::mesh::node_split_brain_tests::phone;
    use crate::mesh::node_state_machine::{FieldNodeStateMachine, NodeAction, NodeInput};
    use crate::protocol::detection_messages::ReadinessQuery;
    use crate::protocol::wire_codes::SessionId;

    const HOST: NodeId = NodeId(1);
    const NODE: NodeId = NodeId(2);
    const TONE_HZ: f64 = 4_000.0;

    /// A buffered window: 0.5 s of near-silence, then a 4 kHz tone.
    struct BufferedTone;

    impl NodeAudioWindowSource for BufferedTone {
        fn readiness_window(&self, _centre: u64, half_window_samples: u32) -> LocalReadinessWindow {
            let length = 2 * half_window_samples as usize;
            let window_pcm16 = (0..length)
                .map(|index| {
                    let amplitude = if index < length / 2 { 3.0 } else { 3_000.0 };
                    (amplitude * (std::f64::consts::TAU * TONE_HZ * index as f64 / DEVICE_SAMPLE_RATE_HZ).sin()) as i16
                })
                .collect();
            LocalReadinessWindow::CopiedForMeasurement { window_pcm16, speech: WindowContaminationCheck::NotMeasured }
        }

        fn encode_clip(&self, _first: u64, _count: u32, _filter: u8) -> Option<EncodedLocalClip> {
            None
        }

        fn holds_window(&self, _first: u64, _count: u32) -> bool {
            true
        }
    }

    /// The node does not measure while handling the query (that runs under
    /// the shell's device lock); it hands the copied window out, and the
    /// answer is built only once the window is measured.
    #[test]
    fn copied_window_is_handed_out_for_measurement_not_answered_inline() {
        let mut node = FieldNodeStateMachine::new(NODE, phone(), SessionId([0; 16]), HOST, MeshConfig::default(), 0);
        let query = ReadinessQuery {
            query_id: 7,
            target_node_id: NODE,
            centre_device_sample_index: 48_000,
            half_window_samples: 24_000,
            band: FrequencyBandHz { low_hz: 1_500.0, high_hz: 10_000.0 },
        };
        let input = NodeInput::MessageReceived { from: HOST, message: FieldMessage::ReadinessQuery(query) };
        let actions = node.handle(0, 96_000, input, &BufferedTone);
        let [NodeAction::MeasureReadinessWindow(pending)] = actions.as_slice() else {
            panic!("expected one deferred measurement: {actions:?}");
        };
        assert_eq!(pending.unmeasured_answer.in_band_level_over_floor_db, None);
        assert_eq!(pending.window_pcm16.len(), 48_000);
        let sent = pending.as_ref().clone().measure_into_answer();
        assert_eq!(sent.recipient, MessageRecipient::Node(HOST));
        let FieldMessage::ReadinessAnswer(answer) = sent.message else { panic!("not an answer") };
        assert_eq!(answer.query_id, 7);
        assert!(answer.audio_still_buffered);
        assert_eq!(answer.handling_noise, WindowContaminationCheck::Clear);
        assert!(answer.in_band_level_over_floor_db.expect("measured") > 40.0);
    }
}
