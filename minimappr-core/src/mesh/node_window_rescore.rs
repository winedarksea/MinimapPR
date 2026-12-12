//! Node side of remote attribution (package 10): a host's
//! `LocoOcclusionRequest` becomes `NodeAction::RescoreWindow` when this node
//! can serve it, else an immediate failure answer so the host's call does not
//! wait out its timeout. The shell runs the classifier off the capture
//! thread and hands the scores back as `NodeInput::WindowRescored`.

use crate::protocol::detection_messages::{LocoOcclusionRequest, LocoRescoredSpecies};
use crate::protocol::wire_codes::RescoreOutcomeCode;
use crate::protocol::FieldMessage;

use super::node_state_machine::{FieldNodeStateMachine, NodeAction, NodeAudioWindowSource};

/// An answer that carries no scores.
pub fn failed_rescore(request: &LocoOcclusionRequest, outcome: RescoreOutcomeCode) -> LocoRescoredSpecies {
    LocoRescoredSpecies {
        request_id: request.request_id,
        node_id: request.target_node_id,
        outcome,
        unmasked_scores: Vec::new(),
        masked_scores: Vec::new(),
        masked_fraction: 0.0,
    }
}

impl FieldNodeStateMachine {
    pub(super) fn on_rescore_request(&mut self, request: LocoOcclusionRequest, audio: &dyn NodeAudioWindowSource) -> Vec<NodeAction> {
        if request.target_node_id != self.node_id {
            return Vec::new();
        }
        let failure = if self.mic_only || !self.available_classifier_model_ids.contains(&request.classifier_model_id) {
            Some(RescoreOutcomeCode::ModelUnavailable)
        } else if !audio.holds_window(request.window_first_device_sample_index, request.window_sample_count) {
            Some(RescoreOutcomeCode::WindowNotBuffered)
        } else {
            None
        };
        match failure {
            Some(outcome) => self.on_window_rescored(failed_rescore(&request, outcome)),
            None => vec![NodeAction::RescoreWindow(request)],
        }
    }

    pub(super) fn on_window_rescored(&mut self, mut answer: LocoRescoredSpecies) -> Vec<NodeAction> {
        answer.node_id = self.node_id;
        self.counters.rescores_answered += 1;
        vec![self.to_host(FieldMessage::LocoRescoredSpecies(answer))]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::config::MeshConfig;
    use crate::mesh::node_split_brain_tests::{phone, SilentAudio};
    use crate::mesh::node_state_machine::NodeInput;
    use crate::mesh::MessageRecipient;
    use crate::protocol::detection_messages::DeviceSampleSpan;
    use crate::protocol::wire_codes::SessionId;
    use crate::protocol::NodeId;

    const HOST: NodeId = NodeId(1);
    const NODE: NodeId = NodeId(2);
    const MODEL: u16 = 1;

    struct BufferedAudio;

    impl NodeAudioWindowSource for BufferedAudio {
        fn readiness_window(&self, _centre: u64, _half: u32) -> crate::mesh::node_state_machine::LocalReadinessWindow {
            unreachable!("rescore only")
        }
        fn encode_clip(&self, _first: u64, _count: u32, _filter: u8) -> Option<crate::mesh::node_state_machine::EncodedLocalClip> {
            None
        }
        fn holds_window(&self, _first: u64, _count: u32) -> bool {
            true
        }
    }

    fn request() -> LocoOcclusionRequest {
        LocoOcclusionRequest {
            request_id: 9,
            target_node_id: NODE,
            classifier_model_id: MODEL,
            window_first_device_sample_index: 48_000,
            window_sample_count: 144_000,
            masked_spans: vec![DeviceSampleSpan { first_device_sample_index: 96_000, sample_count: 4_800 }],
        }
    }

    fn node() -> FieldNodeStateMachine {
        let mut node = FieldNodeStateMachine::new(NODE, phone(), SessionId([0; 16]), HOST, MeshConfig::default(), 0);
        node.available_classifier_model_ids = vec![MODEL];
        node
    }

    fn answer_of(actions: &[NodeAction]) -> &LocoRescoredSpecies {
        match actions {
            [NodeAction::Send(outbound)] => {
                assert_eq!(outbound.recipient, MessageRecipient::Node(HOST));
                match &outbound.message {
                    FieldMessage::LocoRescoredSpecies(answer) => answer,
                    other => panic!("unexpected message {other:?}"),
                }
            }
            other => panic!("unexpected actions {other:?}"),
        }
    }

    #[test]
    fn an_unbuffered_window_fails_at_once_and_a_buffered_one_is_handed_out() {
        let message = |request| NodeInput::MessageReceived { from: HOST, message: FieldMessage::LocoOcclusionRequest(request) };
        let mut unbuffered = node();
        let actions = unbuffered.handle(0, 0, message(request()), &SilentAudio);
        assert_eq!(answer_of(&actions).outcome, RescoreOutcomeCode::WindowNotBuffered);

        let mut without_model = node();
        without_model.available_classifier_model_ids.clear();
        let actions = without_model.handle(0, 0, message(request()), &BufferedAudio);
        assert_eq!(answer_of(&actions).outcome, RescoreOutcomeCode::ModelUnavailable);

        let mut buffered = node();
        let actions = buffered.handle(0, 0, message(request()), &BufferedAudio);
        assert_eq!(actions, vec![NodeAction::RescoreWindow(request())]);
        let scored = LocoRescoredSpecies { outcome: RescoreOutcomeCode::Scored, masked_fraction: 0.1, ..failed_rescore(&request(), RescoreOutcomeCode::Scored) };
        let actions = buffered.handle(0, 0, NodeInput::WindowRescored(scored.clone()), &BufferedAudio);
        assert_eq!(answer_of(&actions), &scored);
    }
}
