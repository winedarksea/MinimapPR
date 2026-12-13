//! Thermal Mic-only latch recovery: hysteresis between the trip and
//! recovery thresholds, the unbroken hold timer, classification duty coming
//! back, the host clearing its member flag, and `ShedClassification`
//! staying sticky.

use crate::protocol::mesh_messages::NodeStatusChange;
use crate::protocol::wire_codes::{NodeStatusChangeCode, SessionId};
use crate::protocol::{FieldMessage, NodeId};

use super::config::MeshConfig;
use super::node_split_brain_tests::{phone, SilentAudio};
use super::node_state_machine::{DeviceStatusChange, FieldNodeStateMachine, NodeAction, NodeInput, NodeUserNotice};
use super::MeshMilliseconds;

const HOST: NodeId = NodeId(1);
const SELF: NodeId = NodeId(2);
const ANY_TRIGGER_SAMPLE: u64 = 48_000;

/// BirdNET: a node with a runnable model, so duty is lost only to the latch.
const BIRDNET_CLASSIFIER_MODEL_ID: u16 = 3;

fn node() -> FieldNodeStateMachine {
    let mut node = FieldNodeStateMachine::new(SELF, phone(), SessionId([0; 16]), HOST, MeshConfig::default(), 0);
    node.available_classifier_model_ids = vec![BIRDNET_CLASSIFIER_MODEL_ID];
    node
}

fn feed(node: &mut FieldNodeStateMachine, now_ms: MeshMilliseconds, change: DeviceStatusChange) -> Vec<NodeAction> {
    node.handle(now_ms, now_ms * 48, NodeInput::DeviceStatus(change), &SilentAudio)
}

fn headroom(node: &mut FieldNodeStateMachine, now_ms: MeshMilliseconds, value: f32) -> Vec<NodeAction> {
    feed(node, now_ms, DeviceStatusChange::ThermalHeadroom(value))
}

fn notices(actions: &[NodeAction]) -> Vec<NodeUserNotice> {
    actions.iter().filter_map(|action| if let NodeAction::UserNotice(notice) = action { Some(*notice) } else { None }).collect()
}

#[test]
fn hysteresis_band_keeps_the_latch_until_the_recovery_threshold() {
    let thermal = MeshConfig::default().thermal;
    let mut node = node();
    assert_eq!(notices(&headroom(&mut node, 0, thermal.node_mic_only_below_headroom - 0.05)), vec![NodeUserNotice::MicOnlyForThermal]);
    assert!(node.mic_only && !node.has_classification_duty(ANY_TRIGGER_SAMPLE));
    // Between the two thresholds, for far longer than the hold: still latched.
    let in_band = (thermal.node_mic_only_below_headroom + thermal.node_mic_only_recover_above_headroom) / 2.0;
    for step in 1..=20 {
        assert!(headroom(&mut node, step * 10_000, in_band).is_empty());
    }
    assert!(node.mic_only, "a headroom inside the hysteresis band must not clear the latch");
}

#[test]
fn recovery_needs_an_unbroken_hold_above_the_threshold() {
    let thermal = MeshConfig::default().thermal;
    let hold_ms = thermal.node_mic_only_recover_hold_ms;
    let cool = thermal.node_mic_only_recover_above_headroom;
    let mut node = node();
    headroom(&mut node, 0, thermal.node_mic_only_below_headroom - 0.05);
    headroom(&mut node, 10_000, cool);
    // One warm dip restarts the hold, so 10 s + hold is not yet enough.
    headroom(&mut node, 20_000, cool - 0.05);
    headroom(&mut node, 30_000, cool);
    assert!(headroom(&mut node, 10_000 + hold_ms, cool).is_empty());
    assert!(node.mic_only);
    assert!(headroom(&mut node, 30_000 + hold_ms - 1, cool).is_empty(), "just short of the hold");
    let recovered = headroom(&mut node, 30_000 + hold_ms, cool);
    assert_eq!(notices(&recovered), vec![NodeUserNotice::ThermalRecovered]);
    assert!(!node.mic_only);
}

#[test]
fn recovered_node_has_duty_again_and_reports_thermal_recovered() {
    let thermal = MeshConfig::default().thermal;
    let mut node = node();
    node.link.set_link_up(true, 0);
    let latched = headroom(&mut node, 0, thermal.node_mic_only_below_headroom - 0.1);
    assert!(sent_status_codes(&latched).contains(&NodeStatusChangeCode::ThermalMicOnly));
    assert!(!node.has_classification_duty(ANY_TRIGGER_SAMPLE));
    headroom(&mut node, 1_000, 0.9);
    let recovered = headroom(&mut node, 1_000 + thermal.node_mic_only_recover_hold_ms, 0.9);
    assert!(sent_status_codes(&recovered).contains(&NodeStatusChangeCode::ThermalRecovered));
    assert!(node.has_classification_duty(ANY_TRIGGER_SAMPLE), "duty returns once the latch clears");
    // And it can latch again on the next hot spell.
    assert_eq!(notices(&headroom(&mut node, 200_000, 0.1)), vec![NodeUserNotice::MicOnlyForThermal]);
}

fn sent_status_codes(actions: &[NodeAction]) -> Vec<NodeStatusChangeCode> {
    actions
        .iter()
        .filter_map(|action| match action {
            NodeAction::Send(outbound) => match &outbound.message {
                FieldMessage::NodeStatusChange(NodeStatusChange { change, .. }) => Some(*change),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn shed_classification_stays_sticky_through_cool_headroom() {
    let thermal = MeshConfig::default().thermal;
    let mut node = node();
    headroom(&mut node, 0, thermal.node_mic_only_below_headroom - 0.05);
    feed(&mut node, 1_000, DeviceStatusChange::ShedClassification);
    for step in 0..10 {
        assert!(notices(&headroom(&mut node, 2_000 + step * thermal.node_mic_only_recover_hold_ms, 0.95)).is_empty());
    }
    assert!(node.mic_only, "a shed host does not take classification back on its own");
}

#[test]
fn a_phone_without_a_classifier_never_latches_or_recovers() {
    let mut descriptor = phone();
    descriptor.can_classify = false;
    let mut node = FieldNodeStateMachine::new(SELF, descriptor, SessionId([0; 16]), HOST, MeshConfig::default(), 0);
    assert!(headroom(&mut node, 0, 0.05).is_empty());
    assert!(headroom(&mut node, 1_000_000, 0.95).is_empty());
    assert!(node.mic_only);
}

mod host_side {
    use crate::mesh::call_pipeline_types::{CallFix, CallLocalizationRequest, ClipSetLocalizer};
    use crate::mesh::host_state_machine::{FieldHostStateMachine, HostInput};
    use crate::mesh::host_transport_policy::{CellLinkQuality, SessionTransportPreference};
    use crate::mesh::session_settings_application::HostSessionOpening;
    use crate::protocol::mesh_messages::NodeStatusChange;
    use crate::protocol::session_messages::JoinRequest;
    use crate::protocol::wire_codes::{NodeStatusChangeCode, SessionId, SessionRole};
    use crate::protocol::FieldMessage;

    use super::super::config::MeshConfig;
    use super::super::event_log::decode_entry;
    use super::super::node_split_brain_tests::phone;
    use super::{HOST, SELF};

    struct UnusedLocalizer;

    impl ClipSetLocalizer for UnusedLocalizer {
        fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
            Err("no calls in this test".into())
        }
    }

    fn status(host: &mut FieldHostStateMachine, sequence: u64, change: NodeStatusChangeCode) {
        let message = FieldMessage::NodeStatusChange(NodeStatusChange { node_id: SELF, local_sequence: sequence, change, device_sample_index: 0 });
        host.handle(sequence * 1_000, HostInput::MessageReceived { from: SELF, message }, &UnusedLocalizer);
    }

    #[test]
    fn host_logs_display_names_and_clears_mic_only_on_thermal_recovered() {
        let (mut host, _) = FieldHostStateMachine::new_session(
            HostSessionOpening { host_display_name: Some("Host phone".into()), ..HostSessionOpening::for_mesh_config(HOST, phone(), &MeshConfig::default()).unwrap() },
            MeshConfig::default(), SessionTransportPreference::LocalOnly, CellLinkQuality::NoSignal, 0,
        )
        .unwrap();
        let join = FieldMessage::JoinRequest(JoinRequest {
            session_id: SessionId([0; 16]),
            join_token: [0; 16],
            requested_role: SessionRole::Joiner,
            node_descriptor: phone(),
            display_name: Some("Jo's phone".into()),
            available_classifier_model_ids: vec![3],
        });
        host.handle(500, HostInput::MessageReceived { from: SELF, message: join }, &UnusedLocalizer);
        let logged_names: Vec<_> = host
            .event_log
            .entries()
            .iter()
            .filter_map(|entry| match decode_entry(entry) {
                Some(FieldMessage::SessionMemberRecord(record)) => Some((record.node_id, record.display_name)),
                _ => None,
            })
            .collect();
        assert_eq!(logged_names, vec![(HOST, Some("Host phone".into())), (SELF, Some("Jo's phone".into()))]);

        status(&mut host, 1, NodeStatusChangeCode::ThermalMicOnly);
        assert!(host.membership.members[&SELF].mic_only);
        status(&mut host, 2, NodeStatusChangeCode::ThermalRecovered);
        assert!(!host.membership.members[&SELF].mic_only, "a recovered classifier rejoins the rota pool");
    }
}
