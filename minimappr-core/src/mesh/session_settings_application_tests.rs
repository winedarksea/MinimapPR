//! Kind 36 end to end in the core: the host logs its settings as entry 1,
//! members carry their model lists, and a joiner's node applies the newest
//! epoch it mirrors (and ignores stale or unknown-code records).

use crate::protocol::detection_messages::DetectionEvent;
use crate::protocol::mesh_messages::EventLogAppend;
use crate::protocol::session_messages::JoinRequest;
use crate::protocol::session_settings_messages::SessionSettings;
use crate::protocol::wire_codes::{ChirpScheduleModeCode, ChirpWaveformKindCode, SessionId, SessionRole};
use crate::protocol::{FieldMessage, NodeId};

use super::call_pipeline_types::{CallFix, CallLocalizationRequest, ClipSetLocalizer};
use super::config::{ChirpScheduleMode, MeshConfig};
use super::event_log::decode_entry;
use super::host_state_machine::{FieldHostStateMachine, HostInput};
use super::host_transport_policy::{CellLinkQuality, SessionTransportPreference};
use super::node_split_brain_tests::{phone, SilentAudio};
use super::node_state_machine::{FieldNodeStateMachine, NodeInput};
use super::session_settings_application::HostSessionOpening;

const HOST: NodeId = NodeId(1);
const JOINER: NodeId = NodeId(2);

struct UnusedLocalizer;

impl ClipSetLocalizer for UnusedLocalizer {
    fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
        Err("no calls in this test".into())
    }
}

fn host_with_periodic_schedule() -> FieldHostStateMachine {
    let mut config = MeshConfig::default();
    config.scheduler.mode = ChirpScheduleMode::Periodic;
    config.scheduler.periodic_round_interval_ms = 7_000;
    let opening = HostSessionOpening {
        host_available_classifier_model_ids: vec![3, 4, 5],
        ..HostSessionOpening::for_mesh_config(HOST, phone(), &config).unwrap()
    };
    let (host, _) = FieldHostStateMachine::new_session(opening, config, SessionTransportPreference::LocalOnly, CellLinkQuality::NoSignal, 0).unwrap();
    host
}

fn append_of(host: &FieldHostStateMachine) -> FieldMessage {
    FieldMessage::EventLogAppend(EventLogAppend {
        host_node_id: HOST,
        host_term: host.host_term,
        host_head_sequence: host.event_log.head_sequence(),
        entries: host.event_log.entries().to_vec(),
    })
}

fn joiner_node() -> FieldNodeStateMachine {
    FieldNodeStateMachine::new(JOINER, phone(), SessionId([0; 16]), HOST, MeshConfig::default(), 0)
}

fn deliver(node: &mut FieldNodeStateMachine, message: FieldMessage) {
    node.handle(10, 0, NodeInput::MessageReceived { from: HOST, message }, &SilentAudio);
}

#[test]
fn settings_are_entry_one_before_the_host_member_record() {
    let host = host_with_periodic_schedule();
    let records: Vec<FieldMessage> = host.event_log.entries().iter().filter_map(decode_entry).collect();
    let FieldMessage::SessionSettings(settings) = &records[0] else { panic!("entry 1 is {:?}", records[0]) };
    assert_eq!(settings.settings_epoch, 1);
    assert_eq!(settings.chirp.periodic_round_interval_ms, 7_000);
    assert_eq!(settings.chirp.schedule_mode, ChirpScheduleModeCode::Periodic);
    let FieldMessage::SessionMemberRecord(record) = &records[1] else { panic!("entry 2 is {:?}", records[1]) };
    assert_eq!((record.node_id, record.available_classifier_model_ids.clone()), (HOST, vec![3, 4, 5]));
    assert_eq!(host.session_settings.as_ref(), Some(settings));
}

#[test]
fn joiner_sends_its_models_and_the_host_logs_them() {
    let mut host = host_with_periodic_schedule();
    let join = FieldMessage::JoinRequest(JoinRequest {
        session_id: SessionId([0; 16]),
        join_token: [0; 16],
        requested_role: SessionRole::Joiner,
        node_descriptor: phone(),
        display_name: None,
        available_classifier_model_ids: vec![3],
    });
    host.handle(100, HostInput::MessageReceived { from: JOINER, message: join }, &UnusedLocalizer);
    assert_eq!(host.membership.members[&JOINER].available_classifier_model_ids, vec![3]);

    let mut node = joiner_node();
    node.available_classifier_model_ids = vec![3, 4];
    let actions = node.handle(0, 0, NodeInput::Tick, &SilentAudio);
    let sent_ids = actions.iter().find_map(|action| match action {
        super::node_state_machine::NodeAction::Send(outbound) => match &outbound.message {
            FieldMessage::JoinRequest(request) => Some(request.available_classifier_model_ids.clone()),
            _ => None,
        },
        _ => None,
    });
    assert_eq!(sent_ids, Some(vec![3, 4]));
}

#[test]
fn joiner_node_applies_the_newest_epoch_only() {
    let mut host = host_with_periodic_schedule();
    let mut node = joiner_node();
    assert_eq!(node.config.scheduler.mode, ChirpScheduleMode::SilentUntilNeeded);
    deliver(&mut node, append_of(&host));
    assert_eq!(node.session_settings.as_ref().map(|settings| settings.settings_epoch), Some(1));
    assert_eq!(node.config.scheduler.mode, ChirpScheduleMode::Periodic);
    assert_eq!(node.config.scheduler.periodic_round_interval_ms, 7_000);

    let mut changed: SessionSettings = host.session_settings.clone().unwrap();
    changed.chirp.periodic_round_interval_ms = 20_000;
    let published = host.publish_session_settings(changed).unwrap();
    assert_eq!(published.settings_epoch, 2);
    assert_eq!(host.config.scheduler.periodic_round_interval_ms, 20_000);
    deliver(&mut node, append_of(&host));
    assert_eq!(node.config.scheduler.periodic_round_interval_ms, 20_000);
    assert_eq!(node.session_settings.as_ref().map(|settings| settings.settings_epoch), Some(2));
}

#[test]
fn an_unknown_waveform_code_is_not_adopted() {
    let mut host = host_with_periodic_schedule();
    let mut unknown = host.session_settings.clone().unwrap();
    unknown.chirp.waveform_kind = ChirpWaveformKindCode::Unrecognized(200);
    assert!(host.publish_session_settings(unknown.clone()).is_err());
    let mut node = joiner_node();
    unknown.settings_epoch = 1;
    let entry_frame = FieldMessage::SessionSettings(unknown).encode_frame().unwrap();
    deliver(
        &mut node,
        FieldMessage::EventLogAppend(EventLogAppend {
            host_node_id: HOST,
            host_term: 1,
            host_head_sequence: 1,
            entries: vec![crate::protocol::mesh_messages::EventLogEntry { sequence: 1, host_term: 1, field_message_frame: entry_frame }],
        }),
    );
    assert!(node.session_settings.is_none());
    assert_eq!(node.config.scheduler, MeshConfig::default().scheduler);
}

#[test]
fn a_successor_host_schedules_the_session_chirp_not_its_own_config() {
    let mut host = host_with_periodic_schedule();
    let mut changed: SessionSettings = host.session_settings.clone().unwrap();
    changed.chirp.periodic_round_interval_ms = 20_000;
    host.publish_session_settings(changed).unwrap();
    // The successor's own config is the silent default schedule.
    let successor = successor_of(&host);
    assert_eq!(successor.session_settings.as_ref().map(|settings| settings.settings_epoch), Some(2));
    assert_eq!(successor.config.scheduler, host.config.scheduler);
}

/// The model-less host's marks came with reports; its successor reads them
/// back from the log, and the end of them with a new region.
#[test]
fn a_successor_host_knows_the_species_other_phones_marked() {
    use super::regionally_uncertain_labels::tests::{report, OTHER_REGION, REGION, VAGRANT};
    let mut host = host_with_periodic_schedule();
    let mut knows_the_vagrant_as_its_successor_does = |region, local_sequence| {
        host.publish_session_settings(SessionSettings { region: Some(region), ..host.session_settings.clone().unwrap() }).unwrap();
        // After the change of region, this report is a late one.
        let FieldMessage::DetectionEvent(detection) = report(VAGRANT, 0.4, Some(REGION)) else { unreachable!() };
        let message = FieldMessage::DetectionEvent(DetectionEvent { local_sequence, ..detection });
        host.handle(50, HostInput::MessageReceived { from: JOINER, message }, &UnusedLocalizer);
        let known = host.calls.regionally_uncertain_labels.is_unlikely_label(VAGRANT);
        assert_eq!(successor_of(&host).calls.regionally_uncertain_labels.is_unlikely_label(VAGRANT), known);
        known
    };
    assert!(knows_the_vagrant_as_its_successor_does(REGION, 1));
    assert!(!knows_the_vagrant_as_its_successor_does(OTHER_REGION, 2));
}

fn successor_of(host: &FieldHostStateMachine) -> FieldHostStateMachine {
    let mirror = host.event_log.entries().to_vec();
    let takeover = super::host_state_machine::HostTakeover {
        host_node_id: JOINER,
        mirror_entries: &mirror,
        host_term: 2,
        reason: crate::protocol::wire_codes::SessionChangeReasonCode::HostSilent,
        preference: SessionTransportPreference::LocalOnly,
        cell: CellLinkQuality::NoSignal,
    };
    FieldHostStateMachine::take_over(takeover, MeshConfig::default(), 100).0
}

#[test]
fn settings_from_a_discarded_log_tail_are_rolled_back_so_the_successor_epoch_applies() {
    let mut host = host_with_periodic_schedule();
    let mut node = joiner_node();
    let head_before_change = host.event_log.head_sequence();
    let mut changed: SessionSettings = host.session_settings.clone().unwrap();
    changed.chirp.periodic_round_interval_ms = 20_000;
    host.publish_session_settings(changed).unwrap();
    deliver(&mut node, append_of(&host));
    assert_eq!(node.session_settings.as_ref().map(|settings| settings.settings_epoch), Some(2));

    // The host dies; a successor that never mirrored epoch 2 announces a
    // shorter log, so the node discards that tail and must fall back to
    // epoch 1 (and its chirp), or the successor's own epoch 2 would be
    // ignored as stale.
    let successor = NodeId(3);
    let announcement = FieldMessage::HostAnnouncement(crate::protocol::mesh_messages::HostAnnouncement {
        host_node_id: successor,
        host_term: host.host_term + 1,
        event_log_head_sequence: head_before_change,
        transport: crate::protocol::wire_codes::SessionTransportCode::LocalHotspot,
        reason: crate::protocol::wire_codes::SessionChangeReasonCode::HostSilent,
    });
    node.handle(20, 0, NodeInput::MessageReceived { from: successor, message: announcement }, &SilentAudio);
    assert_eq!(node.session_settings.as_ref().map(|settings| settings.settings_epoch), Some(1));
    assert_eq!(node.config.scheduler.periodic_round_interval_ms, 7_000);
}
