//! Joiner re-Hello after a link drop, and the relay session cap reaching
//! the host's transport policy.

use minimappr_core::protocol::wire_codes::SessionTransportCode;

use crate::lan_envelope::{LanEnvelope, LanPayload};
use crate::mesh_device::{FieldDeviceAction, FieldDeviceNotice, FieldDeviceSetup, FieldMeshDevice, FieldSessionTransport};
use crate::mesh_tuning::default_field_mesh_tuning;
use crate::stage1_detector::FieldStage1Mode;
use crate::sync_status::FieldDeviceRole;

const SESSION_ID: [u8; 16] = [0x5A; 16];
const HOST_NODE_ID: u32 = 0x1000_0001;
const JOINER_NODE_ID: u32 = 0x2000_0002;
const STEP_NS: i64 = 50_000_000;
const STEPS_TO_ALIGN: usize = 100;

fn device(node_id: u32, role: FieldDeviceRole, transport: FieldSessionTransport) -> FieldMeshDevice {
    let session_id = if role == FieldDeviceRole::Host { SESSION_ID.to_vec() } else { vec![0; 16] };
    let setup = FieldDeviceSetup {
        node_id,
        session_id,
        role,
        platform_name: "synthetic".into(),
        app_version: "test".into(),
        can_classify: false,
        can_emit_chirps: false,
        stage1_mode: FieldStage1Mode::Birds,
        rolling_buffer_seconds: 20,
        display_name: None,
        transport: Some(transport),
        available_classifier_model_ids: Vec::new(),
    };
    FieldMeshDevice::new(setup, default_field_mesh_tuning(), 0, None).expect("device")
}

fn sent_payloads(actions: &[FieldDeviceAction]) -> Vec<(Option<u32>, LanPayload)> {
    actions
        .iter()
        .filter_map(|action| match action {
            FieldDeviceAction::SendEnvelope { recipient_node_id, envelope, .. } => {
                Some((*recipient_node_id, LanEnvelope::decode(envelope).expect("own envelope decodes").payload))
            }
            _ => None,
        })
        .collect()
}

fn sends_hello(actions: &[FieldDeviceAction]) -> bool {
    sent_payloads(actions).iter().any(|(_, payload)| matches!(payload, LanPayload::Hello { .. }))
}

fn sends_clock_probe(actions: &[FieldDeviceAction]) -> bool {
    sent_payloads(actions).iter().any(|(_, payload)| matches!(payload, LanPayload::ClockProbe { .. }))
}

/// A lossless star: every envelope either side sends reaches the other.
fn deliver(to: &FieldMeshDevice, now_ns: i64, actions: Vec<FieldDeviceAction>) -> Vec<FieldDeviceAction> {
    let mut replies = Vec::new();
    for action in actions {
        if let FieldDeviceAction::SendEnvelope { envelope, .. } = action {
            replies.extend(to.receive_envelope(now_ns, envelope).expect("peer envelope"));
        }
    }
    replies
}

fn step_pair(host: &FieldMeshDevice, joiner: &FieldMeshDevice, now_ns: i64) {
    let mut joiner_out = joiner.tick(now_ns);
    let mut host_out = host.tick(now_ns);
    while !joiner_out.is_empty() || !host_out.is_empty() {
        let to_joiner = deliver(joiner, now_ns, std::mem::take(&mut host_out));
        let to_host = deliver(host, now_ns, std::mem::take(&mut joiner_out));
        joiner_out = to_joiner;
        host_out = to_host;
    }
}

#[test]
fn a_joiner_says_hello_again_after_its_link_drops_and_returns() {
    let host = device(HOST_NODE_ID, FieldDeviceRole::Host, FieldSessionTransport::LocalNetwork);
    let joiner = device(JOINER_NODE_ID, FieldDeviceRole::Joiner, FieldSessionTransport::LocalNetwork);
    joiner.set_transport_link_up(0, true);
    let mut now_ns = 0;
    for _ in 0..STEPS_TO_ALIGN {
        now_ns += STEP_NS;
        step_pair(&host, &joiner, now_ns);
    }
    let before = joiner.sync_status();
    assert_eq!(before.host_node_id, Some(HOST_NODE_ID));
    assert!(before.clock_probe_exchanges_accepted > 0, "{before:?}");

    now_ns += STEP_NS;
    joiner.set_transport_link_up(now_ns, false);
    assert!(joiner.tick(now_ns).iter().all(|action| !matches!(action, FieldDeviceAction::SendEnvelope { .. })), "no sends while down");
    joiner.set_transport_link_up(now_ns, true);
    let first_tick_after_link_up = joiner.tick(now_ns);
    assert!(sends_hello(&first_tick_after_link_up), "a known host still gets a fresh Hello: {first_tick_after_link_up:?}");
    assert!(!sends_clock_probe(&first_tick_after_link_up), "probes wait for the host to rebind the socket");

    // The host answers with a unicast Hello; the joiner then probes again.
    let host_answer = deliver(&host, now_ns, first_tick_after_link_up);
    assert!(sent_payloads(&host_answer).iter().any(|(recipient, payload)| *recipient == Some(JOINER_NODE_ID) && matches!(payload, LanPayload::Hello { .. })));
    let _ = deliver(&joiner, now_ns, host_answer);
    let exchanges_before_rebind = joiner.sync_status().clock_probe_exchanges_accepted;
    for _ in 0..STEPS_TO_ALIGN {
        now_ns += STEP_NS;
        step_pair(&host, &joiner, now_ns);
    }
    assert!(!sends_hello(&joiner.tick(now_ns)), "Hello stops once answered");
    assert!(joiner.sync_status().clock_probe_exchanges_accepted > exchanges_before_rebind);
}

#[test]
fn a_relay_session_cap_moves_a_relay_host_off_the_relay_once() {
    let host = device(HOST_NODE_ID, FieldDeviceRole::Host, FieldSessionTransport::CloudRelay);
    assert_eq!(host.lock().host.as_ref().expect("host").transport.active(), SessionTransportCode::CloudRelay);
    let actions = host.report_relay_session_cap_reached(STEP_NS);
    assert!(
        actions.iter().any(|action| matches!(action, FieldDeviceAction::UserNotice { notice: FieldDeviceNotice::SessionTransportSwitched })),
        "{actions:?}"
    );
    assert!(sent_payloads(&actions).iter().any(|(recipient, _)| recipient.is_none()), "the switch is announced to every phone");
    // Online-only preference: no hotspot to move to, so detection-only.
    assert_eq!(host.lock().host.as_ref().expect("host").transport.active(), SessionTransportCode::SoloDetectionOnly);
    assert!(host.report_relay_session_cap_reached(2 * STEP_NS).is_empty(), "a second refusal changes nothing");
}

#[test]
fn a_relay_session_cap_leaves_a_lan_host_and_a_joiner_alone() {
    let lan_host = device(HOST_NODE_ID, FieldDeviceRole::Host, FieldSessionTransport::LocalNetwork);
    assert!(lan_host.report_relay_session_cap_reached(STEP_NS).is_empty());
    assert_eq!(lan_host.lock().host.as_ref().expect("host").transport.active(), SessionTransportCode::LocalHotspot);
    let joiner = device(JOINER_NODE_ID, FieldDeviceRole::Joiner, FieldSessionTransport::CloudRelay);
    assert!(joiner.report_relay_session_cap_reached(STEP_NS).is_empty());
}
