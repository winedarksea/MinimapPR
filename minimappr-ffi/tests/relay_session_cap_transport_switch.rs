//! The relay's session message cap reaches the host's transport policy:
//! a capped frame (and a typed lifetime-cap connect refusal) becomes the typed
//! `RelaySessionCapReached` link event, and the host device switches.

mod relay_link_support;

use minimappr_ffi::lan_envelope::{LanEnvelope, LanPayload};
use minimappr_ffi::mesh_device::{FieldDeviceAction, FieldDeviceNotice, FieldDeviceSetup, FieldMeshDevice, FieldSessionTransport};
use minimappr_ffi::mesh_tuning::default_field_mesh_tuning;
use minimappr_ffi::relay_link::FieldRelayLink;
use minimappr_ffi::relay_link_types::{default_field_relay_link_tuning, FieldRelayLinkEvent};
use minimappr_ffi::reportable_sound_category_ffi::FieldReportableSoundCategory;
use minimappr_ffi::sync_status::FieldDeviceRole;
use minimappr_relay_wire::{ConnectionRefusalBody, ConnectionRefusalReason, RelayRole, CONNECTION_REFUSAL_HTTP_STATUS};
use relay_link_support::{InMemoryRelay, BENCH_RELAY_LIMITS};

const SESSION_ID: [u8; 16] = [0x6B; 16];
const HOST_NODE_ID: u32 = 0x4444_0004;
const HTTP_STATUS_FORBIDDEN: u16 = 403;
const NOW_MS: u64 = 1_000;

fn host_device() -> FieldMeshDevice {
    let setup = FieldDeviceSetup {
        node_id: HOST_NODE_ID,
        session_id: SESSION_ID.to_vec(),
        role: FieldDeviceRole::Host,
        platform_name: "synthetic".into(),
        app_version: "test".into(),
        can_classify: false,
        can_emit_chirps: false,
        reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
        rolling_buffer_seconds: 20,
        display_name: None,
        transport: Some(FieldSessionTransport::CloudRelay),
        available_classifier_model_ids: Vec::new(),
    };
    FieldMeshDevice::new(setup, default_field_mesh_tuning(), 0, None).expect("device")
}

fn host_link() -> FieldRelayLink {
    FieldRelayLink::new_host(HOST_NODE_ID, SESSION_ID.to_vec(), default_field_relay_link_tuning(), 1).expect("host link")
}

fn switched_transport(actions: &[FieldDeviceAction]) -> bool {
    actions.iter().any(|action| matches!(action, FieldDeviceAction::UserNotice { notice: FieldDeviceNotice::SessionTransportSwitched }))
}

#[test]
fn a_capped_frame_switches_the_host_off_the_relay() {
    let mut relay = InMemoryRelay::new(BENCH_RELAY_LIMITS);
    relay.attach(RelayRole::Host, host_link());
    relay.pump(NOW_MS);
    relay.take_events(HOST_NODE_ID);
    relay.set_maximum_inbound_messages_per_session(0);

    let envelope = LanEnvelope { sender_node_id: HOST_NODE_ID, recipient_node_id: u32::MAX, sender_sequence: 1, payload: LanPayload::FieldFrame(vec![1]) };
    relay.link(HOST_NODE_ID).queue_envelope(None, envelope.encode(), false, NOW_MS).expect("queue");
    relay.pump(NOW_MS);
    let events = relay.take_events(HOST_NODE_ID);
    assert!(events.contains(&FieldRelayLinkEvent::RelaySessionCapReached), "{events:?}");

    let device = host_device();
    let actions = device.report_relay_session_cap_reached(NOW_MS as i64 * 1_000_000);
    assert!(switched_transport(&actions), "{actions:?}");
}

#[test]
fn only_a_typed_lifetime_cap_refusal_reports_the_session_cap() {
    let link = host_link();
    let body = |reason| ConnectionRefusalBody::for_reason(reason).to_json();
    let refused = link.on_connect_refused(CONNECTION_REFUSAL_HTTP_STATUS, body(ConnectionRefusalReason::SessionMessageCapReached), NOW_MS);
    assert!(refused.contains(&FieldRelayLinkEvent::RelaySessionCapReached), "{refused:?}");
    let bindings = link.on_connect_refused(CONNECTION_REFUSAL_HTTP_STATUS, body(ConnectionRefusalReason::PeerBindingCapReached), NOW_MS);
    assert!(bindings.contains(&FieldRelayLinkEvent::RelaySessionCapReached), "{bindings:?}");
    // The live-socket cap frees up as sockets close: an ordinary reconnect.
    let busy = link.on_connect_refused(CONNECTION_REFUSAL_HTTP_STATUS, body(ConnectionRefusalReason::SessionConnectionCapReached), NOW_MS);
    assert!(!busy.contains(&FieldRelayLinkEvent::RelaySessionCapReached), "{busy:?}");
    let untyped = link.on_connect_refused(CONNECTION_REFUSAL_HTTP_STATUS, "session message cap reached".into(), NOW_MS);
    assert!(!untyped.contains(&FieldRelayLinkEvent::RelaySessionCapReached), "a bare 429 never latches: {untyped:?}");
    let forbidden = link.on_connect_refused(HTTP_STATUS_FORBIDDEN, String::new(), NOW_MS);
    assert!(!forbidden.contains(&FieldRelayLinkEvent::RelaySessionCapReached), "{forbidden:?}");
}

#[test]
fn a_lifetime_cap_refusal_stops_reconnecting_but_the_live_socket_cap_backs_off() {
    let body = |reason| ConnectionRefusalBody::for_reason(reason).to_json();
    let far_future_ms = NOW_MS + 24 * 3_600 * 1_000;

    let busy = host_link();
    busy.on_connect_refused(CONNECTION_REFUSAL_HTTP_STATUS, body(ConnectionRefusalReason::SessionConnectionCapReached), NOW_MS);
    assert!(!busy.status().relay_session_cap_reached);
    assert!(!busy.reconnect_due(NOW_MS), "the live-socket cap still backs off first");
    assert!(busy.reconnect_due(far_future_ms), "then retries");

    let capped = host_link();
    capped.on_connect_refused(CONNECTION_REFUSAL_HTTP_STATUS, body(ConnectionRefusalReason::SessionMessageCapReached), NOW_MS);
    assert!(capped.status().relay_session_cap_reached);
    assert!(!capped.reconnect_due(far_future_ms), "a lifetime cap never resets: no billed reconnects");
    // A later busy refusal (or socket close) does not unlatch it.
    capped.on_connect_refused(CONNECTION_REFUSAL_HTTP_STATUS, body(ConnectionRefusalReason::SessionConnectionCapReached), far_future_ms);
    capped.on_socket_closed(far_future_ms);
    assert!(!capped.reconnect_due(far_future_ms * 2));
}

#[test]
fn a_capped_frame_latches_the_link_too() {
    let mut relay = InMemoryRelay::new(BENCH_RELAY_LIMITS);
    relay.attach(RelayRole::Host, host_link());
    relay.pump(NOW_MS);
    relay.take_events(HOST_NODE_ID);
    relay.set_maximum_inbound_messages_per_session(0);
    let envelope = LanEnvelope { sender_node_id: HOST_NODE_ID, recipient_node_id: u32::MAX, sender_sequence: 1, payload: LanPayload::FieldFrame(vec![1]) };
    relay.link(HOST_NODE_ID).queue_envelope(None, envelope.encode(), false, NOW_MS).expect("queue");
    relay.pump(NOW_MS);
    assert!(relay.link(HOST_NODE_ID).status().relay_session_cap_reached);
}
