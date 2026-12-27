//! A Field web page with the right code joins a session the app hosts.

use minimappr_core::protocol::session_messages::Heartbeat;
use minimappr_core::protocol::wire_codes::{MotionState, PhonePlacement};
use minimappr_core::protocol::{FieldMessage, NodeId};
use minimappr_relay_wire::{RelayControlNotice, SessionRelayLimits, SessionUsageCounters};
use minimappr_transport::RelayTransportConfig;

use super::*;
use crate::lan_envelope::{LanEnvelope, LanPayload};
use crate::relay_link_types::default_field_relay_link_tuning;

const HOST: u32 = 5;
const PAGE: u32 = 0x8000_0001;
const PHONE: u32 = 0x2222_0002;
const LIMITS: SessionRelayLimits = SessionRelayLimits {
    maximum_inbound_messages_per_session: 1_000,
    maximum_inbound_bytes_per_session: 1_000_000,
    maximum_frame_bytes: 65_536,
    maximum_connections_per_session: 8,
    maximum_peer_bindings_per_session: 8,
};

fn welcome(peer_id: u32, role: RelayRole, connected_peer_ids: Vec<u32>) -> String {
    let usage = SessionUsageCounters::default();
    let resume_token = "resume".into();
    RelayControlNotice::Welcome { peer_id, role, resume_token, host_peer_id: Some(HOST), usage, limits: LIMITS, connected_peer_ids: Some(connected_peer_ids) }.to_json()
}

fn host_with_a_page() -> (FieldRelayLink, RelayClientSession) {
    let host = FieldRelayLink::new_host(HOST, vec![1; 16], default_field_relay_link_tuning(), 1).unwrap();
    host.on_socket_opened();
    host.on_text_frame(welcome(HOST, RelayRole::Host, vec![PAGE]));
    let session_key = match &host.lock().join_code_role {
        RelayLinkJoinCodeRole::Host { session_key, .. } => session_key.clone(),
        RelayLinkJoinCodeRole::Joiner { .. } => unreachable!("built as host"),
    };
    let mut page = RelayClientSession::new(RelayTransportConfig::default(), PAGE, Some((&session_key, &SessionId([1; 16]))), 1);
    page.on_socket_opened();
    page.on_text_frame(&welcome(PAGE, RelayRole::Node, vec![HOST]));
    while page.poll_event().is_some() {}
    (host, page)
}

fn page_says_something(page: &mut RelayClientSession, host: &FieldRelayLink) -> Vec<FieldRelayLinkEvent> {
    let heartbeat = Heartbeat {
        node_id: NodeId(PAGE),
        local_sequence: 0,
        device_sample_index_now: 0,
        thermal_headroom_fraction: -1.0,
        battery_fraction: -1.0,
        placement: PhonePlacement::Handheld,
        motion_state: MotionState::Unknown,
        mic_only_mode: false,
        capture_overrun_count: 0,
        gnss_fix: None,
        available_classifier_model_ids: vec![3],
    };
    page.send_message(NodeId(HOST), &FieldMessage::Heartbeat(heartbeat)).unwrap();
    let frame = page.poll_transmit(0, &mut OsRng).unwrap().expect("one frame");
    host.on_binary_frame(frame, 0)
}

/// Sends one envelope; the frame that left, if any.
fn send(host: &FieldRelayLink, recipient: Option<u32>) -> Option<Vec<u8>> {
    let recipient_node_id = recipient.unwrap_or(NodeId::BROADCAST.0);
    let payload = LanPayload::FieldFrame(vec![1]);
    let envelope = LanEnvelope { sender_node_id: HOST, recipient_node_id, sender_sequence: 1, payload }.encode();
    host.queue_envelope(recipient, envelope, false, 0).unwrap();
    host.poll_transmit(0).unwrap()
}

#[test]
fn a_page_is_recognised_once_and_learns_that_the_host_is_the_app() {
    let (host, mut page) = host_with_a_page();
    let recognised = FieldRelayLinkEvent::BrowserPeerRecognised { peer_id: PAGE };
    assert_eq!(page_says_something(&mut page, &host), vec![recognised]);
    assert_eq!(host.status().envelopes_dropped_sender_mismatch, 0);

    page.on_binary_frame(&send(&host, None).expect("the answer to the page"), 0);
    assert!(matches!(page.poll_event(), Some(RelayClientEvent::TunnelledEnvelopeReceived { sender: NodeId(HOST), .. })));
    assert_eq!((send(&host, None), send(&host, Some(PAGE))), (None, None), "nothing more goes to a page");
    assert_eq!(host.status().envelopes_withheld_from_browsers, 2);

    assert_eq!(page_says_something(&mut page, &host), vec![], "no news");
    assert!(send(&host, None).is_some(), "but the answer may have been lost");
    assert_eq!(send(&host, None), None);
}

#[test]
fn a_phone_next_to_a_page_still_gets_everything() {
    let (host, mut page) = host_with_a_page();
    page_says_something(&mut page, &host);
    host.on_text_frame(RelayControlNotice::PeerJoined { peer_id: PHONE, role: RelayRole::Node }.to_json());
    for _ in 0..3 {
        assert!(send(&host, None).is_some() && send(&host, Some(PHONE)).is_some());
    }
    assert_eq!(host.status().envelopes_withheld_from_browsers, 0);
}

/// Seen on a phone: the host's socket dropped while nobody had joined yet.
#[test]
fn a_host_that_was_alone_when_it_reconnected_still_withholds_from_a_page() {
    let (host, mut page) = host_with_a_page();
    host.on_socket_closed(0);
    host.on_socket_opened();
    host.on_text_frame(welcome(HOST, RelayRole::Host, Vec::new()));
    host.on_text_frame(RelayControlNotice::PeerJoined { peer_id: PAGE, role: RelayRole::Node }.to_json());
    page_says_something(&mut page, &host);
    assert!(send(&host, None).is_some(), "the answer to the page");
    assert_eq!(send(&host, None), None);
}

/// An older relay leaves the list out: a phone may have stayed connected.
#[test]
fn a_host_that_reconnected_through_an_older_relay_withholds_nothing() {
    let (host, mut page) = host_with_a_page();
    host.on_socket_closed(0);
    host.on_socket_opened();
    let mut older: serde_json::Value = serde_json::from_str(&welcome(HOST, RelayRole::Host, Vec::new())).unwrap();
    older.as_object_mut().unwrap().remove("connected_peer_ids").expect("this relay lists them");
    host.on_text_frame(older.to_string());
    page_says_something(&mut page, &host);
    assert!((0..3).all(|_| send(&host, None).is_some()));
}
