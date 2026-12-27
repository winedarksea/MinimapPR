//! The tunnelled-envelope lane through the in-memory relay: opaque
//! envelopes arrive sealed and intact, large ones chunked below control
//! traffic, and the two lanes refuse each other's calls.

mod common;

use common::*;
use minimappr_core::protocol::NodeId;
use minimappr_core::session_crypto::SessionKey;
use minimappr_relay_wire::{RelayRole, BROADCAST_PEER_ID};
use minimappr_transport::tunnelled_envelope_lane::{TunnelledEnvelopeDelivery, PHONE_APP_ENVELOPE_FIRST_BYTE};
use minimappr_transport::{
    RelayClientError, RelayClientEvent, RelayClientSession, RelayTransportConfig, SealedPlaintextLane,
};

const HOST_PEER: u32 = 1;
const NODE_PEER: u32 = 2;
const BULK_ABANDON_AFTER_MILLISECONDS: u64 = 5_000;

fn tunnelled_session(peer_id: u32, key: &SessionKey) -> RelayClientSession {
    RelayClientSession::with_sealed_plaintext_lane(
        RelayTransportConfig::default(),
        peer_id,
        Some((key, &TEST_SESSION_ID)),
        1,
        SealedPlaintextLane::TunnelledEnvelopes,
    )
}

fn received_envelopes(session: &mut RelayClientSession) -> Vec<(NodeId, Vec<u8>)> {
    drain_events(session)
        .into_iter()
        .filter_map(|event| match event {
            RelayClientEvent::TunnelledEnvelopeReceived { sender, envelope } => Some((sender, envelope)),
            _ => None,
        })
        .collect()
}

fn tunnelled_pair() -> LoopbackRelay {
    let key = SessionKey::generate(&mut seeded_random_source(1));
    let mut relay = LoopbackRelay::new(GENEROUS_LIMITS);
    relay.attach(RelayRole::Host, tunnelled_session(HOST_PEER, &key));
    relay.attach(RelayRole::Node, tunnelled_session(NODE_PEER, &key));
    drain_events(relay.session(HOST_PEER));
    drain_events(relay.session(NODE_PEER));
    relay
}

#[test]
fn small_and_bulk_envelopes_arrive_intact_with_control_first() {
    let mut relay = tunnelled_pair();
    let bulk: Vec<u8> = (0..40_000).map(|index| (index % 251) as u8).collect();
    relay
        .session(HOST_PEER)
        .send_tunnelled_envelope(
            NODE_PEER,
            &bulk,
            TunnelledEnvelopeDelivery::Chunked { abandon_after_milliseconds: BULK_ABANDON_AFTER_MILLISECONDS },
            0,
        )
        .unwrap();
    relay
        .session(HOST_PEER)
        .send_tunnelled_envelope(BROADCAST_PEER_ID, &[0x80, 1, 2, 3], TunnelledEnvelopeDelivery::Control, 0)
        .unwrap();
    relay.run_until_quiet();
    let received = received_envelopes(relay.session(NODE_PEER));
    assert_eq!(received, vec![(NodeId(HOST_PEER), vec![0x80, 1, 2, 3]), (NodeId(HOST_PEER), bulk)]);
    assert!(relay.session(HOST_PEER).outbound_statistics().clip_chunks_sent >= 10);
}

#[test]
fn lanes_refuse_each_others_calls() {
    let key = SessionKey::generate(&mut seeded_random_source(2));
    let mut tunnelled = tunnelled_session(HOST_PEER, &key);
    assert_eq!(
        tunnelled.send_message(NodeId(NODE_PEER), &readiness_query(1)),
        Err(RelayClientError::WrongSealedPlaintextLane)
    );
    let mut field_frames =
        RelayClientSession::new(RelayTransportConfig::default(), HOST_PEER, Some((&key, &TEST_SESSION_ID)), 1);
    assert_eq!(
        field_frames.send_tunnelled_envelope(NODE_PEER, &[1], TunnelledEnvelopeDelivery::Control, 0),
        Err(RelayClientError::WrongSealedPlaintextLane)
    );
}

#[test]
fn chunks_resent_after_a_reconnect_deliver_the_envelope_once() {
    let mut relay = tunnelled_pair();
    let bulk = vec![0x5A; 20_000];
    relay
        .session(NODE_PEER)
        .send_tunnelled_envelope(
            HOST_PEER,
            &bulk,
            TunnelledEnvelopeDelivery::Chunked { abandon_after_milliseconds: BULK_ABANDON_AFTER_MILLISECONDS },
            0,
        )
        .unwrap();
    relay.run_until_quiet();
    relay.disconnect(NODE_PEER);
    relay.connect(NODE_PEER);
    relay.run_until_quiet();
    assert_eq!(received_envelopes(relay.session(HOST_PEER)), vec![(NodeId(NODE_PEER), bulk)]);
}

/// A browser host and a phone app share relay, code and key, not the lane.
#[test]
fn a_field_message_peer_is_told_that_the_phone_app_wrote_to_it() {
    let key = SessionKey::generate(&mut seeded_random_source(3));
    let mut relay = LoopbackRelay::new(GENEROUS_LIMITS);
    relay.attach(
        RelayRole::Host,
        RelayClientSession::new(RelayTransportConfig::default(), HOST_PEER, Some((&key, &TEST_SESSION_ID)), 1),
    );
    relay.attach(RelayRole::Node, tunnelled_session(NODE_PEER, &key));
    drain_events(relay.session(HOST_PEER));
    let envelope = vec![PHONE_APP_ENVELOPE_FIRST_BYTE, 9, 9];
    relay
        .session(NODE_PEER)
        .send_tunnelled_envelope(HOST_PEER, &envelope, TunnelledEnvelopeDelivery::Control, 0)
        .unwrap();
    relay.run_until_quiet();
    let events = drain_events(relay.session(HOST_PEER));
    assert_eq!(events, vec![RelayClientEvent::TunnelledEnvelopeReceived { sender: NodeId(NODE_PEER), envelope }]);
}
