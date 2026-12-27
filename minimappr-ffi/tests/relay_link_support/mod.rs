//! In-memory stand-in for the relay Worker's session Durable Object, driving
//! `FieldRelayLink`s the way the Kotlin shell will: welcome / peer notices
//! as JSON text frames, binary frames routed by `decide_relay_delivery`
//! under the session caps, resume tokens required to rebind a peer id.
#![allow(dead_code)]

use std::collections::BTreeMap;

use minimappr_ffi::relay_link::FieldRelayLink;
use minimappr_ffi::relay_link_types::FieldRelayLinkEvent;
use minimappr_relay_wire::{
    decide_relay_delivery, RelayControlNotice, RelayDelivery, RelayFrameHeader, RelayFrameKind, RelayRole, SessionRelayLimits,
    SessionUsageCounters, RELAY_FRAME_HEADER_LENGTH_BYTES,
};

/// The deployed Worker's caps (`field-relay-worker/wrangler.toml`), message
/// cap raised as the bench does.
pub const BENCH_RELAY_LIMITS: SessionRelayLimits = SessionRelayLimits {
    maximum_inbound_messages_per_session: 1_000_000,
    maximum_inbound_bytes_per_session: 268_435_456,
    maximum_frame_bytes: 65_536,
    maximum_connections_per_session: 64,
    maximum_peer_bindings_per_session: 256,
};

pub struct RelayedPeer {
    pub link: FieldRelayLink,
    pub role: RelayRole,
    pub connected: bool,
    /// Every event the link returned, in order, until a test drains them.
    pub events: Vec<FieldRelayLinkEvent>,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct RelayFrameCounts {
    pub sealed_envelopes: u64,
    pub key_exchange_flights: u64,
    /// Sealed bodies that start with the unsealed LAN envelope version byte.
    pub sealed_bodies_looking_unsealed: u64,
}

pub struct InMemoryRelay {
    pub peers: BTreeMap<u32, RelayedPeer>,
    /// Peer id -> (role, current resume token); bindings outlive sockets.
    bindings: BTreeMap<u32, (RelayRole, String)>,
    usage: SessionUsageCounters,
    limits: SessionRelayLimits,
    resume_serial: u64,
    pub frame_counts: RelayFrameCounts,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ConnectRefusal {
    PeerIdBoundWithoutResumeToken,
}

impl InMemoryRelay {
    pub fn new(limits: SessionRelayLimits) -> Self {
        Self {
            peers: BTreeMap::new(),
            bindings: BTreeMap::new(),
            usage: SessionUsageCounters::default(),
            limits,
            resume_serial: 0,
            frame_counts: RelayFrameCounts::default(),
        }
    }

    pub fn attach(&mut self, role: RelayRole, link: FieldRelayLink) -> u32 {
        let peer_id = link.connect_parameters().peer_id;
        self.peers.insert(peer_id, RelayedPeer { link, role, connected: false, events: Vec::new() });
        self.connect(peer_id).expect("fresh peer id binds");
        peer_id
    }

    /// Lowers (or raises) the session message cap mid-test.
    pub fn set_maximum_inbound_messages_per_session(&mut self, maximum: u64) {
        self.limits.maximum_inbound_messages_per_session = maximum;
    }

    pub fn link(&self, peer_id: u32) -> &FieldRelayLink {
        &self.peers[&peer_id].link
    }

    pub fn take_events(&mut self, peer_id: u32) -> Vec<FieldRelayLinkEvent> {
        std::mem::take(&mut self.peers.get_mut(&peer_id).expect("attached").events)
    }

    fn host_peer_id(&self) -> Option<u32> {
        self.peers.iter().find(|(_, peer)| peer.connected && peer.role == RelayRole::Host).map(|(peer_id, _)| *peer_id)
    }

    fn notify_others(&mut self, except_peer_id: u32, notice: &RelayControlNotice) {
        let text = notice.to_json();
        for (peer_id, peer) in self.peers.iter_mut() {
            if *peer_id != except_peer_id && peer.connected {
                let events = peer.link.on_text_frame(text.clone());
                peer.events.extend(events);
            }
        }
    }

    pub fn connect(&mut self, peer_id: u32) -> Result<(), ConnectRefusal> {
        let host_peer_id = self.host_peer_id();
        let connected_peer_ids: Vec<u32> =
            self.peers.iter().filter(|(other_id, other)| **other_id != peer_id && other.connected).map(|(other_id, _)| *other_id).collect();
        let peer = self.peers.get_mut(&peer_id).expect("attached");
        let presented_resume = peer.link.connect_parameters().resume_token;
        if let Some((_, bound_resume)) = self.bindings.get(&peer_id) {
            if presented_resume.as_deref() != Some(bound_resume.as_str()) {
                return Err(ConnectRefusal::PeerIdBoundWithoutResumeToken);
            }
        }
        self.resume_serial += 1;
        let resume_token = format!("resume-{peer_id}-{}", self.resume_serial);
        self.bindings.insert(peer_id, (peer.role, resume_token.clone()));
        peer.connected = true;
        peer.link.on_socket_opened();
        let welcome = RelayControlNotice::Welcome {
            peer_id,
            role: peer.role,
            resume_token,
            host_peer_id: if peer.role == RelayRole::Host { Some(peer_id) } else { host_peer_id },
            usage: self.usage,
            limits: self.limits,
            connected_peer_ids: Some(connected_peer_ids),
        };
        let events = peer.link.on_text_frame(welcome.to_json());
        peer.events.extend(events);
        let role = peer.role;
        self.notify_others(peer_id, &RelayControlNotice::PeerJoined { peer_id, role });
        Ok(())
    }

    /// The socket dies (no close frame), as on a network drop.
    pub fn disconnect(&mut self, peer_id: u32, now_ms: u64) {
        let peer = self.peers.get_mut(&peer_id).expect("attached");
        peer.connected = false;
        let events = peer.link.on_socket_closed(now_ms);
        peer.events.extend(events);
        self.notify_others(peer_id, &RelayControlNotice::PeerLeft { peer_id });
    }

    /// Moves frames until no connected link has anything to send.
    pub fn pump(&mut self, now_ms: u64) {
        loop {
            let mut outbound = Vec::new();
            for (peer_id, peer) in self.peers.iter() {
                if !peer.connected {
                    continue;
                }
                while let Some(frame) = peer.link.poll_transmit(now_ms).expect("transmit") {
                    outbound.push((*peer_id, peer.role, frame));
                }
            }
            if outbound.is_empty() {
                return;
            }
            for (sender_peer_id, sender_role, frame) in outbound {
                self.route(sender_peer_id, sender_role, &frame, now_ms);
            }
        }
    }

    fn reject(&mut self, sender_peer_id: u32, notice: RelayControlNotice) {
        let peer = self.peers.get_mut(&sender_peer_id).expect("attached");
        let events = peer.link.on_text_frame(notice.to_json());
        peer.events.extend(events);
    }

    fn route(&mut self, sender_peer_id: u32, sender_role: RelayRole, frame: &[u8], now_ms: u64) {
        if let Err(reason) = self.usage.try_admit_frame(frame.len() as u64, &self.limits) {
            self.reject(sender_peer_id, RelayControlNotice::FrameRejected { reason, recipient_peer_id: None });
            return;
        }
        let header = RelayFrameHeader::decode(frame).expect("links send valid headers");
        match header.kind {
            RelayFrameKind::SealedEnvelope => {
                self.frame_counts.sealed_envelopes += 1;
                if frame.get(RELAY_FRAME_HEADER_LENGTH_BYTES) == Some(&minimappr_ffi::lan_envelope::UNSEALED_LAN_ENVELOPE_VERSION) {
                    self.frame_counts.sealed_bodies_looking_unsealed += 1;
                }
            }
            RelayFrameKind::JoinCodeKeyExchange => self.frame_counts.key_exchange_flights += 1,
        }
        let delivery = match decide_relay_delivery(sender_role, sender_peer_id, self.host_peer_id(), &header) {
            Ok(delivery) => delivery,
            Err(reason) => {
                let notice = RelayControlNotice::FrameRejected { reason, recipient_peer_id: Some(header.recipient_peer_id) };
                self.reject(sender_peer_id, notice);
                return;
            }
        };
        let recipients: Vec<u32> = match delivery {
            RelayDelivery::SinglePeer(peer_id) => vec![peer_id],
            RelayDelivery::EveryOtherPeer => self.peers.keys().copied().filter(|peer_id| *peer_id != sender_peer_id).collect(),
        };
        for recipient in recipients {
            if let Some(peer) = self.peers.get_mut(&recipient).filter(|peer| peer.connected) {
                let events = peer.link.on_binary_frame(frame.to_vec(), now_ms);
                peer.events.extend(events);
            }
        }
    }
}
