//! Inbound half of `RelayClientSession`: relay frames to events. Sealed
//! bodies are authenticated, sender-checked and de-duplicated here before
//! the session's lane decides what the plaintext is.

use minimappr_core::protocol::{decode_field_message_frame, DecodedFrame, FieldMessage, NodeId};
use minimappr_core::session_crypto::SealingError;
use minimappr_relay_wire::{decode_relay_frame, RelayFrameHeader, RelayFrameKind};

use super::{RelayClientSession, SealedPlaintextLane};
use crate::clip_chunking::ClipReassemblyProgress;
use crate::relay_client_events::RelayClientEvent;
use crate::tunnelled_envelope_lane::is_whole_phone_app_envelope;

impl RelayClientSession {
    pub fn on_binary_frame(&mut self, frame: &[u8], now_milliseconds: u64) {
        self.inbound_statistics.frames_received += 1;
        let Ok((header, body)) = decode_relay_frame(frame) else {
            self.inbound_statistics.malformed_relay_frames += 1;
            return;
        };
        match header.kind {
            RelayFrameKind::JoinCodeKeyExchange => self.on_key_exchange_body(&header, body),
            RelayFrameKind::SealedEnvelope => self.on_sealed_body(&header, body, now_milliseconds),
        }
    }

    fn on_key_exchange_body(&mut self, header: &RelayFrameHeader, body: &[u8]) {
        match decode_field_message_frame(body) {
            Ok(DecodedFrame::Known {
                message: FieldMessage::JoinCodeKeyExchange(exchange),
                ..
            }) => self
                .pending_events
                .push_back(RelayClientEvent::KeyExchangeFlightReceived {
                    sender_peer_id: header.sender_peer_id,
                    exchange,
                }),
            // Only key-exchange flights may travel unsealed; anything else
            // in this lane is a relay or attacker injection.
            _ => self.inbound_statistics.undecodable_field_frames += 1,
        }
    }

    fn on_sealed_body(&mut self, header: &RelayFrameHeader, body: &[u8], now_milliseconds: u64) {
        let Some(sealer) = self.sealer.as_ref() else {
            self.inbound_statistics.sealed_frames_before_session_key += 1;
            return;
        };
        // The AAD stops the relay editing routing, not mis-delivering or
        // reflecting authentic envelopes; the core check covers both.
        let (routing, plaintext) =
            match sealer.open_addressed_to_local_node(body, NodeId(self.local_peer_id)) {
                Ok(opened) => opened,
                Err(SealingError::NotAddressedToLocalNode) => {
                    self.inbound_statistics.misaddressed_envelopes += 1;
                    return;
                }
                Err(SealingError::ReflectedOwnMessage) => {
                    self.inbound_statistics.reflected_own_envelopes += 1;
                    return;
                }
                Err(_) => {
                    self.inbound_statistics.authentication_failures += 1;
                    return;
                }
            };
        if routing.sender_node_id.0 != header.sender_peer_id {
            self.inbound_statistics.sender_mismatches += 1;
            return;
        }
        if !self
            .replay_window
            .accept(routing.sender_node_id, routing.sender_sequence)
        {
            self.inbound_statistics.replays_dropped += 1;
            return;
        }
        match self.sealed_plaintext_lane {
            // A phone app in a browser's session: reported as what it is, not
            // as a message of some unknown kind.
            SealedPlaintextLane::FieldMessageFrames if is_whole_phone_app_envelope(&plaintext) => {
                self.deliver_tunnelled_plaintext(routing.sender_node_id, &plaintext, now_milliseconds)
            }
            SealedPlaintextLane::FieldMessageFrames => {
                self.deliver_plaintext_frame(routing.sender_node_id, &plaintext, now_milliseconds, true)
            }
            SealedPlaintextLane::TunnelledEnvelopes => {
                self.deliver_tunnelled_plaintext(routing.sender_node_id, &plaintext, now_milliseconds)
            }
        }
    }

    fn deliver_plaintext_frame(
        &mut self,
        sender: NodeId,
        plaintext_field_frame: &[u8],
        now_milliseconds: u64,
        chunks_allowed: bool,
    ) {
        match decode_field_message_frame(plaintext_field_frame) {
            Ok(DecodedFrame::Known {
                message: FieldMessage::ClipPayloadChunk(chunk),
                ..
            }) if chunks_allowed => {
                match self.reassembler.accept_chunk(sender, chunk, now_milliseconds) {
                    Ok(ClipReassemblyProgress::Complete(payload_frame)) => {
                        // A reassembled frame may not itself be a chunk.
                        self.deliver_plaintext_frame(sender, &payload_frame, now_milliseconds, false);
                    }
                    Ok(_) => {}
                    Err(_) => self.inbound_statistics.clip_chunks_rejected += 1,
                }
            }
            Ok(DecodedFrame::Known { message, .. }) => self
                .pending_events
                .push_back(RelayClientEvent::MessageReceived { sender, message }),
            Ok(DecodedFrame::UnknownKind {
                message_kind_id, ..
            }) => self
                .pending_events
                .push_back(RelayClientEvent::UnknownMessageKindReceived {
                    sender,
                    message_kind_id,
                }),
            Err(_) => self.inbound_statistics.undecodable_field_frames += 1,
        }
    }
}
