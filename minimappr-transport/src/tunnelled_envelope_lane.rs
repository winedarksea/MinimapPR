//! Tunnelled-envelope lane: the sealed relay plaintext is an opaque
//! application envelope (the phone app's LAN envelope), not a `FieldMessage`
//! frame, so a relayed phone runs the exact same envelope handling as on the
//! LAN and the relay stays a dumb sealed pipe.
//!
//! Sealed plaintext layout (first byte is the lane tag):
//! - `[TAG_WHOLE_ENVELOPE][envelope bytes]`: small envelopes, control priority.
//! - `[TAG_ENVELOPE_CHUNK][transfer_id u32][chunk_index u16][chunk_count u16][bytes]`
//!   (little-endian): one slice of a large or bulk envelope, scheduled below
//!   control frames and abandoned when late, exactly like relay clips.
//!
//! The chunk header carries no node id: the authenticated relay sender is
//! the only sender a chunk can belong to. The layout does not depend on the
//! Field protocol minor, so the tunnel never needs a wire bump of its own.

use minimappr_core::protocol::detection_messages::ClipPayloadChunk;
use minimappr_core::protocol::{decode_field_message_frame, NodeId};
use minimappr_relay_wire::RelayFrameKind;

use crate::clip_chunking::{split_payload_frame_into_chunks, ClipReassemblyProgress};
use crate::outbound_scheduler::QueuedControlFrame;
use crate::relay_client_events::{RelayClientError, RelayClientEvent};
use crate::relay_client_session::{RelayClientSession, SealedPlaintextLane};

const TAG_WHOLE_ENVELOPE: u8 = 1;
const TAG_ENVELOPE_CHUNK: u8 = 2;
const TAG_LENGTH_BYTES: usize = 1;
/// The phone app's envelopes all start with this (`minimappr_ffi::lan_envelope`
/// uses this constant).
pub const PHONE_APP_ENVELOPE_FIRST_BYTE: u8 = 0x80;
const CHUNK_HEADER_LENGTH_BYTES: usize = TAG_LENGTH_BYTES + 4 + 2 + 2;

/// How one envelope is queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TunnelledEnvelopeDelivery {
    /// One sealed frame at control priority (never abandoned).
    Control,
    /// Chunked below control traffic; dropped if not fully sent in time.
    Chunked { abandon_after_milliseconds: u64 },
}

/// A decoded tunnel plaintext.
#[derive(Debug, Clone, PartialEq)]
pub enum TunnelledPlaintext {
    WholeEnvelope(Vec<u8>),
    EnvelopeChunk(ClipPayloadChunk),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TunnelledPlaintextDecodeError {
    Empty,
    UnknownTag(u8),
    TruncatedChunkHeader,
}

pub fn encode_whole_envelope_plaintext(envelope: &[u8]) -> Vec<u8> {
    let mut plaintext = Vec::with_capacity(TAG_LENGTH_BYTES + envelope.len());
    plaintext.push(TAG_WHOLE_ENVELOPE);
    plaintext.extend_from_slice(envelope);
    plaintext
}

pub fn encode_envelope_chunk_plaintext(chunk: &ClipPayloadChunk) -> Vec<u8> {
    let mut plaintext = Vec::with_capacity(CHUNK_HEADER_LENGTH_BYTES + chunk.chunk_bytes.len());
    plaintext.push(TAG_ENVELOPE_CHUNK);
    plaintext.extend_from_slice(&chunk.request_id.to_le_bytes());
    plaintext.extend_from_slice(&chunk.chunk_index.to_le_bytes());
    plaintext.extend_from_slice(&chunk.chunk_count.to_le_bytes());
    plaintext.extend_from_slice(&chunk.chunk_bytes);
    plaintext
}

/// Whether a peer on the field-message lane was sent a phone app envelope.
/// Unambiguous: read as a `FieldMessage` frame, these two bytes are protocol
/// 1 with a minor version of 128 or more.
pub(crate) fn is_whole_phone_app_envelope(plaintext: &[u8]) -> bool {
    plaintext.starts_with(&[TAG_WHOLE_ENVELOPE, PHONE_APP_ENVELOPE_FIRST_BYTE])
}

/// The other way round: whether a peer on the tunnelled lane was sent a
/// `FieldMessage` frame, that is, by the Field web page. Everything the app
/// sends is ruled out by its lane tag first, whatever else its bytes may read
/// as: a chunk carries audio, and a frame begins with the protocol's major
/// version, so another version would make some chunks look like frames.
fn is_field_message_frame(plaintext: &[u8]) -> bool {
    !is_from_the_phone_app(plaintext) && decode_field_message_frame(plaintext).is_ok()
}

/// A page's frame has the whole-envelope tag as its first byte too (major
/// version 1), so that tag counts only together with the envelope's own.
fn is_from_the_phone_app(plaintext: &[u8]) -> bool {
    plaintext.first() == Some(&TAG_ENVELOPE_CHUNK) || is_whole_phone_app_envelope(plaintext)
}

/// `authenticated_sender` becomes the chunk's node id (see module notes).
pub fn decode_tunnelled_plaintext(
    plaintext: &[u8],
    authenticated_sender: NodeId,
) -> Result<TunnelledPlaintext, TunnelledPlaintextDecodeError> {
    let (&tag, body) = plaintext.split_first().ok_or(TunnelledPlaintextDecodeError::Empty)?;
    match tag {
        TAG_WHOLE_ENVELOPE => Ok(TunnelledPlaintext::WholeEnvelope(body.to_vec())),
        TAG_ENVELOPE_CHUNK => {
            if plaintext.len() < CHUNK_HEADER_LENGTH_BYTES {
                return Err(TunnelledPlaintextDecodeError::TruncatedChunkHeader);
            }
            Ok(TunnelledPlaintext::EnvelopeChunk(ClipPayloadChunk {
                request_id: u32::from_le_bytes(body[0..4].try_into().expect("4-byte slice")),
                node_id: authenticated_sender,
                chunk_index: u16::from_le_bytes([body[4], body[5]]),
                chunk_count: u16::from_le_bytes([body[6], body[7]]),
                chunk_bytes: body[8..].to_vec(),
            }))
        }
        other => Err(TunnelledPlaintextDecodeError::UnknownTag(other)),
    }
}

impl RelayClientSession {
    /// Queues one opaque envelope (tunnelled lane only). `recipient_peer_id`
    /// may be `BROADCAST_PEER_ID`.
    pub fn send_tunnelled_envelope(
        &mut self,
        recipient_peer_id: u32,
        envelope: &[u8],
        delivery: TunnelledEnvelopeDelivery,
        now_milliseconds: u64,
    ) -> Result<(), RelayClientError> {
        if self.sealed_plaintext_lane() != SealedPlaintextLane::TunnelledEnvelopes {
            return Err(RelayClientError::WrongSealedPlaintextLane);
        }
        if !self.has_session_key() {
            return Err(RelayClientError::NoSessionKeyYet);
        }
        match delivery {
            TunnelledEnvelopeDelivery::Control => {
                self.scheduler_mut().enqueue_control(QueuedControlFrame {
                    recipient_peer_id,
                    relay_frame_kind: RelayFrameKind::SealedEnvelope,
                    plaintext_field_frame: encode_whole_envelope_plaintext(envelope),
                })?;
            }
            TunnelledEnvelopeDelivery::Chunked { abandon_after_milliseconds } => {
                let transfer_id = self.take_tunnelled_transfer_id();
                let chunks = split_payload_frame_into_chunks(
                    transfer_id,
                    NodeId(self.local_peer_id()),
                    envelope,
                    self.config().clip_chunk_body_bytes,
                )?;
                self.scheduler_mut().enqueue_clip(
                    recipient_peer_id,
                    chunks,
                    // Saturating: a shell passing u64::MAX for "never" must
                    // not wrap to an already-past deadline (or panic in debug).
                    now_milliseconds.saturating_add(abandon_after_milliseconds),
                )?;
            }
        }
        Ok(())
    }

    /// Inbound half: a whole envelope is delivered at once, chunks once the
    /// transfer is complete (duplicates after a resend are ignored).
    pub(crate) fn deliver_tunnelled_plaintext(&mut self, sender: NodeId, plaintext: &[u8], now_milliseconds: u64) {
        if self.sealed_plaintext_lane() == SealedPlaintextLane::TunnelledEnvelopes && is_field_message_frame(plaintext) {
            self.push_event(RelayClientEvent::FieldMessagePeerHeard { sender });
            return;
        }
        match decode_tunnelled_plaintext(plaintext, sender) {
            Ok(TunnelledPlaintext::WholeEnvelope(envelope)) => {
                self.push_event(RelayClientEvent::TunnelledEnvelopeReceived { sender, envelope })
            }
            Ok(TunnelledPlaintext::EnvelopeChunk(chunk)) => {
                match self.reassembler_mut().accept_chunk(sender, chunk, now_milliseconds) {
                    Ok(ClipReassemblyProgress::Complete(envelope)) => {
                        self.push_event(RelayClientEvent::TunnelledEnvelopeReceived { sender, envelope })
                    }
                    Ok(_) => {}
                    Err(_) => self.inbound_statistics_mut().clip_chunks_rejected += 1,
                }
            }
            Err(_) => self.inbound_statistics_mut().undecodable_field_frames += 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use minimappr_core::protocol::{FieldMessage, FIELD_PROTOCOL_MAJOR_VERSION};

    use super::*;

    #[test]
    fn whole_and_chunk_plaintexts_round_trip() {
        let sender = NodeId(42);
        let whole = encode_whole_envelope_plaintext(&[0x80, 1, 2]);
        assert_eq!(
            decode_tunnelled_plaintext(&whole, sender),
            Ok(TunnelledPlaintext::WholeEnvelope(vec![0x80, 1, 2]))
        );
        let chunk = ClipPayloadChunk { request_id: 9, node_id: sender, chunk_index: 2, chunk_count: 5, chunk_bytes: vec![7; 10] };
        let encoded = encode_envelope_chunk_plaintext(&chunk);
        assert_eq!(decode_tunnelled_plaintext(&encoded, sender), Ok(TunnelledPlaintext::EnvelopeChunk(chunk)));
    }

    /// Holds for any protocol version: only the app's own tags are looked at.
    #[test]
    fn nothing_the_phone_app_sends_is_taken_for_a_page() {
        assert!(is_from_the_phone_app(&encode_whole_envelope_plaintext(&[PHONE_APP_ENVELOPE_FIRST_BYTE, 1, 2])));
        let chunk = ClipPayloadChunk { request_id: 9, node_id: NodeId(42), chunk_index: 0, chunk_count: 1, chunk_bytes: vec![7; 10] };
        let page_frame = FieldMessage::ClipPayloadChunk(chunk).encode_frame().unwrap();
        assert!(is_field_message_frame(&page_frame));
        // A chunk with the bytes a page's frame would have in major version 2.
        let mut chunk_like_a_frame = page_frame;
        chunk_like_a_frame[0] = TAG_ENVELOPE_CHUNK;
        assert!(is_from_the_phone_app(&chunk_like_a_frame) && !is_field_message_frame(&chunk_like_a_frame));
    }

    /// Fails on a version bump: the page's frames would then begin with the
    /// chunk tag, so pages need another mark before the bump can ship.
    #[test]
    fn a_page_frame_does_not_begin_with_the_chunk_tag() {
        assert_ne!(FIELD_PROTOCOL_MAJOR_VERSION.to_le_bytes()[0], TAG_ENVELOPE_CHUNK);
    }

    #[test]
    fn malformed_plaintexts_are_errors() {
        assert_eq!(decode_tunnelled_plaintext(&[], NodeId(1)), Err(TunnelledPlaintextDecodeError::Empty));
        assert_eq!(decode_tunnelled_plaintext(&[9, 1], NodeId(1)), Err(TunnelledPlaintextDecodeError::UnknownTag(9)));
        assert_eq!(
            decode_tunnelled_plaintext(&[TAG_ENVELOPE_CHUNK, 1, 2], NodeId(1)),
            Err(TunnelledPlaintextDecodeError::TruncatedChunkHeader)
        );
    }
}
