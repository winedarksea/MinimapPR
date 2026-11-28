//! Field Mode wire protocol: one versioned message enum, postcard-encoded,
//! sealed by `session_crypto` before it reaches an untrusted relay.
//!
//! A minor bump needs the same build on every phone in a session: postcard
//! does not apply `#[serde(default)]`, so bodies of different minors do not
//! decode reliably in either direction (`field_message` module notes).

pub mod detection_messages;
pub mod field_message;
pub mod mesh_messages;
pub mod session_messages;
pub mod session_settings_messages;
pub mod wire_codes;

pub use field_message::{
    decode_field_message_frame, decode_wire_header, peer_runs_same_protocol_minor, DecodedFrame, FieldMessage, FieldMessageDecodeError,
    FieldMessageEncodeError, WireHeader, FIELD_PROTOCOL_MAJOR_VERSION,
    FIELD_PROTOCOL_MINOR_VERSION, JOIN_REQUEST_MESSAGE_KIND_ID, KNOWN_MESSAGE_KIND_IDS,
};
pub use wire_codes::{NodeId, SessionId};
