//! Wire protocol of the Field Mode phone mesh: one versioned message enum,
//! postcard-encoded, sealed by [`crate::session_crypto`] before it reaches an
//! untrusted relay.
//!
//! Available with the default-on `field-mode` feature.
//!
//! A minor-version bump needs the same build on every phone in a session:
//! postcard does not apply `#[serde(default)]`, so message bodies of different
//! minor versions do not decode reliably in either direction (see the
//! `field_message` module notes).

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
