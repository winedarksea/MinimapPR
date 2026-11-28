//! One error type for every fallible FFI call. Variants carry the core
//! error's `Display` text: the shell logs and surfaces it, it never branches
//! on the inner detail.

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Error)]
pub enum FieldFfiError {
    /// An argument the core would reject (wrong length, out of range).
    InvalidArgument { detail: String },
    /// Clip decimation, FLAC or container failure.
    ClipCodec { detail: String },
    /// Wire frame could not be encoded or decoded.
    ProtocolFrame { detail: String },
    /// The call needs a joined session (node created, session clock locked).
    NotInSession { detail: String },
    /// Relay link or relay HTTP failure (non-2xx carries the status and the
    /// Worker's error text; queue backpressure; key-exchange state).
    RelayLink { detail: String },
}

impl std::fmt::Display for FieldFfiError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgument { detail } => write!(formatter, "invalid argument: {detail}"),
            Self::ClipCodec { detail } => write!(formatter, "clip codec: {detail}"),
            Self::ProtocolFrame { detail } => write!(formatter, "protocol frame: {detail}"),
            Self::NotInSession { detail } => write!(formatter, "not in session: {detail}"),
            Self::RelayLink { detail } => write!(formatter, "relay link: {detail}"),
        }
    }
}

impl std::error::Error for FieldFfiError {}
