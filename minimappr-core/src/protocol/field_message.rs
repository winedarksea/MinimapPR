//! The versioned Field Mode message enum and its postcard wire framing.
//!
//! Frame = postcard(`WireHeader { major, minor, kind }`) ++ postcard(body).
//! A sealed envelope or transport frame supplies the outer length.
//!
//! Compatibility rules (postcard is not self-describing):
//! - A different `major` is rejected as `UnsupportedMajorVersion`.
//! - **Every phone in a session must run the same minor** (the same build).
//!   Hosts refuse a join whose frame header carries another minor
//!   (`peer_runs_same_protocol_minor`; the LAN device answers with
//!   `KeyExchangeFlight::Rejected` and both sides raise a notice). Mixed
//!   minors are unsupported because postcard cannot bridge them:
//!   - older → newer: postcard ignores `#[serde(default)]`, so a body
//!     missing an appended field fails to decode (`MalformedBody`);
//!   - newer → older: trailing bytes are ignored (`take_from_bytes`), but
//!     only at the end of the frame body. A field appended to a struct
//!     that sits inside a `Vec` or before other fields (`DetectionEvent`
//!     inside kind 21 `QueuedDetectionUpload`) shifts every later byte.
//! - Fields are still only *appended* within a major, so a minor bump keeps
//!   a decoder for the older layout possible if mixed builds ever matter.
//! - A field both sides of one minor may lack goes behind the whole body
//!   (`AppendedWireFields`): an older build skips the bytes, and a frame
//!   without them, or with bytes that cannot be read, reads as the field's
//!   absence.
//! - An unknown `kind` decodes to `DecodedFrame::UnknownKind` with its raw
//!   body, so hosts can log/relay it and peers keep running.
//! - Kind ids are never reused or renumbered.

use serde::{Deserialize, Serialize};

use super::detection_messages::{
    BirdEntityUpdate, CallMembership, ClipPayload, CoupleBearingRecord, ClipPayloadChunk, ClipRequest, DetectionEvent, DoaBearing,
    LocoOcclusionRequest, LocoRescoredSpecies, QueuedDetectionUpload, ReadinessAnswer,
    ReadinessQuery, SessionLabelName, TapToHearPayload, TapToHearRequest,
};
use super::mesh_messages::{
    ChirpDirectionReport, ClassificationRota, EventLogAppend, EventLogCatchUpRequest,
    HostAnnouncement, HostHandover, NodeStatusChange, SessionMemberRecord, TransportNotice,
};
use super::session_settings_messages::SessionSettings;
use super::session_messages::{
    ChirpArrivalReport, ChirpSchedule, ClockModel, GroupStatus, Heartbeat, IslandMembership,
    JoinAccepted, JoinCodeKeyExchange, JoinRequest, LayoutModel, PeopleNearbySummary,
};

pub const FIELD_PROTOCOL_MAJOR_VERSION: u16 = 1;
/// 1: `ChirpArrivalReport.reporter_attitude` appended.
/// 2: kind 34 `CoupleBearing` (two-phone cone bearing, logged).
/// 3: `DetectionEvent` anchor onset + onset list, `CoupleBearingRecord` call
///    onset + first-onset offset appended; kind 35 `CallMembership` (logged);
///    `JoinRequest.display_name` and `SessionMemberRecord.display_name`
///    appended; `NodeStatusChangeCode::ThermalRecovered` (8).
/// 4: kind 36 `SessionSettings` (logged; entry 1 of every session log);
///    `JoinRequest.available_classifier_model_ids` and
///    `SessionMemberRecord.available_classifier_model_ids` appended;
///    `Heartbeat.available_classifier_model_ids` appended. Later, readable
///    by every minor 4 build: `DetectionEvent.regionally_unlikely_in`.
pub const FIELD_PROTOCOL_MINOR_VERSION: u16 = 4;
/// Kind id of `JoinRequest` (the `field_messages!` table below), named so a
/// receiver can refuse a join by its header alone.
pub const JOIN_REQUEST_MESSAGE_KIND_ID: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireHeader {
    pub major_version: u16,
    pub minor_version: u16,
    pub message_kind_id: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldMessageDecodeError {
    MalformedHeader,
    UnsupportedMajorVersion(u16),
    MalformedBody { message_kind_id: u16 },
}

impl std::fmt::Display for FieldMessageDecodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "field message decode error: {self:?}")
    }
}

impl std::error::Error for FieldMessageDecodeError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldMessageEncodeError(pub String);

impl std::fmt::Display for FieldMessageEncodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "field message encode error: {}", self.0)
    }
}

impl std::error::Error for FieldMessageEncodeError {}

/// Result of decoding one frame.
#[derive(Debug, Clone, PartialEq)]
pub enum DecodedFrame {
    Known {
        minor_version: u16,
        message: FieldMessage,
    },
    /// Kind from a newer peer: keep the bytes, do not fail.
    UnknownKind {
        minor_version: u16,
        message_kind_id: u16,
        body: Vec<u8>,
    },
}

/// Fields a body carries behind its postcard bytes (module notes). New ones
/// go after the ones already there.
pub(super) trait AppendedWireFields {
    fn append_wire_fields(&self, frame_body: &mut Vec<u8>) -> Result<(), postcard::Error>;
    /// Bytes it cannot read leave the fields unset: a report is worth more
    /// than what a sender added to it, so they never cost the frame.
    fn read_appended_wire_fields(&mut self, trailing: &[u8]);
}

macro_rules! field_messages {
    ($( $kind_id:literal => $variant:ident($payload:ty) $(+ $appended:ident)? ),* $(,)?) => {
        /// Every Field Mode message kind.
        #[derive(Debug, Clone, PartialEq)]
        pub enum FieldMessage {
            $( $variant($payload), )*
        }

        /// All kind ids this build understands.
        pub const KNOWN_MESSAGE_KIND_IDS: &[u16] = &[$( $kind_id, )*];

        impl FieldMessage {
            pub fn message_kind_id(&self) -> u16 {
                match self {
                    $( Self::$variant(_) => $kind_id, )*
                }
            }

            fn encode_body(&self) -> Result<Vec<u8>, postcard::Error> {
                match self {
                    $( Self::$variant(body) => {
                        #[allow(unused_mut)]
                        let mut encoded = postcard::to_allocvec(body)?;
                        $( $appended::append_wire_fields(body, &mut encoded)?; )?
                        Ok(encoded)
                    } )*
                }
            }

            /// `None` for an unknown kind; other trailing bytes are ignored.
            fn decode_body(
                message_kind_id: u16,
                body: &[u8],
            ) -> Option<Result<Self, postcard::Error>> {
                match message_kind_id {
                    $( $kind_id => Some(
                        #[allow(unused_mut, unused_variables)]
                        postcard::take_from_bytes::<$payload>(body).and_then(|(mut decoded, trailing)| {
                            $( $appended::read_appended_wire_fields(&mut decoded, trailing); )?
                            Ok(Self::$variant(decoded))
                        }),
                    ), )*
                    _ => None,
                }
            }
        }
    };
}

field_messages! {
    1 => JoinRequest(JoinRequest),
    2 => JoinAccepted(JoinAccepted),
    3 => JoinCodeKeyExchange(JoinCodeKeyExchange),
    4 => ChirpSchedule(ChirpSchedule),
    5 => ChirpArrivalReport(ChirpArrivalReport),
    6 => IslandMembership(IslandMembership),
    7 => DetectionEvent(DetectionEvent) + AppendedWireFields,
    8 => ReadinessQuery(ReadinessQuery),
    9 => ReadinessAnswer(ReadinessAnswer),
    10 => DoaBearing(DoaBearing),
    11 => ClipRequest(ClipRequest),
    12 => ClipPayload(ClipPayload),
    13 => ClipPayloadChunk(ClipPayloadChunk),
    14 => LocoOcclusionRequest(LocoOcclusionRequest),
    15 => LocoRescoredSpecies(LocoRescoredSpecies),
    16 => TapToHearRequest(TapToHearRequest),
    17 => TapToHearPayload(TapToHearPayload),
    18 => LayoutModel(LayoutModel),
    19 => ClockModel(ClockModel),
    20 => BirdEntityUpdate(BirdEntityUpdate),
    21 => QueuedDetectionUpload(QueuedDetectionUpload) + AppendedWireFields,
    22 => Heartbeat(Heartbeat),
    23 => PeopleNearbySummary(PeopleNearbySummary),
    // Reserved in Phase 2 so the status UI can land without a wire change.
    24 => GroupStatus(GroupStatus),
    // W3-mesh-sim: replicated event log, host term/handover, status, rota.
    25 => EventLogAppend(EventLogAppend),
    26 => EventLogCatchUpRequest(EventLogCatchUpRequest),
    27 => HostAnnouncement(HostAnnouncement),
    28 => HostHandover(HostHandover),
    29 => SessionMemberRecord(SessionMemberRecord),
    30 => NodeStatusChange(NodeStatusChange),
    31 => ChirpDirectionReport(ChirpDirectionReport),
    32 => ClassificationRota(ClassificationRota),
    33 => TransportNotice(TransportNotice),
    // Field app skeleton A: preliminary two-phone (couple) cone bearing.
    34 => CoupleBearing(CoupleBearingRecord),
    // Field app round 2 A: which call each accepted detection joined.
    35 => CallMembership(CallMembership),
    // Field app usable R2: host-chosen chirp, Stage-1 and classifier settings.
    36 => SessionSettings(SessionSettings),
    // Field app review round 13: a label's name for phones without the model.
    37 => SessionLabelName(SessionLabelName),
}

impl FieldMessage {
    /// Encodes header + body at this build's protocol version.
    pub fn encode_frame(&self) -> Result<Vec<u8>, FieldMessageEncodeError> {
        let header = WireHeader {
            major_version: FIELD_PROTOCOL_MAJOR_VERSION,
            minor_version: FIELD_PROTOCOL_MINOR_VERSION,
            message_kind_id: self.message_kind_id(),
        };
        let mut frame = postcard::to_allocvec(&header)
            .map_err(|error| FieldMessageEncodeError(error.to_string()))?;
        frame.extend(
            self.encode_body()
                .map_err(|error| FieldMessageEncodeError(error.to_string()))?,
        );
        Ok(frame)
    }
}

/// The frame header alone, so a receiver can check the sender's version
/// before a body of another minor fails to decode.
pub fn decode_wire_header(frame: &[u8]) -> Result<WireHeader, FieldMessageDecodeError> {
    postcard::take_from_bytes::<WireHeader>(frame)
        .map(|(header, _body)| header)
        .map_err(|_| FieldMessageDecodeError::MalformedHeader)
}

/// The sender runs this build's protocol (major and minor): the only case
/// a session supports (module notes).
pub fn peer_runs_same_protocol_minor(header: &WireHeader) -> bool {
    header.major_version == FIELD_PROTOCOL_MAJOR_VERSION
        && header.minor_version == FIELD_PROTOCOL_MINOR_VERSION
}

/// Decodes one frame, tolerating unknown kinds and trailing bytes.
pub fn decode_field_message_frame(frame: &[u8]) -> Result<DecodedFrame, FieldMessageDecodeError> {
    let (header, body) = postcard::take_from_bytes::<WireHeader>(frame)
        .map_err(|_| FieldMessageDecodeError::MalformedHeader)?;
    if header.major_version != FIELD_PROTOCOL_MAJOR_VERSION {
        return Err(FieldMessageDecodeError::UnsupportedMajorVersion(
            header.major_version,
        ));
    }
    match FieldMessage::decode_body(header.message_kind_id, body) {
        Some(Ok(message)) => Ok(DecodedFrame::Known {
            minor_version: header.minor_version,
            message,
        }),
        Some(Err(_)) => Err(FieldMessageDecodeError::MalformedBody {
            message_kind_id: header.message_kind_id,
        }),
        None => Ok(DecodedFrame::UnknownKind {
            minor_version: header.minor_version,
            message_kind_id: header.message_kind_id,
            body: body.to_vec(),
        }),
    }
}
