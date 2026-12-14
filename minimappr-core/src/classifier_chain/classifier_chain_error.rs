//! One error type for the classifier chain, so a foreign-function wrapper can
//! map it to a single error variant carrying `detail`.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum ClassifierChainError {
    /// Not JSON, or JSON whose shape does not match the routing schema.
    MalformedJson { detail: String },
    /// Well-formed JSON breaking a routing rule (same rules as the reference
    /// Python parser).
    InvalidRoutingDocument { detail: String },
    /// A phone chain needs the `field_phone` context.
    MissingFieldPhoneContext,
    /// `member_id` is not a run member or chain stage of `field_phone`.
    UnknownChainMember { member_id: String },
    UnknownClassifierModelId { classifier_model_id: u16 },
    UnknownLabelSpace { label_space: u8 },
    LabelRowOutOfRange { row: u32, maximum_row: u32 },
    /// Embedding-head frame probabilities don't match the label set.
    InvalidFrameProbabilities { detail: String },
    InvalidEmbeddingHeadLabels { detail: String },
    /// Audio conditioning input or configuration out of its domain.
    InvalidAudioConditioning { detail: String },
}

impl fmt::Display for ClassifierChainError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedJson { detail } => write!(formatter, "malformed classifier routing JSON: {detail}"),
            Self::InvalidRoutingDocument { detail } => write!(formatter, "invalid classifier routing: {detail}"),
            Self::MissingFieldPhoneContext => {
                write!(formatter, "classifier routing has no 'field_phone' context")
            }
            Self::UnknownChainMember { member_id } => {
                write!(formatter, "'{member_id}' is not a member of the field_phone chain")
            }
            Self::UnknownClassifierModelId { classifier_model_id } => {
                write!(formatter, "unknown classifier model id {classifier_model_id}")
            }
            Self::UnknownLabelSpace { label_space } => write!(formatter, "unknown label space {label_space}"),
            Self::LabelRowOutOfRange { row, maximum_row } => {
                write!(formatter, "label row {row} exceeds the maximum {maximum_row}")
            }
            Self::InvalidFrameProbabilities { detail } => write!(formatter, "invalid frame probabilities: {detail}"),
            Self::InvalidEmbeddingHeadLabels { detail } => write!(formatter, "invalid embedding head labels: {detail}"),
            Self::InvalidAudioConditioning { detail } => write!(formatter, "invalid audio conditioning: {detail}"),
        }
    }
}

impl std::error::Error for ClassifierChainError {}
