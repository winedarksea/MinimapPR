//! Session label ids: `(label_space << 24) | row`, one `u32` that names a
//! class across every classifier in a session (`SpeciesScore::label_id`).

use super::classifier_chain_error::ClassifierChainError;
use super::classifier_model_registry::FieldPhoneClassifierBackend;

/// Low bits hold the model's output row; the high byte holds the label space.
pub const SESSION_LABEL_ROW_BITS: u32 = 24;
pub const MAXIMUM_SESSION_LABEL_ROW: u32 = (1 << SESSION_LABEL_ROW_BITS) - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedSessionLabelId {
    pub classifier_model_id: u16,
    pub row: u32,
}

pub fn session_label_id(classifier_model_id: u16, row: u32) -> Result<u32, ClassifierChainError> {
    let backend = FieldPhoneClassifierBackend::from_classifier_model_id(classifier_model_id)?;
    if row > MAXIMUM_SESSION_LABEL_ROW {
        return Err(ClassifierChainError::LabelRowOutOfRange { row, maximum_row: MAXIMUM_SESSION_LABEL_ROW });
    }
    Ok((u32::from(backend.label_space()) << SESSION_LABEL_ROW_BITS) | row)
}

pub fn decode_session_label_id(label_id: u32) -> Result<DecodedSessionLabelId, ClassifierChainError> {
    // The shift leaves only the high byte, so the narrowing is lossless.
    let label_space = (label_id >> SESSION_LABEL_ROW_BITS) as u8;
    let backend = FieldPhoneClassifierBackend::from_label_space(label_space)?;
    Ok(DecodedSessionLabelId {
        classifier_model_id: backend.classifier_model_id(),
        row: label_id & MAXIMUM_SESSION_LABEL_ROW,
    })
}
