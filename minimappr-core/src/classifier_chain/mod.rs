//! Field Mode classifier chain: the server's classifier routing schema v1
//! (`minimappr/classifiers/routing.py`, `docs/classifier_routing.md`) as
//! typed Rust, plus what a phone needs to run its `field_phone` context.
//!
//! - [`routing_document`]: serde mirror of the routing JSON, with the same
//!   validation rules as the Python parser ([`parse_classifier_routing_document`]).
//! - [`field_phone_chain`]: the phone's view: default chain (BirdNET on at
//!   0.25; YAMNet + drone head present but off), member toggles, enabled
//!   members with their effective thresholds.
//! - [`classifier_model_registry`] + [`session_label_id`](mod@session_label_id): wire model ids
//!   (3 BirdNET, 4 YAMNet, 5 drone head) and `(space << 24) | row` label ids,
//!   where BirdNET's space is 0 so its existing label ids are unchanged.
//! - [`embedding_head_clip_decision`](mod@embedding_head_clip_decision) and [`bounded_rms_gain`]: exact ports of
//!   `DroneHeadClassifier`'s clip frame vote and the server's YAMNet input
//!   conditioning, checked against Python through a shared JSON fixture
//!   (`tests/fixtures/classifier_chain/`).
//!
//! Every function is pure (no I/O, no clock) so the FFI can wrap it directly.

pub mod bounded_rms_gain;
pub mod classifier_chain_error;
pub mod classifier_model_registry;
pub mod embedding_head_clip_decision;
pub mod field_phone_chain;
pub mod field_phone_chain_defaults;
pub mod routing_document;
mod routing_document_serde;
pub mod routing_document_validation;
pub mod session_label_id;

#[cfg(test)]
mod classifier_chain_fixture_tests;
#[cfg(test)]
mod field_phone_chain_tests;
#[cfg(test)]
mod routing_document_validation_tests;

pub use bounded_rms_gain::{apply_bounded_rms_gain, BoundedRmsGainConfig, BoundedRmsGainReport};
pub use classifier_chain_error::ClassifierChainError;
pub use classifier_model_registry::{
    FieldPhoneClassifierBackend, BIRDNET_CLASSIFIER_MODEL_ID, DRONE_HEAD_CLASSIFIER_MODEL_ID,
    YAMNET_CLASSIFIER_MODEL_ID,
};
pub use embedding_head_clip_decision::{
    embedding_head_clip_decision, EmbeddingHeadClipDecision, EmbeddingHeadClipDecisionConfig, EmbeddingHeadLabelSet,
};
pub use field_phone_chain::{
    default_field_phone_classifier_chain_json, set_chain_member_enabled_json, set_chain_member_min_confidence_json, ChainMemberInput,
    FieldPhoneChainMember, FieldPhoneClassifierChain,
};
pub use field_phone_chain_defaults::FieldPhoneChainDefaults;
pub use routing_document::{
    ClassifierChainStageSpec, ClassifierContextSpec, ClassifierMemberSpec, ClassifierRoutingDocument,
    ClassifierTriggerSpec, CONTEXT_FIELD_PHONE,
};
pub use routing_document_validation::parse_classifier_routing_document;
pub use session_label_id::{decode_session_label_id, session_label_id, DecodedSessionLabelId};
