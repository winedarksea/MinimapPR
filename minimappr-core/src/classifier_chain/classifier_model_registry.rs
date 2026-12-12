//! Which routing backends a phone can run, their wire model ids
//! (`DetectionEvent::classifier_model_id`) and their label spaces.
//!
//! Model id 3 predates the chain (BirdNET+ V3 in `field_classification`)
//! and is reused unchanged. BirdNET owns label space 0, so packed BirdNET
//! label ids equal its plain row indices and existing sessions decode the same.

use crate::field_classification::BIRDNET_V3_CLASSIFIER_MODEL_ID;

use super::classifier_chain_error::ClassifierChainError;

pub const BIRDNET_CLASSIFIER_MODEL_ID: u16 = BIRDNET_V3_CLASSIFIER_MODEL_ID;
pub const YAMNET_CLASSIFIER_MODEL_ID: u16 = 4;
pub const DRONE_HEAD_CLASSIFIER_MODEL_ID: u16 = 5;

/// A backend with an on-phone runtime (routing.py `FIELD_PHONE_BACKENDS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldPhoneClassifierBackend {
    Birdnet,
    Yamnet,
    DroneHead,
}

impl FieldPhoneClassifierBackend {
    pub const ALL: [Self; 3] = [Self::Birdnet, Self::Yamnet, Self::DroneHead];

    /// The routing JSON `backend` string.
    pub fn backend_name(self) -> &'static str {
        match self {
            Self::Birdnet => "birdnet",
            Self::Yamnet => "yamnet",
            Self::DroneHead => "drone_head",
        }
    }

    pub fn from_backend_name(backend_name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|backend| backend.backend_name() == backend_name)
    }

    pub fn classifier_model_id(self) -> u16 {
        match self {
            Self::Birdnet => BIRDNET_CLASSIFIER_MODEL_ID,
            Self::Yamnet => YAMNET_CLASSIFIER_MODEL_ID,
            Self::DroneHead => DRONE_HEAD_CLASSIFIER_MODEL_ID,
        }
    }

    pub fn from_classifier_model_id(classifier_model_id: u16) -> Result<Self, ClassifierChainError> {
        Self::ALL
            .into_iter()
            .find(|backend| backend.classifier_model_id() == classifier_model_id)
            .ok_or(ClassifierChainError::UnknownClassifierModelId { classifier_model_id })
    }

    /// High byte of a packed session label id.
    pub fn label_space(self) -> u8 {
        match self {
            Self::Birdnet => 0,
            Self::Yamnet => 1,
            Self::DroneHead => 2,
        }
    }

    pub fn from_label_space(label_space: u8) -> Result<Self, ClassifierChainError> {
        Self::ALL
            .into_iter()
            .find(|backend| backend.label_space() == label_space)
            .ok_or(ClassifierChainError::UnknownLabelSpace { label_space })
    }

    /// Embedding-only backends ride a parent's embedding frames as a chain
    /// stage and never appear in a context's `run` list.
    pub fn is_embedding_only(self) -> bool {
        matches!(self, Self::DroneHead)
    }

    /// The run backend whose embeddings an embedding-only backend reads.
    pub fn embedding_parent(self) -> Option<Self> {
        match self {
            Self::DroneHead => Some(Self::Yamnet),
            Self::Birdnet | Self::Yamnet => None,
        }
    }
}
