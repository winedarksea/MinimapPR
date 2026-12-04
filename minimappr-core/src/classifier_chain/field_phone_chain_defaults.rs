//! The phone's default chain: the server's member specs for the three
//! phone-runnable backends (routing.py `default_routing`) and its
//! `field_phone` context. Thresholds live here, not inline (AGENTS.md).

use std::collections::{BTreeMap, BTreeSet};

use super::classifier_model_registry::FieldPhoneClassifierBackend;
use super::routing_document::{
    ClassifierChainStageSpec, ClassifierContextSpec, ClassifierMemberSpec, ClassifierRoutingDocument,
    CHAIN_INPUT_EMBEDDING, CONTEXT_FIELD_PHONE, ROUTING_SCHEMA_VERSION,
};

/// Member ids match the server's default routing, so a phone chain and the
/// server document name the same members.
pub const BIRDNET_MEMBER_ID: &str = "birdnet";
pub const YAMNET_MEMBER_ID: &str = "yamnet";
pub const DRONE_HEAD_MEMBER_ID: &str = "drone_head";
/// Server audio-processing profile the YAMNet member conditions its input
/// with (see `BoundedRmsGainConfig::yamnet_server_profile`).
pub const YAMNET_PREPROCESS_PROFILE: &str = "yamnet";

#[derive(Debug, Clone, PartialEq)]
pub struct FieldPhoneChainDefaults {
    /// The server's BirdNET member threshold (routing.py default 0.40).
    pub birdnet_member_min_confidence: f64,
    /// The phone's BirdNET threshold in `field_phone` (routing.py
    /// `FIELD_PHONE_BIRDNET_MIN_CONFIDENCE`): 3 s windows, re-checked by
    /// the host's cross-phone call matcher.
    pub field_phone_birdnet_min_confidence: f64,
    pub yamnet_min_confidence: f64,
    pub drone_head_min_confidence: f64,
    pub drone_head_min_frame_fraction: f64,
    /// The server's drone-head short-clip rule (routing.py
    /// `DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT`); on a phone's 3 s
    /// window (6 frames) it asks no more than the fraction does.
    pub drone_head_min_winning_frame_count: u32,
}

impl Default for FieldPhoneChainDefaults {
    fn default() -> Self {
        Self {
            birdnet_member_min_confidence: 0.40,
            field_phone_birdnet_min_confidence: 0.25,
            yamnet_min_confidence: 0.25,
            drone_head_min_confidence: 0.50,
            drone_head_min_frame_fraction: 0.2,
            drone_head_min_winning_frame_count: 2,
        }
    }
}

impl FieldPhoneChainDefaults {
    /// BirdNET on; YAMNet and the drone head configured but off. Model paths
    /// are omitted: the phone's model store resolves files per member.
    pub fn routing_document(&self) -> ClassifierRoutingDocument {
        let classifiers = BTreeMap::from([
            (
                BIRDNET_MEMBER_ID.to_string(),
                member(FieldPhoneClassifierBackend::Birdnet, self.birdnet_member_min_confidence),
            ),
            (
                YAMNET_MEMBER_ID.to_string(),
                ClassifierMemberSpec {
                    // The drone head chain reads YAMNet's embedding frames.
                    keep_embeddings: true,
                    preprocess_profile: Some(YAMNET_PREPROCESS_PROFILE.to_string()),
                    ..member(FieldPhoneClassifierBackend::Yamnet, self.yamnet_min_confidence)
                },
            ),
            (
                DRONE_HEAD_MEMBER_ID.to_string(),
                ClassifierMemberSpec {
                    min_frame_fraction: Some(self.drone_head_min_frame_fraction),
                    min_winning_frame_count: Some(self.drone_head_min_winning_frame_count),
                    ..member(FieldPhoneClassifierBackend::DroneHead, self.drone_head_min_confidence)
                },
            ),
        ]);
        let field_phone_context = ClassifierContextSpec {
            run: vec![BIRDNET_MEMBER_ID.to_string(), YAMNET_MEMBER_ID.to_string()],
            member_min_confidence: BTreeMap::from([(
                BIRDNET_MEMBER_ID.to_string(),
                self.field_phone_birdnet_min_confidence,
            )]),
            disabled_members: vec![YAMNET_MEMBER_ID.to_string(), DRONE_HEAD_MEMBER_ID.to_string()],
            ..ClassifierContextSpec::default()
        };
        ClassifierRoutingDocument {
            version: ROUTING_SCHEMA_VERSION,
            classifiers,
            contexts: BTreeMap::from([(CONTEXT_FIELD_PHONE.to_string(), field_phone_context)]),
            chains: vec![ClassifierChainStageSpec {
                chain_id: DRONE_HEAD_MEMBER_ID.to_string(),
                after: YAMNET_MEMBER_ID.to_string(),
                input: CHAIN_INPUT_EMBEDDING.to_string(),
                trigger_labels: BTreeSet::new(),
                trigger_categories: BTreeSet::new(),
                min_confidence: 0.0,
                score_weight: 1.0,
            }],
            triggers: Vec::new(),
        }
    }
}

fn member(backend: FieldPhoneClassifierBackend, min_confidence: f64) -> ClassifierMemberSpec {
    ClassifierMemberSpec {
        backend: backend.backend_name().to_string(),
        min_confidence,
        min_frame_fraction: None,
        ambient_margin: None,
        min_mean_confidence: None,
        min_winning_frame_count: None,
        keep_embeddings: false,
        compact_embedding: false,
        model_path: None,
        preprocess_profile: None,
    }
}
