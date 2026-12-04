//! Serde mirror of the classifier routing schema v1 (routing.py
//! `routing_to_dict` / `_parse_routing`). Field names and JSON shape match
//! the server byte-for-byte in meaning; unknown fields are ignored like the
//! Python parser does. Build one through
//! [`super::parse_classifier_routing_document`], which also normalizes and
//! validates; deserializing directly skips those rules.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::routing_document_serde::{
    deserialize_chain_score_weight, deserialize_label_set, deserialize_null_as_default, deserialize_version,
    routing_schema_version,
};

pub const ROUTING_SCHEMA_VERSION: u32 = 1;

pub const CONTEXT_DETECTION_TRIGGER: &str = "detection_trigger";
pub const CONTEXT_LOCALIZED_RENDER: &str = "localized_render";
pub const CONTEXT_OMNI_CONTINUOUS: &str = "omni_continuous";
/// Phone-only context: validated and served by the server, executed only on
/// Field Mode phones (routing_field_phone_context.py).
pub const CONTEXT_FIELD_PHONE: &str = "field_phone";
/// Server context for continuous-source clips (routing_continuous_clip_context.py);
/// parsed so a full server document validates on a phone.
pub const CONTEXT_CONTINUOUS_CLIP: &str = "continuous_clip";
pub const KNOWN_CONTEXTS: [&str; 5] = [
    CONTEXT_DETECTION_TRIGGER,
    CONTEXT_LOCALIZED_RENDER,
    CONTEXT_OMNI_CONTINUOUS,
    CONTEXT_FIELD_PHONE,
    CONTEXT_CONTINUOUS_CLIP,
];

/// Every server backend (routing.py `KNOWN_BACKENDS`), so a full server
/// document parses here even though phones run only a subset.
pub const KNOWN_BACKENDS: [&str; 6] = ["yamnet", "birdnet", "heuristic", "drone_head", "moonshine_stt", "t3t4_alarm"];
/// Backends valid only as `input: "embedding"` chain stages.
pub const EMBEDDING_ONLY_BACKENDS: [&str; 1] = ["drone_head"];
pub const KNOWN_TRIGGER_ACTIONS: [&str; 1] = ["speech_capture"];

pub const CHAIN_INPUT_AUDIO: &str = "audio";
pub const CHAIN_INPUT_EMBEDDING: &str = "embedding";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifierRoutingDocument {
    #[serde(default = "routing_schema_version", deserialize_with = "deserialize_version")]
    pub version: u32,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub classifiers: BTreeMap<String, ClassifierMemberSpec>,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub contexts: BTreeMap<String, ClassifierContextSpec>,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub chains: Vec<ClassifierChainStageSpec>,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub triggers: Vec<ClassifierTriggerSpec>,
}

/// One named backend instance (routing.py `ClassifierSpec`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifierMemberSpec {
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub backend: String,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub min_confidence: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_frame_fraction: Option<f64>,
    /// Drone-head gate: a positive class must beat the negative class's clip
    /// mean by this much (None = backend default 0.0 = off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambient_margin: Option<f64>,
    /// Drone-head gate: the reported clip mean must clear this floor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_mean_confidence: Option<f64>,
    /// Drone-head short-clip rule: frames a positive class must win, capped
    /// at the clip's frame count (None = backend default 1 = fraction only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_winning_frame_count: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub keep_embeddings: bool,
    /// Emit a compact JSON-safe clip embedding for server-side similarity
    /// retrieval. Omitted when false so older documents round-trip unchanged.
    #[serde(default, deserialize_with = "deserialize_null_as_default", skip_serializing_if = "std::ops::Not::not")]
    pub compact_embedding: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preprocess_profile: Option<String>,
}

/// Members that always run on one audio context (routing.py `ContextSpec`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ClassifierContextSpec {
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub run: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_rms: Option<f64>,
    /// field_phone only: threshold replacing the member's `min_confidence`.
    #[serde(default, deserialize_with = "deserialize_null_as_default", skip_serializing_if = "BTreeMap::is_empty")]
    pub member_min_confidence: BTreeMap<String, f64>,
    /// field_phone only: run members or chain ids kept configured but off.
    #[serde(default, deserialize_with = "deserialize_null_as_default", skip_serializing_if = "Vec::is_empty")]
    pub disabled_members: Vec<String>,
}

/// A stage consuming a parent member's output (routing.py `ChainSpec`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifierChainStageSpec {
    /// Names an entry in `classifiers` (which provides backend and model).
    #[serde(rename = "id", default, deserialize_with = "deserialize_null_as_default")]
    pub chain_id: String,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub after: String,
    #[serde(default = "default_chain_input", deserialize_with = "deserialize_chain_input")]
    pub input: String,
    #[serde(default, deserialize_with = "deserialize_label_set")]
    pub trigger_labels: BTreeSet<String>,
    #[serde(default, deserialize_with = "deserialize_label_set")]
    pub trigger_categories: BTreeSet<String>,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub min_confidence: f64,
    #[serde(
        default = "super::routing_document_serde::default_chain_score_weight",
        deserialize_with = "deserialize_chain_score_weight"
    )]
    pub score_weight: f64,
}

/// A side-effect hook (routing.py `TriggerSpec`). Phones never evaluate
/// triggers; they parse so a full server document round-trips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifierTriggerSpec {
    #[serde(rename = "id", default, deserialize_with = "deserialize_null_as_default")]
    pub trigger_id: String,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub on: String,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub action: String,
    #[serde(default, deserialize_with = "deserialize_label_set")]
    pub labels: BTreeSet<String>,
    #[serde(default, deserialize_with = "deserialize_null_as_default")]
    pub min_confidence: f64,
}

fn default_chain_input() -> String {
    CHAIN_INPUT_AUDIO.to_string()
}

/// routing.py: `str(item.get("input") or "audio")` — null and "" mean audio.
fn deserialize_chain_input<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let value: Option<String> = Option::deserialize(deserializer)?;
    Ok(value.filter(|text| !text.trim().is_empty()).unwrap_or_else(default_chain_input))
}
