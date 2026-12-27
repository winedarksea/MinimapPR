//! The phone's classifier chain across the FFI (v6): the shared routing
//! schema's `field_phone` context (`minimappr_core::classifier_chain`),
//! member toggles, the session members a host publishes, the drone head's
//! clip decision and session label ids. Errors carry the core's text as
//! `InvalidArgument`.

use minimappr_core::classifier_chain::{
    self as chain, ChainMemberInput, ClassifierChainError, EmbeddingHeadClipDecisionConfig, EmbeddingHeadLabelSet,
    FieldPhoneChainDefaults, FieldPhoneChainMember, FieldPhoneClassifierBackend, FieldPhoneClassifierChain,
};

use crate::error::FieldFfiError;
use crate::mesh_device_session_settings::FieldSessionClassifierMember;

fn chain_error(error: ClassifierChainError) -> FieldFfiError {
    FieldFfiError::InvalidArgument { detail: error.to_string() }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FieldClassifierBackend {
    Birdnet,
    Yamnet,
    DroneHead,
}

impl From<FieldPhoneClassifierBackend> for FieldClassifierBackend {
    fn from(backend: FieldPhoneClassifierBackend) -> Self {
        match backend {
            FieldPhoneClassifierBackend::Birdnet => Self::Birdnet,
            FieldPhoneClassifierBackend::Yamnet => Self::Yamnet,
            FieldPhoneClassifierBackend::DroneHead => Self::DroneHead,
        }
    }
}

/// One chain member as the Settings screen and the chain runtime see it.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldChainMember {
    pub member_id: String,
    pub backend: FieldClassifierBackend,
    pub classifier_model_id: u16,
    /// Chain stages: the run member whose output this stage reads.
    pub parent_member_id: Option<String>,
    /// True for a stage that reads its parent's embeddings (drone head).
    pub reads_parent_embeddings: bool,
    /// The member's own switch.
    pub switched_on: bool,
    /// Switched on and, for a chain stage, its parent too.
    pub enabled: bool,
    pub min_confidence: f64,
    pub min_frame_fraction: Option<f64>,
    pub ambient_margin: Option<f64>,
    pub min_mean_confidence: Option<f64>,
    /// Embedding heads: frames the winning class must win.
    #[uniffi(default = None)]
    pub min_winning_frame_count: Option<u32>,
    /// Input conditioning profile (`yamnet` = bounded RMS gain).
    pub preprocess_profile: Option<String>,
}

impl From<FieldPhoneChainMember> for FieldChainMember {
    fn from(member: FieldPhoneChainMember) -> Self {
        Self {
            member_id: member.member_id,
            backend: member.backend.into(),
            classifier_model_id: member.classifier_model_id,
            parent_member_id: member.parent_member_id,
            reads_parent_embeddings: member.input == ChainMemberInput::Embedding,
            switched_on: member.switched_on,
            enabled: member.enabled,
            min_confidence: member.min_confidence,
            min_frame_fraction: member.min_frame_fraction,
            ambient_margin: member.ambient_margin,
            min_mean_confidence: member.min_mean_confidence,
            min_winning_frame_count: member.min_winning_frame_count,
            preprocess_profile: member.preprocess_profile,
        }
    }
}

/// A validated chain: its canonical JSON (what to store) and members.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldPhoneClassifierChainView {
    pub chain_json: String,
    /// Run order, each run member followed by its chain stages.
    pub members: Vec<FieldChainMember>,
}

/// Embedding-head gates; `None` takes `DroneHeadClassifier`'s defaults,
/// except the winning-frame count, whose default is the server's routed
/// drone-head default (2), not the bare classifier's 1.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FieldEmbeddingHeadGates {
    pub min_confidence: f64,
    pub min_frame_fraction: Option<f64>,
    pub ambient_margin: Option<f64>,
    pub min_mean_confidence: Option<f64>,
    /// The session member's `min_winning_frame_count`.
    #[uniffi(default = None)]
    pub min_winning_frame_count: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldEmbeddingHeadClipDecision {
    /// Winning label, or `"unknown"` when no positive class qualifies.
    pub label: String,
    pub winner_label_index: Option<u32>,
    /// The winner's clip-mean probability (0 when unknown).
    pub confidence: f64,
    pub clip_max: Vec<f32>,
    pub clip_mean: Vec<f32>,
    /// Per label; `None` for the negative class.
    pub frame_fractions: Vec<Option<f64>>,
    pub frame_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FieldDecodedSessionLabelId {
    pub classifier_model_id: u16,
    pub row: u32,
}

/// The enabled members' session records, in chain order.
pub(crate) fn session_members_of(chain: &FieldPhoneClassifierChain) -> Vec<FieldSessionClassifierMember> {
    // The wire carries f32 thresholds: ample for probabilities in [0, 1].
    chain
        .enabled_members()
        .into_iter()
        .map(|member| FieldSessionClassifierMember {
            classifier_model_id: member.classifier_model_id,
            min_confidence: member.min_confidence as f32,
            min_frame_fraction: member.min_frame_fraction.map(|value| value as f32),
            ambient_margin: member.ambient_margin.map(|value| value as f32),
            min_mean_confidence: member.min_mean_confidence.map(|value| value as f32),
            min_winning_frame_count: member.min_winning_frame_count,
        })
        .collect()
}

/// What a host publishes when the shell passes no members.
pub(crate) fn default_session_classifier_members() -> Vec<FieldSessionClassifierMember> {
    session_members_of(&FieldPhoneClassifierChain::default_chain())
}

#[uniffi::export]
pub fn default_field_phone_classifier_chain_json() -> String {
    chain::default_field_phone_classifier_chain_json()
}

/// Accepts a phone chain or a full server routing document with a
/// `field_phone` context.
#[uniffi::export]
pub fn parse_field_phone_classifier_chain(chain_json: String) -> Result<FieldPhoneClassifierChainView, FieldFfiError> {
    let parsed = FieldPhoneClassifierChain::from_json(&chain_json).map_err(chain_error)?;
    Ok(FieldPhoneClassifierChainView {
        chain_json: parsed.to_json(),
        members: parsed.members().into_iter().map(FieldChainMember::from).collect(),
    })
}

/// Flips one member's own switch; returns the updated chain JSON.
#[uniffi::export]
pub fn set_chain_member_enabled(chain_json: String, member_id: String, enabled: bool) -> Result<String, FieldFfiError> {
    chain::set_chain_member_enabled_json(&chain_json, &member_id, enabled).map_err(chain_error)
}

/// Sets one member's phone confidence threshold; returns the updated chain JSON.
#[uniffi::export]
pub fn set_chain_member_min_confidence(
    chain_json: String,
    member_id: String,
    min_confidence: f64,
) -> Result<String, FieldFfiError> {
    chain::set_chain_member_min_confidence_json(&chain_json, &member_id, min_confidence).map_err(chain_error)
}

/// The chain's enabled members as the host's `session_classifier_members`.
#[uniffi::export]
pub fn field_phone_chain_session_members(chain_json: String) -> Result<Vec<FieldSessionClassifierMember>, FieldFfiError> {
    Ok(session_members_of(&FieldPhoneClassifierChain::from_json(&chain_json).map_err(chain_error)?))
}

/// Drone-head clip decision from row-major `[frames, labels]` softmax rows
/// (`labels` and `negative_label` from the model's metadata).
#[uniffi::export]
pub fn embedding_head_clip_decision(
    frame_probabilities: Vec<f32>,
    labels: Vec<String>,
    negative_label: Option<String>,
    gates: FieldEmbeddingHeadGates,
) -> Result<FieldEmbeddingHeadClipDecision, FieldFfiError> {
    if gates.min_winning_frame_count == Some(0) {
        return Err(FieldFfiError::InvalidArgument { detail: "min_winning_frame_count must be at least 1".into() });
    }
    let label_set = EmbeddingHeadLabelSet::resolve(labels, negative_label.as_deref()).map_err(chain_error)?;
    let defaults = EmbeddingHeadClipDecisionConfig::default();
    let config = EmbeddingHeadClipDecisionConfig {
        min_confidence: gates.min_confidence,
        min_frame_fraction: gates.min_frame_fraction.unwrap_or(defaults.min_frame_fraction),
        ambient_margin: gates.ambient_margin.unwrap_or(defaults.ambient_margin),
        min_mean_confidence: gates.min_mean_confidence.unwrap_or(defaults.min_mean_confidence),
        min_winning_frame_count: gates
            .min_winning_frame_count
            .unwrap_or(FieldPhoneChainDefaults::default().drone_head_min_winning_frame_count),
    };
    let decision = chain::embedding_head_clip_decision(&frame_probabilities, &label_set, &config).map_err(chain_error)?;
    Ok(FieldEmbeddingHeadClipDecision {
        label: decision.label,
        winner_label_index: decision.winner_label_index.map(|index| index as u32),
        confidence: decision.confidence,
        clip_max: decision.clip_max,
        clip_mean: decision.clip_mean,
        frame_fractions: decision.frame_fractions,
        frame_count: decision.frame_count as u32,
    })
}

/// `(label_space << 24) | row`; BirdNET (model 3) ids equal their row.
#[uniffi::export]
pub fn session_label_id(classifier_model_id: u16, row: u32) -> Result<u32, FieldFfiError> {
    chain::session_label_id(classifier_model_id, row).map_err(chain_error)
}

/// `session_label_id` of every row in one call: a phone needs about 0.1 ms
/// for each call, so 0.8 s for the thousands of species unlikely in a region.
#[uniffi::export]
pub fn session_label_ids(classifier_model_id: u16, rows: Vec<u32>) -> Result<Vec<u32>, FieldFfiError> {
    rows.into_iter().map(|row| session_label_id(classifier_model_id, row)).collect()
}

#[uniffi::export]
pub fn decode_session_label_id(label_id: u32) -> Result<FieldDecodedSessionLabelId, FieldFfiError> {
    let decoded = chain::decode_session_label_id(label_id).map_err(chain_error)?;
    Ok(FieldDecodedSessionLabelId { classifier_model_id: decoded.classifier_model_id, row: decoded.row })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_chain_publishes_birdnet_only_at_the_phone_threshold() {
        let members = default_session_classifier_members();
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].classifier_model_id, 3);
        assert!((members[0].min_confidence - 0.25).abs() < 1e-6);
    }

    #[test]
    fn enabling_drone_detection_publishes_yamnet_then_the_drone_head() {
        let json = default_field_phone_classifier_chain_json();
        let json = set_chain_member_enabled(json, "yamnet".into(), true).unwrap();
        let json = set_chain_member_enabled(json, "drone_head".into(), true).unwrap();
        let ids: Vec<u16> = field_phone_chain_session_members(json.clone()).unwrap().iter().map(|member| member.classifier_model_id).collect();
        assert_eq!(ids, vec![3, 4, 5]);
        let view = parse_field_phone_classifier_chain(json).unwrap();
        let drone = view.members.iter().find(|member| member.member_id == "drone_head").unwrap();
        assert!(drone.enabled && drone.reads_parent_embeddings);
        assert_eq!(drone.parent_member_id.as_deref(), Some("yamnet"));
    }

    #[test]
    fn errors_carry_the_core_text() {
        let error = set_chain_member_enabled(default_field_phone_classifier_chain_json(), "owl".into(), true).unwrap_err();
        assert!(matches!(error, FieldFfiError::InvalidArgument { ref detail } if detail.contains("owl")));
        assert!(parse_field_phone_classifier_chain("{".into()).is_err());
    }

    #[test]
    fn label_ids_round_trip() {
        let id = session_label_id(4, 137).unwrap();
        assert_eq!(id, (1 << 24) | 137);
        assert_eq!(decode_session_label_id(id).unwrap(), FieldDecodedSessionLabelId { classifier_model_id: 4, row: 137 });
        assert_eq!(session_label_id(3, 811).unwrap(), 811);
        assert_eq!(session_label_ids(4, vec![137, 0]).unwrap(), vec![id, 1 << 24]);
        assert!(session_label_ids(4, vec![137, 1 << 24]).is_err());
    }

    #[test]
    fn drone_head_decision_wraps_the_frame_vote() {
        let labels = vec!["ambient".to_string(), "drone".to_string(), "aircraft".to_string()];
        let frames = vec![0.1, 0.8, 0.1, 0.2, 0.7, 0.1];
        let gates = FieldEmbeddingHeadGates { min_confidence: 0.5, min_frame_fraction: None, ambient_margin: None, min_mean_confidence: None, min_winning_frame_count: None };
        let decision = embedding_head_clip_decision(frames, labels, None, gates).unwrap();
        assert_eq!((decision.label.as_str(), decision.winner_label_index, decision.frame_count), ("drone", Some(1), 2));
    }

    #[test]
    fn the_drone_head_publishes_and_applies_the_servers_winning_frame_count() {
        let json = set_chain_member_enabled(default_field_phone_classifier_chain_json(), "yamnet".into(), true).unwrap();
        let json = set_chain_member_enabled(json, "drone_head".into(), true).unwrap();
        let members = field_phone_chain_session_members(json).unwrap();
        let drone_head = members.iter().find(|member| member.classifier_model_id == 5).expect("drone head published");
        assert_eq!(drone_head.min_winning_frame_count, Some(2));

        // One drone frame in six clears the 0.1 fraction but not two frames.
        let labels = vec!["ambient".to_string(), "drone".to_string()];
        let mut frames = vec![0.2, 0.8];
        for _ in 1..6 {
            frames.extend([0.9, 0.1]);
        }
        let gates = |min_winning_frame_count| FieldEmbeddingHeadGates {
            min_confidence: 0.5,
            min_frame_fraction: Some(0.1),
            ambient_margin: None,
            min_mean_confidence: None,
            min_winning_frame_count,
        };
        let session_count = embedding_head_clip_decision(frames.clone(), labels.clone(), None, gates(drone_head.min_winning_frame_count)).unwrap();
        assert_eq!(session_count.label, "unknown");
        let unset = embedding_head_clip_decision(frames.clone(), labels.clone(), None, gates(None)).unwrap();
        assert_eq!(unset.label, "unknown", "unset takes the server default of 2, not 1");
        let one_frame = embedding_head_clip_decision(frames.clone(), labels.clone(), None, gates(Some(1))).unwrap();
        assert_eq!(one_frame.label, "drone");
        assert!(embedding_head_clip_decision(frames, labels, None, gates(Some(0))).is_err(), "zero frames is refused, not clamped");
    }
}
