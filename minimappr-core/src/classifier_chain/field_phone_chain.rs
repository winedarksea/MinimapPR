//! A phone's classifier chain: a validated routing document read through
//! its `field_phone` context. Members are the context's run entries, each
//! followed by the chain stages attached directly after it (the server's
//! one-level chain semantics). A member is *enabled* when neither it nor its
//! parent is in `disabled_members`, so switching YAMNet off also stops the
//! drone head that rides its embeddings, without losing the drone head's own
//! switch.

use super::classifier_chain_error::ClassifierChainError;
use super::classifier_model_registry::FieldPhoneClassifierBackend;
use super::embedding_head_clip_decision::EmbeddingHeadClipDecisionConfig;
use super::field_phone_chain_defaults::FieldPhoneChainDefaults;
use super::routing_document::{
    ClassifierContextSpec, ClassifierMemberSpec, ClassifierRoutingDocument, CHAIN_INPUT_EMBEDDING, CONTEXT_FIELD_PHONE,
};
use super::routing_document_validation::{normalize_and_validate_routing_document, parse_classifier_routing_document};

/// What a member consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainMemberInput {
    /// Window audio (run members, and audio chain stages after a parent).
    Audio,
    /// The parent's per-frame embeddings (drone head after YAMNet).
    Embedding,
}

/// One member as the phone runtime and Settings screen see it.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldPhoneChainMember {
    pub member_id: String,
    pub backend: FieldPhoneClassifierBackend,
    pub classifier_model_id: u16,
    /// Set for chain stages: the run member whose output this stage reads.
    pub parent_member_id: Option<String>,
    pub input: ChainMemberInput,
    /// The member's own switch (absent from `disabled_members`).
    pub switched_on: bool,
    /// Switched on and, for a chain stage, its parent is switched on too.
    pub enabled: bool,
    /// `field_phone.member_min_confidence[member_id]`, else the member's.
    pub min_confidence: f64,
    pub min_frame_fraction: Option<f64>,
    pub ambient_margin: Option<f64>,
    pub min_mean_confidence: Option<f64>,
    pub min_winning_frame_count: Option<u32>,
    pub keep_embeddings: bool,
    pub preprocess_profile: Option<String>,
}

impl FieldPhoneChainMember {
    /// Clip frame-vote gates for an embedding head; unset gates take the
    /// backend's defaults ([`EmbeddingHeadClipDecisionConfig::default`]), as
    /// the server does.
    pub fn embedding_head_clip_decision_config(&self) -> EmbeddingHeadClipDecisionConfig {
        let backend_defaults = EmbeddingHeadClipDecisionConfig::default();
        EmbeddingHeadClipDecisionConfig {
            min_confidence: self.min_confidence,
            min_frame_fraction: self.min_frame_fraction.unwrap_or(backend_defaults.min_frame_fraction),
            ambient_margin: self.ambient_margin.unwrap_or(backend_defaults.ambient_margin),
            min_mean_confidence: self.min_mean_confidence.unwrap_or(backend_defaults.min_mean_confidence),
            min_winning_frame_count: self.min_winning_frame_count.unwrap_or(backend_defaults.min_winning_frame_count),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FieldPhoneClassifierChain {
    document: ClassifierRoutingDocument,
}

impl FieldPhoneClassifierChain {
    pub fn default_chain() -> Self {
        Self::from_defaults(&FieldPhoneChainDefaults::default())
    }

    pub fn from_defaults(defaults: &FieldPhoneChainDefaults) -> Self {
        let document = normalize_and_validate_routing_document(defaults.routing_document())
            .expect("the built-in field phone chain satisfies the routing schema");
        Self { document }
    }

    /// Accepts a phone chain or a full server routing document; either must
    /// carry a valid `field_phone` context.
    pub fn from_json(json: &str) -> Result<Self, ClassifierChainError> {
        Self::from_document(parse_classifier_routing_document(json)?)
    }

    pub fn from_document(document: ClassifierRoutingDocument) -> Result<Self, ClassifierChainError> {
        let document = normalize_and_validate_routing_document(document)?;
        if !document.contexts.contains_key(CONTEXT_FIELD_PHONE) {
            return Err(ClassifierChainError::MissingFieldPhoneContext);
        }
        Ok(Self { document })
    }

    pub fn document(&self) -> &ClassifierRoutingDocument {
        &self.document
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(&self.document).expect("routing documents always serialize")
    }

    fn field_phone_context(&self) -> &ClassifierContextSpec {
        &self.document.contexts[CONTEXT_FIELD_PHONE]
    }

    /// Every member in run order, each followed by its chain stages.
    pub fn members(&self) -> Vec<FieldPhoneChainMember> {
        let context = self.field_phone_context();
        let mut members = Vec::new();
        for run_member_id in &context.run {
            let run_member = self.describe_member(context, run_member_id, None, ChainMemberInput::Audio);
            let parent_switched_on = run_member.switched_on;
            members.push(run_member);
            for chain in self.document.chains.iter().filter(|chain| chain.after == *run_member_id) {
                let input = if chain.input == CHAIN_INPUT_EMBEDDING {
                    ChainMemberInput::Embedding
                } else {
                    ChainMemberInput::Audio
                };
                let mut stage = self.describe_member(context, &chain.chain_id, Some(run_member_id), input);
                stage.enabled = stage.switched_on && parent_switched_on;
                members.push(stage);
            }
        }
        members
    }

    pub fn enabled_members(&self) -> Vec<FieldPhoneChainMember> {
        self.members().into_iter().filter(|member| member.enabled).collect()
    }

    /// Model ids of enabled members, deduplicated, in chain order.
    pub fn enabled_classifier_model_ids(&self) -> Vec<u16> {
        let mut model_ids = Vec::new();
        for member in self.enabled_members() {
            if !model_ids.contains(&member.classifier_model_id) {
                model_ids.push(member.classifier_model_id);
            }
        }
        model_ids
    }

    /// Flip one member's own switch. A chain stage may be switched on while
    /// its parent is off; it then stays disabled until the parent is on.
    pub fn set_member_enabled(&mut self, member_id: &str, enabled: bool) -> Result<(), ClassifierChainError> {
        if !self.members().iter().any(|member| member.member_id == member_id) {
            return Err(ClassifierChainError::UnknownChainMember { member_id: member_id.to_string() });
        }
        let context = self.document.contexts.get_mut(CONTEXT_FIELD_PHONE).expect("validated at construction");
        context.disabled_members.retain(|disabled_member_id| disabled_member_id != member_id);
        if !enabled {
            context.disabled_members.push(member_id.to_string());
        }
        Ok(())
    }

    /// Set one member's phone threshold (`field_phone.member_min_confidence`),
    /// re-validated so an out-of-range value never lands in a saved chain.
    pub fn set_member_min_confidence(&mut self, member_id: &str, min_confidence: f64) -> Result<(), ClassifierChainError> {
        if !self.members().iter().any(|member| member.member_id == member_id) {
            return Err(ClassifierChainError::UnknownChainMember { member_id: member_id.to_string() });
        }
        let mut edited = self.document.clone();
        edited
            .contexts
            .get_mut(CONTEXT_FIELD_PHONE)
            .expect("validated at construction")
            .member_min_confidence
            .insert(member_id.to_string(), min_confidence);
        *self = FieldPhoneClassifierChain::from_document(edited)?;
        Ok(())
    }

    fn describe_member(
        &self,
        context: &ClassifierContextSpec,
        member_id: &str,
        parent_member_id: Option<&String>,
        input: ChainMemberInput,
    ) -> FieldPhoneChainMember {
        let spec: &ClassifierMemberSpec = &self.document.classifiers[member_id];
        let backend = FieldPhoneClassifierBackend::from_backend_name(&spec.backend)
            .expect("field_phone members are validated as phone-runnable");
        let switched_on = !context.disabled_members.iter().any(|disabled| disabled == member_id);
        FieldPhoneChainMember {
            member_id: member_id.to_string(),
            backend,
            classifier_model_id: backend.classifier_model_id(),
            parent_member_id: parent_member_id.cloned(),
            input,
            switched_on,
            enabled: switched_on,
            min_confidence: context.member_min_confidence.get(member_id).copied().unwrap_or(spec.min_confidence),
            min_frame_fraction: spec.min_frame_fraction,
            ambient_margin: spec.ambient_margin,
            min_mean_confidence: spec.min_mean_confidence,
            min_winning_frame_count: spec.min_winning_frame_count,
            keep_embeddings: spec.keep_embeddings,
            preprocess_profile: spec.preprocess_profile.clone(),
        }
    }
}

pub fn default_field_phone_classifier_chain_json() -> String {
    FieldPhoneClassifierChain::default_chain().to_json()
}

/// JSON in, JSON out: the shape the FFI's `set_chain_member_enabled` needs.
pub fn set_chain_member_enabled_json(
    chain_json: &str,
    member_id: &str,
    enabled: bool,
) -> Result<String, ClassifierChainError> {
    let mut chain = FieldPhoneClassifierChain::from_json(chain_json)?;
    chain.set_member_enabled(member_id, enabled)?;
    Ok(chain.to_json())
}

/// JSON in, JSON out: the shape the FFI's `set_chain_member_min_confidence` needs.
pub fn set_chain_member_min_confidence_json(
    chain_json: &str,
    member_id: &str,
    min_confidence: f64,
) -> Result<String, ClassifierChainError> {
    let mut chain = FieldPhoneClassifierChain::from_json(chain_json)?;
    chain.set_member_min_confidence(member_id, min_confidence)?;
    Ok(chain.to_json())
}
