//! Validation and normalisation of a classifier routing document, ported rule
//! for rule from the reference Python implementation in the MinimapPR
//! repository: the same document is accepted or rejected on both sides (a
//! shared fixture test checks this). Ids and backends are normalized the same
//! way (trimmed; backends, chain inputs and labels lowercased).

use std::collections::{BTreeMap, BTreeSet};

use super::classifier_chain_error::ClassifierChainError;
use super::classifier_model_registry::FieldPhoneClassifierBackend;
use super::routing_document::{
    ClassifierChainStageSpec, ClassifierContextSpec, ClassifierMemberSpec, ClassifierRoutingDocument,
    CHAIN_INPUT_AUDIO, CHAIN_INPUT_EMBEDDING, CONTEXT_CONTINUOUS_CLIP, CONTEXT_FIELD_PHONE, EMBEDDING_ONLY_BACKENDS,
    KNOWN_BACKENDS,
    KNOWN_CONTEXTS, KNOWN_TRIGGER_ACTIONS, ROUTING_SCHEMA_VERSION,
};

/// Parse, normalize and validate a routing document (any context set).
pub fn parse_classifier_routing_document(json: &str) -> Result<ClassifierRoutingDocument, ClassifierChainError> {
    let raw: ClassifierRoutingDocument = serde_json::from_str(json)
        .map_err(|error| ClassifierChainError::MalformedJson { detail: error.to_string() })?;
    normalize_and_validate_routing_document(raw)
}

pub fn normalize_and_validate_routing_document(
    raw: ClassifierRoutingDocument,
) -> Result<ClassifierRoutingDocument, ClassifierChainError> {
    if raw.version != ROUTING_SCHEMA_VERSION {
        return invalid(format!("version must be {ROUTING_SCHEMA_VERSION} (got {})", raw.version));
    }
    let classifiers = normalize_classifiers(raw.classifiers)?;
    let mut contexts = BTreeMap::new();
    for (name, context) in raw.contexts {
        validate_context(&name, &context, &classifiers)?;
        contexts.insert(name, context);
    }
    let chains = raw
        .chains
        .into_iter()
        .map(|chain| normalize_chain(chain, &classifiers))
        .collect::<Result<Vec<_>, _>>()?;
    let mut triggers = Vec::with_capacity(raw.triggers.len());
    for mut trigger in raw.triggers {
        trigger.trigger_id = trigger.trigger_id.trim().to_string();
        trigger.on = trigger.on.trim().to_string();
        trigger.action = trigger.action.trim().to_string();
        if trigger.trigger_id.is_empty() {
            return invalid("trigger id must not be empty".to_string());
        }
        if !classifiers.contains_key(&trigger.on) {
            return invalid(format!("trigger '{}'.on references unknown classifier '{}'", trigger.trigger_id, trigger.on));
        }
        if !KNOWN_TRIGGER_ACTIONS.contains(&trigger.action.as_str()) {
            return invalid(format!("trigger '{}'.action is not one of {KNOWN_TRIGGER_ACTIONS:?}", trigger.trigger_id));
        }
        check_unit_interval(trigger.min_confidence, &format!("trigger '{}'.min_confidence", trigger.trigger_id))?;
        triggers.push(trigger);
    }
    for (name, context) in &contexts {
        validate_context_member_switches(name, context, &classifiers, &chains)?;
    }
    Ok(ClassifierRoutingDocument { version: raw.version, classifiers, contexts, chains, triggers })
}

fn normalize_classifiers(
    raw: BTreeMap<String, ClassifierMemberSpec>,
) -> Result<BTreeMap<String, ClassifierMemberSpec>, ClassifierChainError> {
    let mut classifiers = BTreeMap::new();
    for (raw_member_id, mut member) in raw {
        let member_id = raw_member_id.trim().to_string();
        if member_id.is_empty() {
            return invalid("classifier member ids must not be empty".to_string());
        }
        member.backend = member.backend.trim().to_lowercase();
        if !KNOWN_BACKENDS.contains(&member.backend.as_str()) {
            return invalid(format!(
                "classifiers['{member_id}'].backend '{}' is not one of {KNOWN_BACKENDS:?}",
                member.backend
            ));
        }
        check_unit_interval(member.min_confidence, &format!("classifiers['{member_id}'].min_confidence"))?;
        for (field_name, value) in [
            ("min_frame_fraction", member.min_frame_fraction),
            ("ambient_margin", member.ambient_margin),
            ("min_mean_confidence", member.min_mean_confidence),
        ] {
            if let Some(value) = value {
                check_unit_interval(value, &format!("classifiers['{member_id}'].{field_name}"))?;
            }
        }
        if member.min_winning_frame_count == Some(0) {
            return invalid(format!("classifiers['{member_id}'].min_winning_frame_count must be an integer >= 1"));
        }
        member.model_path = member.model_path.filter(|path| !path.is_empty());
        member.preprocess_profile =
            member.preprocess_profile.map(|profile| profile.trim().to_string()).filter(|profile| !profile.is_empty());
        classifiers.insert(member_id, member);
    }
    Ok(classifiers)
}

fn validate_context(
    name: &str,
    context: &ClassifierContextSpec,
    classifiers: &BTreeMap<String, ClassifierMemberSpec>,
) -> Result<(), ClassifierChainError> {
    if !KNOWN_CONTEXTS.contains(&name) {
        return invalid(format!("contexts['{name}'] is not one of {KNOWN_CONTEXTS:?}"));
    }
    for member_id in &context.run {
        let Some(member) = classifiers.get(member_id) else {
            return invalid(format!("contexts['{name}'].run references unknown classifier '{member_id}'"));
        };
        if EMBEDDING_ONLY_BACKENDS.contains(&member.backend.as_str()) {
            return invalid(format!(
                "classifier '{member_id}' ({}) is embedding-only and cannot appear in contexts['{name}'].run",
                member.backend
            ));
        }
    }
    for (field_name, value) in [("interval_seconds", context.interval_seconds), ("window_seconds", context.window_seconds)] {
        if value.is_some_and(|seconds| seconds <= 0.0) {
            return invalid(format!("contexts['{name}'].{field_name} must be > 0"));
        }
    }
    if context.min_rms.is_some_and(|min_rms| min_rms < 0.0) {
        return invalid(format!("contexts['{name}'].min_rms must be >= 0"));
    }
    for (member_id, threshold) in &context.member_min_confidence {
        check_unit_interval(*threshold, &format!("contexts['{name}'].member_min_confidence['{member_id}']"))?;
    }
    let has_scheduling_fields =
        context.interval_seconds.is_some() || context.window_seconds.is_some() || context.min_rms.is_some();
    if name == CONTEXT_CONTINUOUS_CLIP && has_scheduling_fields {
        return invalid(format!(
            "contexts['{name}']: interval_seconds / window_seconds / min_rms do not apply; the \
             continuous-source cadence schedules and sizes its clips"
        ));
    }
    Ok(())
}

fn normalize_chain(
    mut chain: ClassifierChainStageSpec,
    classifiers: &BTreeMap<String, ClassifierMemberSpec>,
) -> Result<ClassifierChainStageSpec, ClassifierChainError> {
    chain.chain_id = chain.chain_id.trim().to_string();
    chain.after = chain.after.trim().to_string();
    chain.input = chain.input.trim().to_lowercase();
    let chain_id = &chain.chain_id;
    let Some(member) = classifiers.get(chain_id) else {
        return invalid(format!("chain '{chain_id}' must name an entry in classifiers"));
    };
    if chain.input != CHAIN_INPUT_AUDIO && chain.input != CHAIN_INPUT_EMBEDDING {
        return invalid(format!("chain '{chain_id}' input must be 'audio' or 'embedding'"));
    }
    if EMBEDDING_ONLY_BACKENDS.contains(&member.backend.as_str()) && chain.input != CHAIN_INPUT_EMBEDDING {
        return invalid(format!("chain '{chain_id}' backend is embedding-only; input must be 'embedding'"));
    }
    if !classifiers.contains_key(&chain.after) {
        return invalid(format!("chain '{chain_id}'.after references unknown classifier '{}'", chain.after));
    }
    if chain.after == *chain_id {
        return invalid(format!("chain '{chain_id}' cannot run after itself"));
    }
    check_unit_interval(chain.min_confidence, &format!("chain '{chain_id}'.min_confidence"))?;
    if chain.score_weight < 0.0 {
        return invalid(format!("chain '{chain_id}'.score_weight must be >= 0"));
    }
    Ok(chain)
}

/// Members a context reaches: its run list plus chains directly after a run
/// member (the server factory attaches only direct chains, one level).
pub(super) fn reachable_context_member_ids(
    context: &ClassifierContextSpec,
    chains: &[ClassifierChainStageSpec],
) -> BTreeSet<String> {
    let mut member_ids: BTreeSet<String> = context.run.iter().cloned().collect();
    member_ids.extend(chains.iter().filter(|chain| context.run.contains(&chain.after)).map(|chain| chain.chain_id.clone()));
    member_ids
}

/// Phone-only fields stay in field_phone (a server context would silently
/// ignore them), and field_phone reaches only phone-runnable backends.
fn validate_context_member_switches(
    name: &str,
    context: &ClassifierContextSpec,
    classifiers: &BTreeMap<String, ClassifierMemberSpec>,
    chains: &[ClassifierChainStageSpec],
) -> Result<(), ClassifierChainError> {
    if name != CONTEXT_FIELD_PHONE {
        if !context.member_min_confidence.is_empty() || !context.disabled_members.is_empty() {
            return invalid(format!(
                "contexts['{name}']: member_min_confidence / disabled_members are only valid in the \
                 '{CONTEXT_FIELD_PHONE}' context"
            ));
        }
        return Ok(());
    }
    if context.interval_seconds.is_some() || context.window_seconds.is_some() || context.min_rms.is_some() {
        return invalid(format!(
            "contexts['{name}']: interval_seconds / window_seconds / min_rms are server-only; the phone's \
             Stage-1 trigger schedules its windows"
        ));
    }
    let reachable_member_ids = reachable_context_member_ids(context, chains);
    for member_id in &reachable_member_ids {
        let backend = &classifiers[member_id].backend;
        if FieldPhoneClassifierBackend::from_backend_name(backend).is_none() {
            return invalid(format!("contexts['{name}']: member '{member_id}' ({backend}) cannot run on a phone"));
        }
    }
    let switch_references = context
        .member_min_confidence
        .keys()
        .map(|member_id| ("member_min_confidence", member_id))
        .chain(context.disabled_members.iter().map(|member_id| ("disabled_members", member_id)));
    for (field_name, member_id) in switch_references {
        if !reachable_member_ids.contains(member_id) {
            return invalid(format!(
                "contexts['{name}'].{field_name} references '{member_id}', which is neither a run member nor a \
                 chain after one"
            ));
        }
    }
    Ok(())
}

fn check_unit_interval(value: f64, field_label: &str) -> Result<(), ClassifierChainError> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        invalid(format!("{field_label} must be in [0, 1]"))
    }
}

fn invalid<T>(detail: String) -> Result<T, ClassifierChainError> {
    Err(ClassifierChainError::InvalidRoutingDocument { detail })
}
