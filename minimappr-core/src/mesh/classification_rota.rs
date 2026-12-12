//! Round-robin classification inside chirp-ranged clumps, per model.
//!
//! The host groups an island's phones that can run one model by single
//! linkage within the clump radius (`clumps_from_layout`), and deals the
//! clumps only while a member is warm (`host_classification_rota`). Each
//! clump shares its model's duty by time slot on the island reference clock,
//! so every member decides locally, with no per-call message. Members start
//! their windows for one call at slightly different reference times, so a
//! window near a slot boundary is run by both neighbouring slots' owners;
//! the host's matcher folds the duplicate reports into one call.

use std::collections::{BTreeMap, BTreeSet};

use crate::classifier_chain::FieldPhoneClassifierBackend;
use crate::protocol::mesh_messages::{ClassificationClump, ClassificationRota};
use crate::protocol::session_settings_messages::SessionSettings;
use crate::protocol::NodeId;

use super::clock_mapping::NodeClockMapping;

const MILLISECONDS_PER_SECOND: f64 = 1_000.0;
const MINIMUM_CLUMP_SIZE: usize = 2;

/// Clumps of `classifier_model_id`-capable nodes within `clump_radius_m`
/// (single linkage).
pub fn clumps_from_layout(
    positions_m: &BTreeMap<NodeId, [f64; 3]>,
    classifiers: &BTreeSet<NodeId>,
    clump_radius_m: f64,
    classifier_model_id: u16,
) -> Vec<ClassificationClump> {
    let nodes: Vec<NodeId> = positions_m.keys().copied().filter(|node| classifiers.contains(node)).collect();
    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    fn root(parent: &mut [usize], index: usize) -> usize {
        let mut current = index;
        while parent[current] != current {
            current = parent[current];
        }
        current
    }
    for i in 0..nodes.len() {
        for j in i + 1..nodes.len() {
            let (a, b) = (positions_m[&nodes[i]], positions_m[&nodes[j]]);
            if ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt() <= clump_radius_m {
                let (ri, rj) = (root(&mut parent, i), root(&mut parent, j));
                parent[ri.max(rj)] = ri.min(rj);
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        groups.entry(root(&mut parent, index)).or_default().push(*node);
    }
    groups
        .into_values()
        .filter(|members| members.len() >= MINIMUM_CLUMP_SIZE)
        .map(|member_node_ids| ClassificationClump { classifier_model_id, member_node_ids })
        .collect()
}

/// Embedding-only chain stages (the drone head) ride their parent's run, so
/// duty is dealt per run model and a stage follows its parent.
fn is_embedding_only_model(classifier_model_id: u16) -> bool {
    FieldPhoneClassifierBackend::from_classifier_model_id(classifier_model_id).is_ok_and(|backend| backend.is_embedding_only())
}

fn embedding_parent_model_id(classifier_model_id: u16) -> Option<u16> {
    let backend = FieldPhoneClassifierBackend::from_classifier_model_id(classifier_model_id).ok()?;
    backend.embedding_parent().map(FieldPhoneClassifierBackend::classifier_model_id)
}

/// The session's run models (duty is dealt per run model), in chain order,
/// each once.
pub fn duty_classifier_model_ids(settings: &SessionSettings) -> Vec<u16> {
    let mut duty_models: Vec<u16> = Vec::new();
    for model in settings.classifier_members.iter().map(|member| member.classifier_model_id) {
        if !is_embedding_only_model(model) && !duty_models.contains(&model) {
            duty_models.push(model);
        }
    }
    duty_models
}

/// Models a phone must hold to share `duty_model`'s duty: the model and
/// every selected chain stage reading it. A phone missing the stage would
/// leave the stage unrun on its slots, so it classifies alone instead.
pub fn models_required_for_duty(settings: &SessionSettings, duty_model: u16) -> Vec<u16> {
    let mut required = vec![duty_model];
    required.extend(
        settings
            .classifier_members
            .iter()
            .map(|member| member.classifier_model_id)
            .filter(|model| embedding_parent_model_id(*model) == Some(duty_model)),
    );
    required
}

/// Whether `own_node` (rank in `clump`) owns any slot within the margin of
/// `reference_s`.
fn clump_slot_is_owned(clump: &ClassificationClump, own_node: NodeId, slot_s: f64, margin_s: f64, reference_s: f64) -> bool {
    let Some(rank) = clump.member_node_ids.iter().position(|node| *node == own_node) else { return true };
    let member_count = clump.member_node_ids.len() as u64;
    let first_slot = ((reference_s - margin_s) / slot_s).floor().max(0.0) as u64;
    let last_slot = ((reference_s + margin_s) / slot_s).floor().max(0.0) as u64;
    (first_slot..=last_slot).any(|slot| slot % member_count == rank as u64)
}

/// Node side: the models a window starting at `window_start_device_seconds`
/// is off duty for (clump models whose slots near the start belong to
/// partners, plus the chain stages reading them). Empty without a rota or
/// a clock model: then this node runs everything.
pub fn off_duty_classifier_model_ids(
    rota: Option<&ClassificationRota>,
    own_node: NodeId,
    own_clock: Option<&NodeClockMapping>,
    window_start_device_seconds: f64,
) -> Vec<u16> {
    let (Some(rota), Some(clock)) = (rota, own_clock) else { return Vec::new() };
    let slot_s = rota.slot_duration_milliseconds as f64 / MILLISECONDS_PER_SECOND;
    let margin_s = rota.slot_boundary_margin_milliseconds as f64 / MILLISECONDS_PER_SECOND;
    let reference_s = clock.reference_seconds_from_node_seconds(window_start_device_seconds);
    let mut off_duty: BTreeSet<u16> = rota
        .clumps
        .iter()
        .filter(|clump| clump.member_node_ids.contains(&own_node))
        .filter(|clump| !clump_slot_is_owned(clump, own_node, slot_s, margin_s, reference_s))
        .map(|clump| clump.classifier_model_id)
        .collect();
    let stages: Vec<u16> = FieldPhoneClassifierBackend::ALL
        .into_iter()
        .filter(|backend| backend.embedding_parent().is_some_and(|parent| off_duty.contains(&parent.classifier_model_id())))
        .map(FieldPhoneClassifierBackend::classifier_model_id)
        .collect();
    off_duty.extend(stages);
    off_duty.into_iter().collect()
}

/// Run models this node would classify with: the session's run models it
/// holds (before adoption: every run model it holds).
pub fn runnable_duty_model_ids(settings: Option<&SessionSettings>, available_classifier_model_ids: &[u16]) -> Vec<u16> {
    let candidates = match settings {
        Some(settings) => duty_classifier_model_ids(settings),
        None => available_classifier_model_ids.iter().copied().filter(|model| !is_embedding_only_model(*model)).collect(),
    };
    candidates.into_iter().filter(|model| available_classifier_model_ids.contains(model)).collect()
}

/// One window's duty on one node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassificationDuty {
    /// Some model runs on this window (false: the shell skips it entirely).
    pub on_duty: bool,
    /// Models (and their chain stages) a clump partner covers this window.
    pub off_duty_classifier_model_ids: Vec<u16>,
}

/// `mic_only` nodes never classify; otherwise the window is on duty unless
/// every run model the node holds is off duty. A node that declared no
/// models is never in a clump, so it stays on duty.
pub fn classification_duty(mic_only: bool, runnable_duty_models: &[u16], off_duty_classifier_model_ids: Vec<u16>) -> ClassificationDuty {
    let all_runnable_off_duty =
        !runnable_duty_models.is_empty() && runnable_duty_models.iter().all(|model| off_duty_classifier_model_ids.contains(model));
    ClassificationDuty { on_duty: !mic_only && !all_runnable_off_duty, off_duty_classifier_model_ids }
}

#[cfg(test)]
#[path = "classification_rota_tests.rs"]
mod tests;
