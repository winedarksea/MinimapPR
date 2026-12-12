//! Host side of the classification rota: deal a clump's duty only while one
//! of its classifying members is warm (heartbeat headroom below the deal
//! threshold, short of the Mic-only latch). With every member cool, no rota
//! is published and every phone classifies every window. Only present
//! members are dealt duty, so a silent phone's slots pass to its partners.

use std::collections::{BTreeMap, BTreeSet};

use crate::protocol::mesh_messages::{ClassificationClump, ClassificationRota};
use crate::protocol::NodeId;

use super::classification_rota::{clumps_from_layout, duty_classifier_model_ids, models_required_for_duty};
use super::config::ClassificationRotaConfig;
use super::host_membership::MemberRecord;
use super::host_state_machine::FieldHostStateMachine;
use super::island_sync_engine::IslandState;
use super::{FieldMessage, MeshMilliseconds};

/// What the host has dealt, and who is warm.
#[derive(Debug, Clone, Default)]
pub struct HostClassificationRota {
    rota_epoch: u32,
    published_rotas: BTreeMap<u32, ClassificationRota>,
    /// Members under thermal pressure; hysteresis between the deal and
    /// withdraw thresholds keeps a member near one from flapping the rota.
    warm_node_ids: BTreeSet<NodeId>,
}

impl HostClassificationRota {
    pub fn published_rota(&self, island_id: u32) -> Option<&ClassificationRota> {
        self.published_rotas.get(&island_id)
    }

    pub fn warm_node_ids(&self) -> &BTreeSet<NodeId> {
        &self.warm_node_ids
    }

    /// Only present members count: a phone that went silent is forgotten
    /// (it may come back cool, or not at all).
    fn update_warm_nodes(&mut self, members: &BTreeMap<NodeId, MemberRecord>, present: &BTreeSet<NodeId>, config: &ClassificationRotaConfig) {
        for member in members.values().filter(|member| present.contains(&member.node_id)) {
            // Negative headroom means unknown (a PWA reads no thermal API), not hot.
            if (0.0..config.deal_below_thermal_headroom).contains(&member.thermal_headroom) {
                self.warm_node_ids.insert(member.node_id);
            } else if member.thermal_headroom >= config.withdraw_at_or_above_thermal_headroom || member.thermal_headroom < 0.0 {
                self.warm_node_ids.remove(&member.node_id);
            }
        }
        self.warm_node_ids.retain(|node| present.contains(node));
    }
}

impl FieldHostStateMachine {
    /// One island's clumps: per duty model, its present, classifying members
    /// holding every model that duty needs, kept only while one is warm.
    fn island_clumps(&self, island: &IslandState, present: &BTreeSet<NodeId>, duty_models: &[u16]) -> Option<Vec<ClassificationClump>> {
        let layout = island.layout.as_ref()?;
        let settings = self.session_settings.as_ref()?;
        let mut clumps: Vec<ClassificationClump> = Vec::new();
        for duty_model in duty_models {
            let required = models_required_for_duty(settings, *duty_model);
            let classifiers: BTreeSet<NodeId> = island
                .members
                .iter()
                .copied()
                .filter(|node| present.contains(node))
                .filter(|node| {
                    self.membership.members.get(node).is_some_and(|member| {
                        !member.mic_only && required.iter().all(|model| member.available_classifier_model_ids.contains(model))
                    })
                })
                .collect();
            clumps.extend(
                clumps_from_layout(&layout.local_positions_m, &classifiers, self.config.rota.clump_radius_m, *duty_model)
                    .into_iter()
                    .filter(|clump| clump.member_node_ids.iter().any(|node| self.rota.warm_node_ids.contains(node))),
            );
        }
        Some(clumps)
    }

    /// Re-deal every island's rota from the layout, present membership,
    /// runnable models and thermal state; publishes only an island whose
    /// clumps changed (an empty rota withdraws a published one, also for an
    /// island id that split or merged away).
    pub(super) fn refresh_rotas(&mut self, now_ms: MeshMilliseconds) {
        if !self.config.rota.enabled {
            return;
        }
        let present: BTreeSet<NodeId> = self.present_nodes(now_ms).into_iter().collect();
        self.rota.update_warm_nodes(&self.membership.members, &present, &self.config.rota);
        // The common case on every tick: all cool and nothing dealt.
        if self.rota.warm_node_ids.is_empty() && self.rota.published_rotas.values().all(|rota| rota.clumps.is_empty()) {
            return;
        }
        // No settings means no selected models to deal: everyone classifies.
        let duty_models = self.session_settings.as_ref().map(duty_classifier_model_ids).unwrap_or_default();
        let mut dealt: BTreeMap<u32, Vec<ClassificationClump>> = BTreeMap::new();
        for island in self.sync.engine.islands.values() {
            // An island without a layout yet keeps whatever it was dealt.
            if let Some(clumps) = self.island_clumps(island, &present, &duty_models) {
                dealt.insert(island.island_id, clumps);
            }
        }
        let vanished: Vec<u32> = self.rota.published_rotas.keys().copied().filter(|id| !self.sync.engine.islands.contains_key(id)).collect();
        for island_id in &vanished {
            dealt.insert(*island_id, Vec::new());
        }
        for (island_id, clumps) in dealt {
            let unchanged = match self.rota.published_rotas.get(&island_id) {
                Some(rota) => rota.clumps == clumps,
                None => clumps.is_empty(),
            };
            if !unchanged {
                self.rota.rota_epoch += 1;
                let rota = ClassificationRota {
                    island_id,
                    rota_epoch: self.rota.rota_epoch,
                    slot_duration_milliseconds: self.config.rota.slot_duration_ms,
                    slot_boundary_margin_milliseconds: self.config.rota.slot_boundary_margin_ms,
                    clumps,
                };
                self.rota.published_rotas.insert(island_id, rota.clone());
                self.append(&FieldMessage::ClassificationRota(rota));
            }
        }
        // A vanished island's withdrawal is logged once; its id is not re-dealt.
        for island_id in vanished {
            self.rota.published_rotas.remove(&island_id);
        }
    }
}

#[cfg(test)]
#[path = "host_classification_rota_tests.rs"]
mod tests;
