//! Host side of the classification rota: deal a clump's duty only while one
//! of its classifying members is warm (heartbeat headroom below the deal
//! threshold, short of the Mic-only latch). With every member cool, no rota
//! is published and every phone classifies every window.

use std::collections::{BTreeMap, BTreeSet};

use crate::protocol::mesh_messages::{ClassificationClump, ClassificationRota};
use crate::protocol::NodeId;

use super::classification_rota::{clumps_from_layout, duty_classifier_model_ids, models_required_for_duty};
use super::config::ClassificationRotaConfig;
use super::host_membership::MemberRecord;
use super::host_state_machine::FieldHostStateMachine;
use super::FieldMessage;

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

    fn update_warm_nodes(&mut self, members: &BTreeMap<NodeId, MemberRecord>, config: &ClassificationRotaConfig) {
        for member in members.values() {
            if member.thermal_headroom < config.deal_below_thermal_headroom {
                self.warm_node_ids.insert(member.node_id);
            } else if member.thermal_headroom >= config.withdraw_at_or_above_thermal_headroom {
                self.warm_node_ids.remove(&member.node_id);
            }
        }
        self.warm_node_ids.retain(|node| members.contains_key(node));
    }
}

impl FieldHostStateMachine {
    /// Re-deal every island's rota from the layout, membership, models and
    /// thermal state; publishes only an island whose clumps changed (an
    /// empty rota withdraws a published one).
    pub(super) fn refresh_rotas(&mut self) {
        if !self.config.rota.enabled {
            return;
        }
        self.rota.update_warm_nodes(&self.membership.members, &self.config.rota);
        // The common case on every heartbeat: all cool and nothing dealt.
        if self.rota.warm_node_ids.is_empty() && self.rota.published_rotas.values().all(|rota| rota.clumps.is_empty()) {
            return;
        }
        // No settings means no selected models to deal: everyone classifies.
        let duty_models = self.session_settings.as_ref().map(duty_classifier_model_ids).unwrap_or_default();
        let islands: Vec<_> = self.sync.engine.islands.values().cloned().collect();
        for island in islands {
            let Some(layout) = &island.layout else { continue };
            let mut clumps: Vec<ClassificationClump> = Vec::new();
            for duty_model in &duty_models {
                let required = self.session_settings.as_ref().map(|settings| models_required_for_duty(settings, *duty_model)).unwrap_or_default();
                let classifiers: BTreeSet<NodeId> = island
                    .members
                    .iter()
                    .copied()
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
            let published = self.rota.published_rotas.get(&island.island_id);
            let unchanged = match published {
                Some(rota) => rota.clumps == clumps,
                None => clumps.is_empty(),
            };
            if unchanged {
                continue;
            }
            self.rota.rota_epoch += 1;
            let rota = ClassificationRota {
                island_id: island.island_id,
                rota_epoch: self.rota.rota_epoch,
                slot_duration_milliseconds: self.config.rota.slot_duration_ms,
                slot_boundary_margin_milliseconds: self.config.rota.slot_boundary_margin_ms,
                clumps,
            };
            self.rota.published_rotas.insert(island.island_id, rota.clone());
            self.append(&FieldMessage::ClassificationRota(rota));
        }
    }
}

#[cfg(test)]
#[path = "host_classification_rota_tests.rs"]
mod tests;
