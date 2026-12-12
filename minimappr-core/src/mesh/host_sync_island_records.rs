//! What a finished chirp round logs per island (layout and clock models)
//! and the members' GNSS fixes in the session's local plane. Split from
//! `host_sync_pipeline` to keep the round lifecycle on its own.

use std::collections::BTreeMap;

use crate::layout::gps_anchor_fit::{ChiralityCue, GpsFix};
use crate::protocol::session_messages::{ClockModel, LayoutModel, NodePositionEstimate};
use crate::protocol::NodeId;

use super::config::IslandSyncConfig;
use super::host_membership::SessionMembership;
use super::host_sync_pipeline::{HostSyncPipeline, SyncRecord};
use super::local_tangent_plane::LocalTangentPlane;
use super::MeshMilliseconds;

impl HostSyncPipeline {
    /// GNSS fixes of the `present` members in the session's local plane. A
    /// present member's walked-off fix is already gone
    /// (`SessionMembership::apply_heartbeat`); an absent member sends no
    /// heartbeats to expire it, so it is left out here instead.
    pub fn gps_fixes(&mut self, membership: &SessionMembership, present: &[NodeId]) -> BTreeMap<NodeId, GpsFix> {
        let mut fixes = BTreeMap::new();
        for member in present.iter().filter_map(|node| membership.members.get(node)) {
            let Some(fix) = &member.latest_gnss_fix else { continue };
            let plane = *self.local_plane.get_or_insert_with(|| LocalTangentPlane::new(fix.latitude_deg, fix.longitude_deg));
            let [east_m, north_m] = plane.east_north_from_geodetic(fix.latitude_deg, fix.longitude_deg);
            fixes.insert(member.node_id, GpsFix { east_m, north_m, sigma_m: fix.horizontal_accuracy_m as f64 });
        }
        fixes
    }

    pub(super) fn island_model_records(&self, island_id: u32, now_ms: MeshMilliseconds, sync: &IslandSyncConfig) -> Vec<SyncRecord> {
        let island = &self.engine.islands[&island_id];
        let mut records = Vec::new();
        if let Some(layout) = &island.layout {
            let (origin_latitude_deg, origin_longitude_deg) =
                self.local_plane.map_or((0.0, 0.0), |plane| (plane.origin_latitude_deg, plane.origin_longitude_deg));
            let node_positions = layout
                .local_positions_m
                .keys()
                .filter_map(|node| {
                    let estimate = self.engine.node_position_for_solve(*node, now_ms, false, sync)?;
                    let std = estimate.std_m as f32;
                    Some(NodePositionEstimate {
                        node_id: *node,
                        east_north_up_m: estimate.position_m.map(|v| v as f32),
                        position_standard_deviation_m: [std, std, std],
                    })
                })
                .collect();
            records.push(SyncRecord::Layout(LayoutModel {
                island_id,
                layout_epoch: island.layout_epoch,
                origin_latitude_deg,
                origin_longitude_deg,
                origin_altitude_m: 0.0,
                node_positions,
                solved_session_ms: layout.captured_ms,
                chirality_locked: matches!(island.chirality_cue, ChiralityCue::Locked { .. }),
                chirality_confidence: island.anchor.as_ref().map(|anchor| anchor.chirality_confidence as f32),
            }));
        }
        if let Some(reference_node) = island.reference_node {
            records.push(SyncRecord::Clock(ClockModel {
                island_id,
                clock_epoch: island.tracker_epoch as u32,
                reference_node_id: reference_node,
                node_clocks: island.members.iter().filter_map(|node| Some(self.engine.clock_mapping(*node)?.to_wire(*node))).collect(),
                fitted_session_ms: now_ms,
            }));
        }
        records
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::host_membership::tests::test_phone_descriptor;
    use crate::protocol::session_messages::GnssFix;

    #[test]
    fn an_absent_member_s_fix_does_not_steer_the_anchor() {
        let (present_node, gone_node) = (NodeId(1), NodeId(2));
        let mut membership = SessionMembership::default();
        for (index, node) in [present_node, gone_node].into_iter().enumerate() {
            membership.admit(node, test_phone_descriptor(), None, Vec::new(), 0.02);
            membership.members.get_mut(&node).expect("admitted").latest_gnss_fix = Some(GnssFix {
                latitude_deg: 45.0,
                longitude_deg: -93.0 + index as f64 * 1e-4,
                altitude_m: 250.0,
                horizontal_accuracy_m: 5.0,
                fix_device_sample_index: 0,
            });
        }
        let fixes = HostSyncPipeline::default().gps_fixes(&membership, &[present_node]);
        assert_eq!(fixes.keys().copied().collect::<Vec<_>>(), vec![present_node]);
    }
}
