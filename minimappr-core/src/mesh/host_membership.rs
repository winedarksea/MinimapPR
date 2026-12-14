//! Who is in the session: join order (handover succession), descriptors,
//! presence, and the latest heartbeat facts the host schedules around
//! (thermal headroom, motion, GNSS fix, Mic-only, listen-only, muted).

use std::collections::BTreeMap;

use crate::protocol::mesh_messages::SessionMemberRecord;
use crate::protocol::session_messages::{GnssFix, Heartbeat, NodeDescriptor};
use crate::protocol::wire_codes::{MotionState, NodeKind};
use crate::protocol::NodeId;

use super::config::DEVICE_SAMPLE_RATE_HZ;
use super::MeshMilliseconds;

#[derive(Debug, Clone)]
pub struct MemberRecord {
    pub node_id: NodeId,
    pub join_order: u32,
    pub descriptor: NodeDescriptor,
    pub self_path_length_m: f64,
    pub last_heard_ms: Option<MeshMilliseconds>,
    pub thermal_headroom: f32,
    pub motion_state: MotionState,
    pub mic_only: bool,
    /// Chirps moved off the speaker (e.g. iOS with earbuds): no slot.
    pub listen_only: bool,
    /// Own chirp inaudible in its self-recording: excluded from ranging.
    pub muted: bool,
    /// Cleared by `apply_heartbeat` once stale (see `expire_walked_off_gnss_fix`).
    pub latest_gnss_fix: Option<GnssFix>,
    /// Capture seconds reported walking since `latest_gnss_fix` (still
    /// spells add nothing; a new fix resets it).
    pub walking_capture_s_since_gnss_fix: f64,
    /// Device sample of the previous heartbeat (the walking interval's start).
    pub last_heartbeat_device_sample: Option<u64>,
    /// The expired fix's sample: the node keeps re-sending it, and it must
    /// not come back.
    pub expired_gnss_fix_device_sample: Option<u64>,
    pub last_overrun_count: u32,
    /// Device sample of the latest reported capture gap.
    pub last_capture_gap_device_sample: Option<u64>,
    /// Minor 4: classifier models the member can run.
    pub available_classifier_model_ids: Vec<u16>,
}

impl MemberRecord {
    /// A walking phone's fix goes stale as it moves; a still one's does not.
    /// Once the member has walked `maximum_walking_age_s` of capture time in
    /// total since its fix without a newer one, the fix no longer places it (it
    /// lost GNSS) and must stop steering the map anchor.
    fn expire_walked_off_gnss_fix(&mut self, previous_heartbeat_sample: Option<u64>, device_sample_now: u64, maximum_walking_age_s: f64) {
        let Some(fix_sample) = self.latest_gnss_fix.as_ref().map(|fix| fix.fix_device_sample_index) else { return };
        // The interval since the previous heartbeat counts when this one
        // reports walking; only the part after the fix was taken.
        if let (MotionState::Walking, Some(previous)) = (self.motion_state, previous_heartbeat_sample) {
            let interval_samples = device_sample_now.saturating_sub(previous.max(fix_sample));
            self.walking_capture_s_since_gnss_fix += interval_samples as f64 / DEVICE_SAMPLE_RATE_HZ;
        }
        if self.walking_capture_s_since_gnss_fix > maximum_walking_age_s {
            self.expired_gnss_fix_device_sample = Some(fix_sample);
            self.latest_gnss_fix = None;
            self.walking_capture_s_since_gnss_fix = 0.0;
        }
    }
}

/// A browser (PWA) node can never host: it cannot keep running in the background.
pub fn descriptor_is_host_eligible(descriptor: &NodeDescriptor) -> bool {
    descriptor.can_host && descriptor.node_kind != NodeKind::BrowserPwa
}

#[derive(Debug, Clone, Default)]
pub struct SessionMembership {
    pub members: BTreeMap<NodeId, MemberRecord>,
    next_join_order: u32,
}

/// What a heartbeat changed that the host must act on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HeartbeatChanges {
    pub capture_overrun_increased: bool,
}

impl SessionMembership {
    /// Admit a joiner (idempotent: a rejoin keeps its join order).
    pub fn admit(
        &mut self,
        node_id: NodeId,
        descriptor: NodeDescriptor,
        display_name: Option<String>,
        available_classifier_model_ids: Vec<u16>,
        self_path_length_m: f64,
    ) -> Option<SessionMemberRecord> {
        if self.members.contains_key(&node_id) {
            return None;
        }
        let join_order = self.next_join_order;
        self.next_join_order += 1;
        let record = SessionMemberRecord {
            node_id,
            join_order,
            node_descriptor: descriptor,
            self_path_length_m: self_path_length_m as f32,
            display_name,
            available_classifier_model_ids,
        };
        self.restore(&record);
        Some(record)
    }

    /// Rebuild from a logged member record (successor host).
    pub fn restore(&mut self, record: &SessionMemberRecord) {
        self.next_join_order = self.next_join_order.max(record.join_order + 1);
        self.members.entry(record.node_id).or_insert_with(|| MemberRecord {
            node_id: record.node_id,
            join_order: record.join_order,
            mic_only: !record.node_descriptor.can_classify,
            listen_only: !record.node_descriptor.can_emit_chirps,
            descriptor: record.node_descriptor.clone(),
            self_path_length_m: record.self_path_length_m as f64,
            last_heard_ms: None,
            thermal_headroom: 1.0,
            motion_state: MotionState::Unknown,
            muted: false,
            latest_gnss_fix: None,
            walking_capture_s_since_gnss_fix: 0.0,
            last_heartbeat_device_sample: None,
            expired_gnss_fix_device_sample: None,
            last_overrun_count: 0,
            last_capture_gap_device_sample: None,
            available_classifier_model_ids: record.available_classifier_model_ids.clone(),
        });
    }

    pub fn note_heard(&mut self, node: NodeId, now_ms: MeshMilliseconds) {
        if let Some(member) = self.members.get_mut(&node) {
            member.last_heard_ms = Some(now_ms);
        }
    }

    /// `gnss_fix_maximum_walking_age_s`: `IslandSyncConfig`'s expiry.
    pub fn apply_heartbeat(&mut self, heartbeat: &Heartbeat, gnss_fix_maximum_walking_age_s: f64) -> HeartbeatChanges {
        let Some(member) = self.members.get_mut(&heartbeat.node_id) else {
            return HeartbeatChanges::default();
        };
        let changes = HeartbeatChanges {
            capture_overrun_increased: heartbeat.capture_overrun_count > member.last_overrun_count,
        };
        member.thermal_headroom = heartbeat.thermal_headroom_fraction;
        member.motion_state = heartbeat.motion_state;
        member.mic_only = heartbeat.mic_only_mode || !member.descriptor.can_classify;
        member.last_overrun_count = heartbeat.capture_overrun_count;
        // The join-time list minus models that failed to load since.
        member.available_classifier_model_ids = heartbeat.available_classifier_model_ids.clone();
        // The node re-sends its latest fix in every heartbeat; only a fix
        // taken at a different sample is new.
        let fix_sample = |fix: &Option<GnssFix>| fix.as_ref().map(|fix| fix.fix_device_sample_index);
        let heartbeat_fix_sample = fix_sample(&heartbeat.gnss_fix);
        let fix_is_new = heartbeat_fix_sample.is_some()
            && heartbeat_fix_sample != fix_sample(&member.latest_gnss_fix)
            && heartbeat_fix_sample != member.expired_gnss_fix_device_sample;
        if fix_is_new {
            member.latest_gnss_fix = heartbeat.gnss_fix.clone();
            member.walking_capture_s_since_gnss_fix = 0.0;
        }
        let previous_heartbeat_sample = member.last_heartbeat_device_sample.replace(heartbeat.device_sample_index_now);
        member.expire_walked_off_gnss_fix(previous_heartbeat_sample, heartbeat.device_sample_index_now, gnss_fix_maximum_walking_age_s);
        changes
    }

    pub fn is_present(&self, node: NodeId, now_ms: MeshMilliseconds, timeout_ms: MeshMilliseconds) -> bool {
        self.members
            .get(&node)
            .and_then(|member| member.last_heard_ms)
            .is_some_and(|heard| now_ms.saturating_sub(heard) <= timeout_ms)
    }

    pub fn present_nodes(&self, now_ms: MeshMilliseconds, timeout_ms: MeshMilliseconds) -> Vec<NodeId> {
        self.members
            .keys()
            .copied()
            .filter(|node| self.is_present(*node, now_ms, timeout_ms))
            .collect()
    }

    /// Host-eligible members in succession order.
    pub fn succession_order(&self) -> Vec<NodeId> {
        let mut eligible: Vec<&MemberRecord> = self
            .members
            .values()
            .filter(|member| descriptor_is_host_eligible(&member.descriptor))
            .collect();
        eligible.sort_by_key(|member| member.join_order);
        eligible.into_iter().map(|member| member.node_id).collect()
    }

    pub fn self_path_lengths(&self) -> BTreeMap<NodeId, f64> {
        self.members
            .values()
            .map(|member| (member.node_id, member.self_path_length_m))
            .collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::protocol::wire_codes::PhonePlacement;

    const MAXIMUM_WALKING_AGE_S: f64 = 60.0;
    const SAMPLES_PER_SECOND: u64 = DEVICE_SAMPLE_RATE_HZ as u64;
    const NODE: NodeId = NodeId(4);

    fn membership() -> SessionMembership {
        let mut membership = SessionMembership::default();
        membership.admit(NODE, test_phone_descriptor(), None, Vec::new(), 0.02);
        membership
    }

    /// A plain classifying, hosting phone (shared with other membership tests).
    pub(crate) fn test_phone_descriptor() -> NodeDescriptor {
        NodeDescriptor {
            node_kind: NodeKind::Phone,
            platform_name: "Pixel 7a".into(),
            app_version: "test".into(),
            capture_sample_rate_hz: 48_000,
            microphone_count: 1,
            microphone_positions_body_frame_m: Vec::new(),
            can_classify: true,
            can_host: true,
            can_emit_chirps: true,
            has_pps_clock: false,
        }
    }

    fn fix_at(seconds: u64) -> GnssFix {
        GnssFix { latitude_deg: 45.0, longitude_deg: -93.0, altitude_m: 250.0, horizontal_accuracy_m: 5.0, fix_device_sample_index: seconds * SAMPLES_PER_SECOND }
    }

    /// The node re-sends its latest fix in every heartbeat, as the real one does.
    fn heartbeat(at_s: u64, motion_state: MotionState, fix: Option<GnssFix>) -> Heartbeat {
        Heartbeat {
            node_id: NODE,
            local_sequence: at_s,
            device_sample_index_now: at_s * SAMPLES_PER_SECOND,
            thermal_headroom_fraction: 1.0,
            battery_fraction: 1.0,
            placement: PhonePlacement::Handheld,
            motion_state,
            mic_only_mode: false,
            capture_overrun_count: 0,
            gnss_fix: fix,
            available_classifier_model_ids: vec![3],
        }
    }

    fn fix_held(membership: &SessionMembership) -> bool {
        membership.members[&NODE].latest_gnss_fix.is_some()
    }

    const HEARTBEAT_INTERVAL_S: u64 = 5;

    /// Periodic heartbeats over (`from_s`, `to_s`], each re-sending `fix`.
    fn heartbeats(membership: &mut SessionMembership, from_s: u64, to_s: u64, motion_state: MotionState, fix: &GnssFix) {
        for at_s in (from_s + HEARTBEAT_INTERVAL_S..=to_s).step_by(HEARTBEAT_INTERVAL_S as usize) {
            membership.apply_heartbeat(&heartbeat(at_s, motion_state, Some(fix.clone())), MAXIMUM_WALKING_AGE_S);
        }
    }

    #[test]
    fn a_still_phone_keeps_its_fix_however_old() {
        let mut membership = membership();
        heartbeats(&mut membership, 0, 3_600, MotionState::Still, &fix_at(5));
        assert!(fix_held(&membership));
    }

    #[test]
    fn a_walking_phone_without_a_newer_fix_loses_it_and_the_resent_fix_stays_out() {
        let mut membership = membership();
        let old_fix = fix_at(5);
        heartbeats(&mut membership, 0, 1_000, MotionState::Still, &old_fix);
        heartbeats(&mut membership, 1_000, 1_055, MotionState::Walking, &old_fix);
        assert!(fix_held(&membership), "walking for 55 s: within the limit");
        heartbeats(&mut membership, 1_055, 1_065, MotionState::Walking, &old_fix);
        assert!(!fix_held(&membership), "walked 65 s on a fix from before the walk");
        heartbeats(&mut membership, 1_065, 1_075, MotionState::Still, &old_fix);
        assert!(!fix_held(&membership), "the re-sent expired fix does not return");
        heartbeats(&mut membership, 1_075, 1_080, MotionState::Still, &fix_at(1_078));
        assert!(fix_held(&membership), "a newer fix is taken");
    }

    #[test]
    fn standing_still_after_a_short_walk_keeps_the_fix() {
        let mut membership = membership();
        let fix = fix_at(5);
        heartbeats(&mut membership, 0, 100, MotionState::Still, &fix);
        heartbeats(&mut membership, 100, 130, MotionState::Walking, &fix);
        heartbeats(&mut membership, 130, 1_000, MotionState::Still, &fix);
        assert!(fix_held(&membership), "30 s of walking, however long the stop after it");
    }

    #[test]
    fn walking_time_adds_up_across_stops() {
        let mut membership = membership();
        let fix = fix_at(5);
        heartbeats(&mut membership, 0, 40, MotionState::Walking, &fix);
        heartbeats(&mut membership, 40, 900, MotionState::Still, &fix);
        heartbeats(&mut membership, 900, 910, MotionState::Walking, &fix);
        assert!(fix_held(&membership), "35 + 10 s walked: a second walk after a long stop does not expire at once");
        heartbeats(&mut membership, 910, 935, MotionState::Walking, &fix);
        assert!(!fix_held(&membership), "35 + 35 s walked in total");
    }

    #[test]
    fn a_fresh_fix_while_walking_restarts_the_count() {
        let mut membership = membership();
        heartbeats(&mut membership, 0, 50, MotionState::Walking, &fix_at(5));
        heartbeats(&mut membership, 50, 100, MotionState::Walking, &fix_at(48));
        assert!(fix_held(&membership), "50 s of walking since the 48 s fix");
    }
}
