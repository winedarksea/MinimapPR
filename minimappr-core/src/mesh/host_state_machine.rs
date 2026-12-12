//! The host role: transport policy, membership, the session event log and
//! its replication, chirp rounds and islands, the call pipeline, entity
//! updates, the classification rota and thermal relief (handover online,
//! shedding on the hotspot). Message handling lives in
//! [`super::host_message_handling`]; `new_session` and settings publication
//! in [`super::session_settings_application`].

use std::collections::BTreeMap;

use crate::protocol::detection_messages::{BirdEntityUpdate, EntityCallSource};
use crate::protocol::mesh_messages::{ClassificationRota, EventLogAppend, HostAnnouncement, HostHandover, TransportNotice};
use crate::protocol::session_messages::NodeDescriptor;
use crate::protocol::wire_codes::{BirdEntityState, SessionChangeReasonCode, SessionTransportCode};
use crate::protocol::{FieldMessage, NodeId};

use super::call_pipeline::{CallContext, CallPipeline, ClipSetLocalizer, LocalizedCallRecord};
use super::call_solve::{CallSolveExecution, CallSolveJob, CallSolveOutcome};
use super::classification_rota::clumps_from_layout;
use super::config::{MeshConfig, DEVICE_SAMPLE_RATE_HZ};
use super::event_log::SessionEventLog;
use super::fix_contour::{published_contour, relative_horizontal_sigma_m};
use super::host_entity_tracking::{node_set_is_collinear, ClusterReportingNode, EntityUpdateContext, HostEntityTracking};
use super::host_membership::SessionMembership;
use super::host_restoration::restore_from_mirror;
use super::host_sync_pipeline::{HostSyncPipeline, SyncRecord};
use super::host_transport_policy::{CellLinkQuality, HostTransportPolicy, SessionTransportPreference, TransportDecision};
use super::local_tangent_plane::LocalTangentPlane;
use super::session_settings_application::{apply_session_chirp_settings, latest_session_settings_in_log};
use super::{MeshMilliseconds, MessageRecipient, OutboundMessage};
use crate::protocol::mesh_messages::EventLogEntry;
use crate::protocol::session_settings_messages::SessionSettings;

/// A successor's call and bird entity ids start at `term << 32`.
const CALL_ID_TERM_SHIFT_BITS: u32 = 32;
/// A successor's round, readiness-query and clip-request ids (`u32` on the
/// wire) start at `term << 20`: room for 2^20 per term, and the high bits
/// keep terms apart for 4096 terms before wrapping.
const MESSAGE_ID_TERM_SHIFT_BITS: u32 = 20;

#[path = "host_call_solving.rs"]
mod call_solving;

/// What a node knows when it becomes host.
#[derive(Debug, Clone, Copy)]
pub struct HostTakeover<'mirror> {
    pub host_node_id: NodeId,
    pub mirror_entries: &'mirror [EventLogEntry],
    pub host_term: u32,
    pub reason: SessionChangeReasonCode,
    pub preference: SessionTransportPreference,
    pub cell: CellLinkQuality,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HostInput {
    Tick,
    MessageReceived { from: NodeId, message: FieldMessage },
    CellLinkChanged(CellLinkQuality),
    RelayRefusedSessionCap,
    OwnThermalHeadroom(f32),
    /// A `HostAction::SolveCall` job's outcome.
    CallSolved(CallSolveOutcome),
}

#[derive(Debug, Clone, PartialEq)]
pub enum HostAction {
    Send(OutboundMessage),
    SwitchTransport(TransportDecision),
    /// Hot host on the hotspot path: stop classifying and drawing the map.
    ShedLocalClassification,
    /// This device is no longer host (handover sent, or a newer term seen).
    StepDown { successor: Option<NodeId> },
    /// Run this solve with no host state held; return `HostInput::CallSolved`.
    SolveCall(CallSolveJob),
}

#[derive(Debug, Clone)]
pub struct FieldHostStateMachine {
    pub host_node_id: NodeId,
    pub host_term: u32,
    pub config: MeshConfig,
    pub membership: SessionMembership,
    pub event_log: SessionEventLog,
    pub sync: HostSyncPipeline,
    pub calls: CallPipeline,
    pub transport: HostTransportPolicy,
    pub(super) next_bird_entity_id: u64,
    /// Server-track tracker + entity registry per island (W4-port-server-track).
    pub entities: HostEntityTracking,
    last_announcement_ms: Option<MeshMilliseconds>,
    published_call_records: usize,
    pub stepped_down: bool,
    pub shed_classification: bool,
    rota_epoch: u32,
    published_rotas: BTreeMap<u32, ClassificationRota>,
    pub catch_up_requests_served: u64,
    own_thermal_headroom: f32,
    /// Newest published `SessionSettings` (`session_settings_application`).
    pub session_settings: Option<SessionSettings>,
}

impl FieldHostStateMachine {
    pub(super) fn with_parts(host_node_id: NodeId, host_term: u32, config: MeshConfig, transport: HostTransportPolicy) -> Self {
        Self {
            host_node_id,
            host_term,
            config,
            membership: SessionMembership::default(),
            event_log: SessionEventLog::default(),
            sync: HostSyncPipeline::default(),
            calls: CallPipeline::default(),
            transport,
            next_bird_entity_id: 0,
            entities: HostEntityTracking::default(),
            last_announcement_ms: None,
            published_call_records: 0,
            stepped_down: false,
            shed_classification: false,
            rota_epoch: 0,
            published_rotas: BTreeMap::new(),
            catch_up_requests_served: 0,
            own_thermal_headroom: 1.0,
            session_settings: None,
        }
    }

    pub fn self_path_length_for(&self, descriptor: &NodeDescriptor) -> f64 {
        let sync = &self.config.island_sync;
        sync.self_path_length_by_platform_m
            .get(&descriptor.platform_name)
            .copied()
            .unwrap_or(sync.default_self_path_length_m)
    }

    /// Take over from a mirror (handover or host death).
    pub fn take_over(takeover: HostTakeover<'_>, config: MeshConfig, now_ms: MeshMilliseconds) -> (Self, Vec<HostAction>) {
        let HostTakeover { host_node_id, mirror_entries, host_term, reason, preference, cell } = takeover;
        let restored = restore_from_mirror(mirror_entries);
        let inherited = restored.active_transport.unwrap_or(SessionTransportCode::CloudRelay);
        let transport = HostTransportPolicy::inherit(preference, cell, inherited);
        let mut host = Self::with_parts(host_node_id, host_term.max(restored.highest_host_term + 1), config, transport);
        host.session_settings = latest_session_settings_in_log(mirror_entries);
        // The successor schedules the session's chirp, not its own config's
        // (a record its build cannot read leaves the config as given).
        if let Some(settings) = &host.session_settings {
            let _ = apply_session_chirp_settings(&mut host.config.scheduler, &settings.chirp);
        }
        host.event_log = restored.event_log;
        host.membership = restored.membership;
        // Same ENU origin as the dead host, so restored entities, published
        // positions and new fixes share one map frame.
        host.sync.local_plane = restored.local_plane_origin_deg.map(|(latitude, longitude)| LocalTangentPlane::new(latitude, longitude));
        if host.config.entity_tracking.enabled {
            let config = &host.config;
            host.entities.restore_entities(&restored.entities, &restored.clock_models, &restored.layouts, &config.entity_tracking, &config.entity_contour, &config.fix_covariance_calibration, now_ms);
        }
        // Call and entity ids stay unique across terms (records outlive their
        // host, and the dead host may have published entities no mirror has).
        let term_id_floor = u64::from(host.host_term) << CALL_ID_TERM_SHIFT_BITS;
        host.next_bird_entity_id = restored.highest_bird_entity_id.max(term_id_floor);
        host.calls.matcher.reserve_call_ids_through(term_id_floor);
        let term_message_id_floor = host.host_term.wrapping_shl(MESSAGE_ID_TERM_SHIFT_BITS);
        host.sync.reserve_round_ids_from(term_message_id_floor);
        host.calls.reserve_message_ids_from(term_message_id_floor);
        for node in host.membership.members.keys().copied().collect::<Vec<_>>() {
            host.membership.note_heard(node, now_ms);
        }
        let mut actions = Vec::new();
        let announcement = host.announcement(reason);
        host.append(&FieldMessage::HostAnnouncement(announcement));
        actions.push(HostAction::SwitchTransport(TransportDecision {
            transport: host.transport.active(),
            reason,
            clip_fetch_enabled: host.transport.clip_fetch_enabled(),
        }));
        actions.extend(host.broadcast_announcement(reason, now_ms));
        (host, actions)
    }

    pub(super) fn append(&mut self, record: &FieldMessage) -> Option<u64> {
        self.event_log.append(self.host_term, record)
    }

    fn announcement(&self, reason: SessionChangeReasonCode) -> HostAnnouncement {
        HostAnnouncement {
            host_node_id: self.host_node_id,
            host_term: self.host_term,
            event_log_head_sequence: self.event_log.head_sequence(),
            transport: self.transport.active(),
            reason,
        }
    }

    fn broadcast_announcement(&mut self, reason: SessionChangeReasonCode, now_ms: MeshMilliseconds) -> Vec<HostAction> {
        self.last_announcement_ms = Some(now_ms);
        vec![HostAction::Send(OutboundMessage::control(
            MessageRecipient::AllNodes,
            FieldMessage::HostAnnouncement(self.announcement(reason)),
        ))]
    }

    pub(super) fn announce_transport(&mut self, decision: TransportDecision, now_ms: MeshMilliseconds) -> Vec<HostAction> {
        let notice = TransportNotice {
            host_node_id: self.host_node_id,
            transport: decision.transport,
            reason: decision.reason,
            clip_fetch_enabled: decision.clip_fetch_enabled,
        };
        self.append(&FieldMessage::TransportNotice(notice));
        self.broadcast_announcement(decision.reason, now_ms)
    }

    pub(super) fn present_nodes(&self, now_ms: MeshMilliseconds) -> Vec<NodeId> {
        self.membership.present_nodes(now_ms, self.config.liveness.node_presence_timeout_ms)
    }

    pub(super) fn call_context<'host>(&'host self, present: &'host [NodeId]) -> CallContext<'host> {
        CallContext {
            engine: &self.sync.engine,
            membership: &self.membership,
            present,
            config: &self.config,
            clip_fetch_enabled: self.transport.clip_fetch_enabled(),
        }
    }

    fn log_sync_records(&mut self, records: Vec<SyncRecord>) {
        let mut layouts_changed = false;
        for record in records {
            let message = match record {
                SyncRecord::Islands(islands) => {
                    for island in islands {
                        self.append(&FieldMessage::IslandMembership(island));
                    }
                    continue;
                }
                SyncRecord::Layout(layout) => {
                    layouts_changed = true;
                    FieldMessage::LayoutModel(layout)
                }
                SyncRecord::Clock(clock) => FieldMessage::ClockModel(clock),
                SyncRecord::NodeMuted(node) => {
                    if let Some(member) = self.membership.members.get_mut(&node) {
                        member.muted = true;
                    }
                    FieldMessage::NodeStatusChange(crate::protocol::mesh_messages::NodeStatusChange {
                        node_id: node,
                        local_sequence: 0,
                        change: crate::protocol::wire_codes::NodeStatusChangeCode::MediaVolumeMuted,
                        device_sample_index: 0,
                    })
                }
            };
            self.append(&message);
        }
        if layouts_changed && self.config.rota.enabled {
            self.refresh_rotas();
        }
    }

    pub(super) fn refresh_rotas(&mut self) {
        let islands: Vec<_> = self.sync.engine.islands.values().cloned().collect();
        for island in islands {
            let Some(layout) = &island.layout else { continue };
            let classifiers = island
                .members
                .iter()
                .copied()
                .filter(|node| self.membership.members.get(node).is_some_and(|m| !m.mic_only))
                .collect();
            let clumps = clumps_from_layout(&layout.local_positions_m, &classifiers, self.config.rota.clump_radius_m);
            let unchanged = self.published_rotas.get(&island.island_id).is_some_and(|r| r.clumps == clumps);
            if unchanged {
                continue;
            }
            self.rota_epoch += 1;
            let rota = ClassificationRota {
                island_id: island.island_id,
                rota_epoch: self.rota_epoch,
                slot_duration_milliseconds: self.config.rota.slot_duration_ms,
                clumps,
            };
            self.published_rotas.insert(island.island_id, rota.clone());
            self.append(&FieldMessage::ClassificationRota(rota));
        }
    }

    fn entity_update_for(&mut self, record: &LocalizedCallRecord) -> BirdEntityUpdate {
        self.next_bird_entity_id += 1;
        let calibration = &self.config.fix_covariance_calibration;
        let contour = record.fix.as_ref().map_or_else(Vec::new, |fix| {
            published_contour(fix.position_m, &fix.covariance_m2, record.region_context.as_ref(), &self.config.entity_contour, calibration)
        });
        BirdEntityUpdate {
            bird_entity_id: self.next_bird_entity_id,
            event_log_sequence: self.event_log.head_sequence() + 1,
            state: if record.fix.is_some() { BirdEntityState::Pinpointed } else { BirdEntityState::HeardNearby },
            island_id: record.island_id,
            position_east_north_up_m: record.fix.as_ref().map(|fix| fix.position_m.map(|v| v as f32)),
            bearing: None,
            likelihood_contour_east_north_m: contour,
            species_belief: record.species_belief.clone(),
            just_sang: true,
            last_heard_reference_sample_index: (record.centre_reference_s.max(0.0) * DEVICE_SAMPLE_RATE_HZ) as u64,
            relative_horizontal_sigma_m: record.fix.as_ref().map(|fix| {
                relative_horizontal_sigma_m(fix.position_m, &fix.covariance_m2, record.region_context.as_ref(), calibration) as f32
            }),
            attributed_call_sources: vec![EntityCallSource { call_id: record.call_id, cluster_index: 0 }],
            detached_call_sources: Vec::new(),
        }
    }

    /// Server-track path: the call joins its bird's entity (or starts one).
    fn track_entity_for(&mut self, record: &LocalizedCallRecord, now_ms: MeshMilliseconds) {
        let reference_node = self.sync.engine.islands.get(&record.island_id).and_then(|island| island.reference_node);
        self.entities.rebase_restored_island(record.island_id, reference_node);
        let reporting_position = self
            .sync
            .engine
            .node_position_for_solve(record.classifying_node, record.received_ms, false, &self.config.island_sync)
            .map(|position| position.position_m);
        let mirror_ambiguous: Vec<bool> = record
            .clusters
            .iter()
            .map(|cluster| {
                let used: Vec<[f64; 3]> = cluster
                    .fix
                    .used_nodes
                    .iter()
                    .filter_map(|node| self.sync.engine.node_position_for_solve(*node, record.received_ms, false, &self.config.island_sync))
                    .map(|position| position.position_m)
                    .collect();
                node_set_is_collinear(&used, self.config.entity_tracking.collinear_mirror_max_aspect_ratio)
            })
            .collect();
        // In a multi-cluster window each cluster's species came from its own
        // loudest node (attribution), so that node reports it; a lone cluster
        // keeps the call's classifying node, which keeps heard-nearby matching
        // (keyed on the reporting node) stable across bouts.
        let multi_cluster = record.clusters.len() > 1;
        let cluster_reporting_nodes: Vec<ClusterReportingNode> = record
            .clusters
            .iter()
            .filter(|_| multi_cluster)
            .map(|cluster| ClusterReportingNode {
                node_id: cluster.classifying_node,
                position_m: self
                    .sync
                    .engine
                    .node_position_for_solve(cluster.classifying_node, record.received_ms, false, &self.config.island_sync)
                    .map(|position| position.position_m),
            })
            .collect();
        let context = EntityUpdateContext::for_islands(&self.config.entity_contour, &self.config.fix_covariance_calibration, self.event_log.head_sequence() + 1, &self.sync.engine);
        let updates = self.entities.on_call_record(
            record,
            reporting_position,
            &cluster_reporting_nodes,
            &mirror_ambiguous,
            &self.config.entity_tracking,
            &context,
            &mut self.next_bird_entity_id,
            now_ms,
        );
        for mut update in updates {
            update.event_log_sequence = self.event_log.head_sequence() + 1;
            self.append(&FieldMessage::BirdEntityUpdate(update));
        }
    }

    fn thermal_relief(&mut self, now_ms: MeshMilliseconds) -> Vec<HostAction> {
        if self.own_thermal_headroom >= self.config.thermal.host_relief_below_headroom {
            return Vec::new();
        }
        if self.transport.active() != SessionTransportCode::CloudRelay {
            if self.shed_classification {
                return Vec::new();
            }
            self.shed_classification = true;
            return vec![HostAction::ShedLocalClassification];
        }
        let present = self.present_nodes(now_ms);
        let successor = self
            .membership
            .succession_order()
            .into_iter()
            .filter(|node| *node != self.host_node_id && present.contains(node))
            .filter_map(|node| Some((node, self.membership.members.get(&node)?.thermal_headroom)))
            .filter(|(_, headroom)| *headroom >= self.config.thermal.successor_minimum_headroom)
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
            .map(|(node, _)| node);
        let Some(successor) = successor else { return Vec::new() };
        let handover = HostHandover {
            from_host_node_id: self.host_node_id,
            to_node_id: successor,
            host_term: self.host_term + 1,
            reason: SessionChangeReasonCode::HostThermalHeadroomLow,
            event_log_head_sequence: self.event_log.head_sequence() + 1,
        };
        self.append(&FieldMessage::HostHandover(handover.clone()));
        self.stepped_down = true;
        let mut actions = self.flush_log_broadcast();
        actions.push(HostAction::Send(OutboundMessage::control(
            MessageRecipient::AllNodes,
            FieldMessage::HostHandover(handover),
        )));
        actions.push(HostAction::StepDown { successor: Some(successor) });
        actions
    }

    fn flush_log_broadcast(&mut self) -> Vec<HostAction> {
        let entries = self.event_log.take_unbroadcast();
        if entries.is_empty() {
            return Vec::new();
        }
        vec![HostAction::Send(OutboundMessage::control(
            MessageRecipient::AllNodes,
            FieldMessage::EventLogAppend(EventLogAppend {
                host_node_id: self.host_node_id,
                host_term: self.host_term,
                host_head_sequence: self.event_log.head_sequence(),
                entries,
            }),
        ))]
    }

    fn on_tick(&mut self, now_ms: MeshMilliseconds, execution: CallSolveExecution<'_>) -> Vec<HostAction> {
        let mut actions = Vec::new();
        let present = self.present_nodes(now_ms);
        let (messages, records) = self.sync.tick(&present, &self.membership, now_ms, &self.config);
        actions.extend(messages.into_iter().map(HostAction::Send));
        self.log_sync_records(records);
        let ctx_present = present.clone();
        let mut calls = std::mem::take(&mut self.calls);
        let messages = calls.tick_with_solver(&self.call_context(&ctx_present), execution, now_ms);
        self.calls = calls;
        actions.extend(messages.into_iter().map(HostAction::Send));
        actions.extend(self.calls.take_planned_solves().into_iter().map(HostAction::SolveCall));
        self.publish_completed_calls(now_ms);
        if self.config.entity_tracking.enabled {
            let context = EntityUpdateContext::for_islands(&self.config.entity_contour, &self.config.fix_covariance_calibration, self.event_log.head_sequence() + 1, &self.sync.engine);
            let updates = self.entities.maintain(now_ms, &self.config.entity_tracking, &context);
            for mut update in updates {
                update.event_log_sequence = self.event_log.head_sequence() + 1;
                self.append(&FieldMessage::BirdEntityUpdate(update));
            }
        }
        actions.extend(self.thermal_relief(now_ms));
        if self.stepped_down {
            return actions;
        }
        actions.extend(self.flush_log_broadcast());
        let announcement_due = self
            .last_announcement_ms
            .is_none_or(|last| now_ms.saturating_sub(last) >= self.config.liveness.host_announcement_interval_ms);
        if announcement_due {
            actions.extend(self.broadcast_announcement(SessionChangeReasonCode::SessionStarted, now_ms));
        }
        actions
    }

    /// Solves run inline (simulator, tests).
    pub fn handle(&mut self, now_ms: MeshMilliseconds, input: HostInput, localizer: &dyn ClipSetLocalizer) -> Vec<HostAction> {
        self.handle_with_solver(now_ms, input, CallSolveExecution::Inline(localizer))
    }

    pub fn handle_with_solver(&mut self, now_ms: MeshMilliseconds, input: HostInput, execution: CallSolveExecution<'_>) -> Vec<HostAction> {
        if self.stepped_down {
            return Vec::new();
        }
        match input {
            HostInput::Tick => self.on_tick(now_ms, execution),
            HostInput::CallSolved(outcome) => self.on_call_solved(outcome, now_ms),
            HostInput::MessageReceived { from, message } => self.on_message(from, message, now_ms),
            HostInput::CellLinkChanged(quality) => match self.transport.on_cell_link(quality) {
                Some(decision) => {
                    let mut actions = vec![HostAction::SwitchTransport(decision)];
                    actions.extend(self.announce_transport(decision, now_ms));
                    actions
                }
                None => Vec::new(),
            },
            HostInput::RelayRefusedSessionCap => match self.transport.on_relay_cap_reached() {
                Some(decision) => {
                    let mut actions = vec![HostAction::SwitchTransport(decision)];
                    actions.extend(self.announce_transport(decision, now_ms));
                    actions
                }
                None => Vec::new(),
            },
            HostInput::OwnThermalHeadroom(headroom) => {
                self.own_thermal_headroom = headroom;
                Vec::new()
            }
        }
    }
}
