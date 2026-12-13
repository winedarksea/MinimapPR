//! Node reactions to inbound messages: join acceptance, host announcements
//! and handover, event-log appends (which also acknowledge detections and
//! deliver clock models, rotas and membership), chirp schedules, readiness
//! queries and clip requests.

use crate::protocol::detection_messages::{ClipPayload, ReadinessAnswer};
use crate::protocol::mesh_messages::EventLogEntry;
use crate::protocol::wire_codes::FrequencyBandHz;
use crate::protocol::{FieldMessage, NodeId};

use super::clock_mapping::NodeClockMapping;
use super::config::DEVICE_SAMPLE_RATE_HZ;
use super::event_log::decode_entry;
use super::host_membership::descriptor_is_host_eligible;
use super::session_settings_application::{apply_session_chirp_settings, latest_session_settings_in_log, supersedes};
use super::node_state_machine::{
    FieldNodeStateMachine, LocalAudioReadiness, LocalReadinessWindow, NodeAction, NodeAudioWindowSource, NodeUserNotice,
    PendingReadinessMeasurement, ScheduledChirpSlot,
};
use super::{MeshMilliseconds, MessageRecipient, OutboundMessage};

const SAMPLES_PER_MILLISECOND: u64 = (DEVICE_SAMPLE_RATE_HZ as u64) / 1_000;

impl FieldNodeStateMachine {
    /// Own detections in entries a newer term discarded go back in the outbox.
    fn requeue_discarded(&mut self, discarded: &[EventLogEntry]) {
        for entry in discarded {
            if let Some(FieldMessage::DetectionEvent(detection)) = decode_entry(entry) {
                if detection.node_id == self.node_id {
                    self.outbox.push(detection);
                }
            }
        }
    }

    fn apply_logged_record(&mut self, record: FieldMessage, device_sample_index_now: u64) {
        match record {
            FieldMessage::DetectionEvent(detection) if detection.node_id == self.node_id => {
                self.outbox.acknowledge((detection.node_id, detection.local_sequence));
            }
            FieldMessage::ClockModel(model) => {
                if let Some(estimate) = model.node_clocks.iter().find(|clock| clock.node_id == self.node_id) {
                    let postdates_invalidation = self
                        .invalidated_after_sample
                        .is_none_or(|marker| estimate.anchor_node_sample_index > marker);
                    if postdates_invalidation {
                        self.own_clock = Some(NodeClockMapping::from_wire(model.clock_epoch, estimate));
                    }
                }
            }
            FieldMessage::ClassificationRota(rota) => self.apply_logged_rota(rota, device_sample_index_now),
            FieldMessage::IslandMembership(island) => self.apply_logged_island_membership(&island, device_sample_index_now),
            // A record this build cannot apply (unknown code) is not
            // adopted, so the device shell keeps refusing to range on it.
            FieldMessage::SessionSettings(settings) if supersedes(&settings, self.session_settings.as_ref()) => {
                if apply_session_chirp_settings(&mut self.config.scheduler, &settings.chirp).is_ok() {
                    self.session_settings = Some(settings);
                }
            }
            FieldMessage::SessionMemberRecord(record) => {
                if descriptor_is_host_eligible(&record.node_descriptor) && !self.succession.contains(&record.node_id) {
                    self.succession.push(record.node_id);
                }
                if record.node_id == self.node_id {
                    self.joined = true;
                }
            }
            _ => {}
        }
    }

    /// Settings adopted from a discarded log tail must not outlive it: the
    /// newest epoch left in the mirror is re-applied, so the new host's own
    /// next epoch (numbered from its shorter log) is not refused as stale.
    fn rederive_session_settings_from_mirror(&mut self) {
        let remaining = latest_session_settings_in_log(self.mirror.entries());
        let epoch_of = |settings: Option<&crate::protocol::session_settings_messages::SessionSettings>| settings.map(|settings| settings.settings_epoch);
        if epoch_of(remaining.as_ref()) == epoch_of(self.session_settings.as_ref()) {
            return;
        }
        // Mirrored records were applicable when adopted, so this re-apply
        // only fails on a record this node never adopted; keep it unadopted.
        let applied = remaining.as_ref().is_none_or(|settings| apply_session_chirp_settings(&mut self.config.scheduler, &settings.chirp).is_ok());
        self.session_settings = if applied { remaining } else { None };
    }

    pub(super) fn on_message(
        &mut self,
        from: NodeId,
        message: FieldMessage,
        now_ms: MeshMilliseconds,
        device_sample_index_now: u64,
        audio: &dyn NodeAudioWindowSource,
    ) -> Vec<NodeAction> {
        self.link.note_message_from(from, now_ms);
        match message {
            FieldMessage::JoinAccepted(accepted) => {
                self.joined = true;
                self.link.host_head_sequence = self.link.host_head_sequence.max(accepted.event_log_head_sequence);
                Vec::new()
            }
            FieldMessage::HostAnnouncement(announcement) => {
                let order = |node: NodeId| self.succession.iter().position(|n| *n == node).unwrap_or(usize::MAX);
                let announcer_wins_tie = order(announcement.host_node_id) < order(self.link.host_node_id);
                let host_term_before = self.link.host_term;
                let outcome = self.link.on_announcement(&announcement, announcer_wins_tie, now_ms);
                let mut actions = Vec::new();
                if !outcome.accepted {
                    return actions;
                }
                if outcome.host_changed || self.link.host_term != host_term_before {
                    self.drop_rota_for_host_change(device_sample_index_now);
                }
                if outcome.host_changed {
                    // Entries of the new host's term may be a same-term
                    // rival's (simultaneous takeover); the winner resends them.
                    let mut discarded = self.mirror.truncate_from_term(announcement.host_term);
                    if announcement.event_log_head_sequence < self.mirror.head_sequence() {
                        discarded.extend(self.mirror.truncate_to(announcement.event_log_head_sequence));
                    }
                    self.requeue_discarded(&discarded);
                    if !discarded.is_empty() {
                        self.rederive_session_settings_from_mirror();
                    }
                }
                if outcome.rejoined_from_solo {
                    self.counters.rejoins += 1;
                    actions.push(NodeAction::UserNotice(NodeUserNotice::Rejoined));
                }
                if outcome.host_changed {
                    self.joined = false;
                }
                if announcement.event_log_head_sequence > self.mirror.head_sequence() {
                    actions.extend(self.request_catch_up(now_ms));
                }
                actions
            }
            FieldMessage::HostHandover(handover) if handover.to_node_id == self.node_id => {
                self.counters.takeovers += 1;
                self.link.adopt_self_as_host(self.node_id, handover.host_term, now_ms);
                self.drop_rota_for_host_change(device_sample_index_now);
                vec![NodeAction::BecomeHost { host_term: handover.host_term, reason: handover.reason }]
            }
            FieldMessage::EventLogAppend(append) => {
                // A same-term append from a host we do not follow is a tie
                // loser's: its `(sequence, term)` pairs would pass as ours.
                let from_same_term_rival = append.host_term == self.link.host_term && append.host_node_id != self.link.host_node_id;
                if append.host_term < self.link.host_term || from_same_term_rival {
                    return Vec::new();
                }
                self.link.host_head_sequence = self.link.host_head_sequence.max(append.host_head_sequence);
                let outcome = self.mirror.apply(&append);
                self.requeue_discarded(&outcome.discarded_entries);
                for record in outcome.applied_records {
                    self.apply_logged_record(record, device_sample_index_now);
                }
                match outcome.catch_up_since {
                    Some(_) => {
                        self.last_catch_up_request_ms = None;
                        self.request_catch_up(now_ms)
                    }
                    None => Vec::new(),
                }
            }
            FieldMessage::ChirpSchedule(schedule) => {
                let round_start_ms = schedule.round_start_host_sample_index / SAMPLES_PER_MILLISECOND;
                let mut actions = Vec::new();
                let mut listen_until_ms = round_start_ms;
                let mut listen_slots = Vec::with_capacity(schedule.slots.len());
                for slot in &schedule.slots {
                    let slot_ms = round_start_ms + slot.slot_offset_samples as u64 / SAMPLES_PER_MILLISECOND;
                    listen_until_ms = listen_until_ms.max(slot_ms + self.config.scheduler.slot_duration_ms);
                    listen_slots.push(ScheduledChirpSlot {
                        emitter_node_id: slot.emitter_node_id,
                        slot_start_ms: slot_ms,
                        band: FrequencyBandHz { low_hz: slot.chirp_low_hz, high_hz: slot.chirp_high_hz },
                        chirp_code_id: slot.chirp_code_id,
                    });
                    if slot.emitter_node_id == self.node_id && !self.listen_only {
                        actions.push(NodeAction::EmitChirp {
                            round_id: schedule.round_id,
                            emit_at_ms: slot_ms,
                            chirp_low_hz: slot.chirp_low_hz,
                            chirp_high_hz: slot.chirp_high_hz,
                            chirp_code_id: slot.chirp_code_id,
                        });
                    }
                }
                actions.push(NodeAction::ListenForChirpRound {
                    round_id: schedule.round_id,
                    round_start_ms,
                    listen_until_ms: listen_until_ms + self.config.scheduler.round_listen_tail_ms,
                    slots: listen_slots,
                });
                actions
            }
            FieldMessage::ReadinessQuery(query) => {
                self.counters.readiness_answers_sent += 1;
                let unmeasured_answer = |readiness: LocalAudioReadiness| ReadinessAnswer {
                    query_id: query.query_id,
                    node_id: self.node_id,
                    clock_in_sync: self.clock_in_sync(),
                    audio_still_buffered: readiness.audio_still_buffered,
                    speech: readiness.speech,
                    handling_noise: readiness.handling_noise,
                    in_band_level_over_floor_db: readiness.in_band_level_over_floor_db,
                };
                match audio.readiness_window(query.centre_device_sample_index, query.half_window_samples) {
                    LocalReadinessWindow::Answered(readiness) => {
                        vec![self.to_host(FieldMessage::ReadinessAnswer(unmeasured_answer(readiness)))]
                    }
                    LocalReadinessWindow::CopiedForMeasurement { window_pcm16, speech } => {
                        let buffered = LocalAudioReadiness { audio_still_buffered: true, speech, ..LocalAudioReadiness::not_buffered() };
                        vec![NodeAction::MeasureReadinessWindow(Box::new(PendingReadinessMeasurement {
                            unmeasured_answer: unmeasured_answer(buffered),
                            host_node_id: self.link.host_node_id,
                            window_pcm16,
                            band: query.band,
                            measurement_config: self.config.clip_fetch.readiness_measurement.clone(),
                        }))]
                    }
                }
            }
            FieldMessage::LocoOcclusionRequest(request) => self.on_rescore_request(request, audio),
            FieldMessage::ClipRequest(request) => {
                let Some(clip) = audio.encode_clip(
                    request.window_first_device_sample_index,
                    request.window_sample_count,
                    request.decimation_filter_id,
                ) else {
                    return Vec::new();
                };
                self.counters.clips_sent += 1;
                vec![NodeAction::Send(OutboundMessage::bulk(
                    MessageRecipient::Node(self.link.host_node_id),
                    FieldMessage::ClipPayload(ClipPayload {
                        request_id: request.request_id,
                        node_id: self.node_id,
                        clip_container: clip.clip_container,
                        onsets: clip.onsets,
                        sensor_frames: clip.sensor_frames,
                    }),
                ))]
            }
            _ => Vec::new(),
        }
    }
}
