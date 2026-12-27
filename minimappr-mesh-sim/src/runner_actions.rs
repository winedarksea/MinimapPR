//! The shell side of each device: feeds world events into the node/host
//! state machines and carries out their actions (network sends, chirps,
//! listen windows, takeover, transport switches, step-down).

use minimappr_core::field_classification::config::ClassificationWindowConfig;
use minimappr_core::mesh::call_solve::run_call_solve;
use minimappr_core::mesh::message_routing::delivery_for;
use minimappr_core::mesh::host_state_machine::{FieldHostStateMachine, HostAction, HostInput, HostTakeover};
use minimappr_core::mesh::node_state_machine::{DeviceStatusChange, LocalClassification, NodeAction, NodeInput};
use minimappr_core::mesh::{MessageRecipient, OutboundMessage, TrafficClass};
use minimappr_core::protocol::mesh_messages::ChirpDirectionReport;
use minimappr_core::protocol::session_messages::GnssFix;
use minimappr_core::protocol::wire_codes::{FrequencyBandHz, SessionTransportCode, SpeciesScore};
use minimappr_core::protocol::{FieldMessage, NodeId};

use crate::acoustic_world::DEVICE_SAMPLE_RATE_HZ;
use crate::device_harness::DeviceAudioView;
use crate::run_metrics::HostTenure;
use crate::scenario::RescoreAnswerFault;
use crate::scenario_runner::{EventPayload, ScenarioRun, MILLISECONDS_PER_SECOND};
use crate::seeded_random::hashed_gaussian;
use crate::simulated_network::{ActiveTransport, OutgoingFrame};

/// Headroom changes smaller than this are not re-reported.
const HEADROOM_REPORT_STEP: f64 = 0.02;
/// Per-fix GNSS jitter on top of the device's slowly varying bias.
const GNSS_FIX_JITTER_M: f64 = 0.5;
pub(crate) const CALL_BAND_LOW_FRACTION: f64 = 0.5;
pub(crate) const CALL_BAND_HIGH_FRACTION: f64 = 2.0;

impl ScenarioRun {
    pub(crate) fn send_message(&mut self, from: usize, outbound: OutboundMessage) {
        let Ok(frame) = outbound.message.encode_frame() else { return };
        let kind = outbound.message.message_kind_id();
        let is_clip = matches!(outbound.message, FieldMessage::ClipPayload(_));
        let bulk = outbound.traffic_class == TrafficClass::Bulk;
        let recipients: Vec<usize> = match outbound.recipient {
            MessageRecipient::Node(node) => vec![node.0 as usize],
            MessageRecipient::AllNodes => (0..self.devices.len()).collect(),
        };
        let was_capped = self.network.relay_capped;
        for to in recipients {
            if to >= self.devices.len() {
                continue;
            }
            let outgoing = OutgoingFrame { from, to, frame_bytes: frame.len(), kind, bulk, is_clip };
            if let Some(arrival) = self.network.send(&outgoing, &self.world, self.now_s) {
                self.schedule(arrival, EventPayload::Deliver { to, from: NodeId(from as u32), frame: frame.clone() });
            }
        }
        if !was_capped && self.network.relay_capped {
            self.metrics.relay_cap_reached_s = Some(self.now_s);
            if let Some(host_device) = self.current_host_device() {
                self.deliver_host_input(host_device, HostInput::RelayRefusedSessionCap);
            }
        }
    }

    pub(crate) fn deliver_node_input(&mut self, device: usize, input: NodeInput) {
        if !self.network.alive[device] {
            return;
        }
        let now_ms = self.now_ms();
        let sample_now = self.world.devices[device].sample_index_at(self.now_s).max(0.0) as u64;
        let simulated = &mut self.devices[device];
        let view = DeviceAudioView { world: &self.world, device, now_s: self.now_s, sensor_frames: &simulated.motion_sensors.ring };
        let actions = simulated.node.handle(now_ms, sample_now, input, &view);
        self.apply_node_actions(device, actions);
    }

    pub(crate) fn deliver_node_status(&mut self, device: usize, change: DeviceStatusChange) {
        self.deliver_node_input(device, NodeInput::DeviceStatus(change));
    }

    pub(crate) fn deliver_host_input(&mut self, device: usize, input: HostInput) {
        let now_ms = self.now_ms();
        let Some(host) = self.devices[device].host.as_mut() else { return };
        let actions = host.handle(now_ms, input, &self.localizer);
        self.apply_host_actions(device, actions);
    }

    fn apply_node_actions(&mut self, device: usize, actions: Vec<NodeAction>) {
        for action in actions {
            match action {
                NodeAction::Send(outbound) => self.send_message(device, outbound),
                NodeAction::EmitChirp { round_id, emit_at_ms, .. } => {
                    self.schedule(emit_at_ms as f64 / MILLISECONDS_PER_SECOND, EventPayload::ChirpEmission { device, round_id })
                }
                NodeAction::ListenForChirpRound { round_id, listen_until_ms, .. } => {
                    self.devices[device].listening_rounds.insert(round_id);
                    self.schedule(listen_until_ms as f64 / MILLISECONDS_PER_SECOND, EventPayload::ListenEnd { device, round_id });
                }
                NodeAction::BecomeHost { host_term, reason } => {
                    if self.devices[device].host.is_some() {
                        continue;
                    }
                    let entries = self.devices[device].node.mirror.entries().to_vec();
                    let takeover = HostTakeover {
                        host_node_id: NodeId(device as u32),
                        mirror_entries: &entries,
                        host_term,
                        reason,
                        preference: self.spec.transport_preference,
                        cell: self.network.cell[device],
                    };
                    let (host, host_actions) = FieldHostStateMachine::take_over(takeover, self.spec.mesh.clone(), self.now_ms());
                    self.metrics.host_tenures.push(HostTenure { device, host_term: host.host_term, started_s: self.now_s });
                    self.devices[device].host = Some(host);
                    self.apply_host_actions(device, host_actions);
                }
                NodeAction::UserNotice(notice) => self.metrics.notices.push((self.now_s, device, notice)),
                // The simulator has no device lock: measure inline.
                NodeAction::MeasureReadinessWindow(pending) => self.send_message(device, pending.measure_into_answer()),
                // The phone's classifier thread, inline: the window from this device's truth.
                NodeAction::RescoreWindow(request) => {
                    let faulted = self.metrics.faulted_rescore_requests.contains(&(request.request_id, device));
                    let answer = match self.spec.rescore_answer_fault.filter(|_| faulted) {
                        Some(RescoreAnswerFault::NeverAnswered) => continue,
                        Some(RescoreAnswerFault::AnsweredBusy) => crate::node_rescore::busy_answer(&request),
                        None => crate::node_rescore::rescore_from_truth(&self.world, device, &request),
                    };
                    self.deliver_node_input(device, NodeInput::WindowRescored(answer));
                }
            }
        }
    }

    /// Picks the first rescore request of a batch for the scenario's
    /// rescore fault; returns whether it picked one.
    fn pick_faulted_rescore_request(&mut self, outbound: &OutboundMessage) -> bool {
        let (Some(_), FieldMessage::LocoOcclusionRequest(request)) = (self.spec.rescore_answer_fault, &outbound.message) else { return false };
        self.metrics.faulted_rescore_requests.push((request.request_id, request.target_node_id.0 as usize));
        true
    }

    pub(crate) fn apply_host_actions(&mut self, device: usize, actions: Vec<HostAction>) {
        // A call's rescore requests leave in one action batch.
        let mut batch_rescore_faulted = false;
        for action in actions {
            match action {
                HostAction::Send(outbound) => {
                    if !batch_rescore_faulted {
                        batch_rescore_faulted = self.pick_faulted_rescore_request(&outbound);
                    }
                    self.send_message(device, outbound)
                }
                HostAction::SwitchTransport(decision) => {
                    let transport = match decision.transport {
                        SessionTransportCode::CloudRelay => ActiveTransport::Relay,
                        SessionTransportCode::LocalHotspot => match self.network.transport {
                            ActiveTransport::LocalHotspot { host_device, started_s } if host_device == device => {
                                ActiveTransport::LocalHotspot { host_device, started_s }
                            }
                            _ => ActiveTransport::LocalHotspot { host_device: device, started_s: self.now_s },
                        },
                        _ => ActiveTransport::Unavailable,
                    };
                    if transport != self.network.transport {
                        self.network.transport = transport;
                        self.metrics.transport_changes.push((self.now_s, transport));
                    }
                }
                HostAction::ShedLocalClassification => self.deliver_node_status(device, DeviceStatusChange::ShedClassification),
                // Inline-solving hosts never hand a solve out; one that did
                // is solved here, as the phone's worker would.
                HostAction::SolveCall(job) => {
                    let outcome = run_call_solve(job, &self.localizer);
                    self.deliver_host_input(device, HostInput::CallSolved(outcome));
                }
                HostAction::StepDown { .. } => {
                    if let Some(host) = self.devices[device].host.take() {
                        self.metrics.retired_hosts.push((device, host));
                    }
                }
            }
        }
    }

    pub(crate) fn deliver_frame(&mut self, to: usize, from: NodeId, frame: &[u8]) {
        if !self.network.alive[to] {
            return;
        }
        let Some(message) = Self::decode(frame) else { return };
        let delivery = delivery_for(&message);
        let (to_host, to_node) = (delivery.to_host, delivery.to_node);
        if to_host && self.devices[to].host.is_some() {
            self.deliver_host_input(to, HostInput::MessageReceived { from, message: message.clone() });
        }
        if to_node {
            self.deliver_node_input(to, NodeInput::MessageReceived { from, message });
        }
    }

    pub(crate) fn tick_device(&mut self, device: usize) {
        let link_up = self.network.link_up(device, &self.world, self.now_s);
        if self.devices[device].reported_link_up != Some(link_up) {
            self.devices[device].reported_link_up = Some(link_up);
            self.deliver_node_input(device, NodeInput::TransportLinkChanged { link_up });
        }
        if self.world.devices[device].spec.reports_motion {
            let motion = self.devices[device].motion_sensors.advance(&self.world, device, self.now_s);
            if self.devices[device].motion_sensors.reported != Some(motion) {
                self.devices[device].motion_sensors.reported = Some(motion);
                self.deliver_node_status(device, DeviceStatusChange::Motion(motion));
            }
        }
        if let Some(ramp) = self.world.devices[device].spec.thermal_ramp {
            let headroom = ramp.headroom_at(self.now_s);
            let reported = self.devices[device].reported_headroom;
            if reported.is_none_or(|last| (last - headroom).abs() >= HEADROOM_REPORT_STEP) {
                self.devices[device].reported_headroom = Some(headroom);
                self.deliver_node_status(device, DeviceStatusChange::ThermalHeadroom(headroom as f32));
                if self.devices[device].host.is_some() {
                    self.deliver_host_input(device, HostInput::OwnThermalHeadroom(headroom as f32));
                }
                if self.devices[device].node.mic_only && !self.metrics.mic_only_since.contains_key(&device) {
                    self.metrics.mic_only_since.insert(device, self.now_s);
                }
            }
        }
        let stalls: Vec<_> = self.world.devices[device].stalls.iter().filter(|s| s.time_s <= self.now_s).copied().collect();
        while self.devices[device].reported_stall_count < stalls.len() {
            let stall = stalls[self.devices[device].reported_stall_count];
            self.devices[device].reported_stall_count += 1;
            self.metrics.stalls_applied.push((stall.time_s, device, stall.reported));
            if stall.reported {
                self.deliver_node_status(device, DeviceStatusChange::CaptureGapReported);
            }
        }
        let fix_due = self.devices[device]
            .last_gnss_fix_s
            .is_none_or(|last| self.now_s - last >= self.world.config.gnss_fix_interval_s);
        if fix_due {
            self.devices[device].last_gnss_fix_s = Some(self.now_s);
            let fix_index = self.devices[device].gnss_fix_count;
            self.devices[device].gnss_fix_count += 1;
            let truth = &self.world.devices[device];
            let position = self.world.position(device, self.now_s);
            let jitter = |axis: u64| GNSS_FIX_JITTER_M * hashed_gaussian(self.seed, "gnss_jitter", device as u64 * 2 + axis, fix_index);
            let east_north = [position[0] + truth.gps_bias_m[0] + jitter(0), position[1] + truth.gps_bias_m[1] + jitter(1)];
            let (latitude_deg, longitude_deg) = self.site_plane.geodetic_from_east_north(east_north);
            let fix = GnssFix {
                latitude_deg,
                longitude_deg,
                altitude_m: position[2] as f32,
                horizontal_accuracy_m: truth.spec.gps_error_sigma_m.max(GNSS_FIX_JITTER_M) as f32,
                fix_device_sample_index: truth.sample_index_at(self.now_s).max(0.0) as u64,
            };
            self.deliver_node_status(device, DeviceStatusChange::GnssFix(fix));
        }
        self.deliver_node_input(device, NodeInput::Tick);
        if self.devices[device].host.is_some() {
            self.deliver_host_input(device, HostInput::Tick);
        }
    }

    /// Every call that opens a Stage-1 trigger on `device` inside the
    /// classification window starting at `window_start_s`, as the window
    /// scheduler would list them (strongest first up to its cap, then in
    /// time order). Calls in one window must all show up: a countersinging
    /// answer 1.6 s later sits in the same 3 s window and exercises the
    /// host's onset-list matching rule.
    fn stage1_onsets_in_window(&self, device: usize, window_start_s: f64) -> Vec<u64> {
        let config = &self.world.config;
        let window_end_s = window_start_s + config.classification_window_s;
        let truth = &self.world.devices[device];
        let mut onsets_with_snr: Vec<(f64, u64)> = (0..self.world.calls.len())
            .filter_map(|call| {
                let snr = self.world.call_snr_db(call, device);
                let spec = &self.world.calls[call];
                let arrival = self.world.arrival_time(spec.time_s, spec.position_m, device);
                let inside = arrival >= window_start_s && arrival < window_end_s;
                (inside && snr >= config.stage1_trigger_snr_db).then(|| (snr, truth.sample_index_at(arrival).max(0.0) as u64))
            })
            .collect();
        onsets_with_snr.sort_by(|a, b| b.0.total_cmp(&a.0));
        onsets_with_snr.truncate(ClassificationWindowConfig::default().maximum_reported_onsets_per_window);
        let mut onsets: Vec<u64> = onsets_with_snr.into_iter().map(|(_, sample)| sample).collect();
        onsets.sort_unstable();
        onsets
    }

    pub(crate) fn call_reaches_classifier(&mut self, device: usize, call: usize) {
        if !self.network.alive[device] {
            return;
        }
        let config = &self.world.config;
        let snr = self.world.call_snr_db(call, device);
        if snr < config.stage1_trigger_snr_db {
            return;
        }
        self.metrics.stage1_triggers.entry(call).or_default().push(device);
        let spec = self.world.calls[call].clone();
        let arrival = self.world.arrival_time(spec.time_s, spec.position_m, device);
        let truth = &self.world.devices[device];
        let trigger_sample = truth.sample_index_at(arrival).max(0.0) as u64;
        let window_sample_count = (config.classification_window_s * DEVICE_SAMPLE_RATE_HZ) as u64;
        let coverage_samples = (config.classification_window_minimum_post_trigger_coverage_s * DEVICE_SAMPLE_RATE_HZ) as u64;
        let absorbed = self.devices[device]
            .last_classified_window_first_sample
            .is_some_and(|first| trigger_sample >= first && trigger_sample + coverage_samples <= first + window_sample_count);
        if absorbed {
            return;
        }
        if !self.devices[device].node.has_classification_duty(trigger_sample) {
            return;
        }
        self.metrics.classifier_runs.entry(call).or_default().push(device);
        if snr < config.classifier_detection_snr_db {
            return;
        }
        // The trigger opens at the arrival: it is the window's anchor. The
        // stand-in has no note structure, so each call is one onset.
        let window_start = arrival - config.classification_window_pre_roll_s;
        let window_first_sample = truth.sample_index_at(window_start).max(0.0) as u64;
        let onset_device_sample_indices = self.stage1_onsets_in_window(device, window_start);
        self.devices[device].last_classified_window_first_sample = Some(window_first_sample);
        let classification = LocalClassification {
            window_first_device_sample_index: window_first_sample,
            window_sample_count: window_sample_count as u32,
            classifier_model_id: crate::scenario_runner::SIMULATED_CLASSIFIER_MODEL_ID,
            species_scores: vec![SpeciesScore { label_id: spec.species_label, score: spec.classifier_score }],
            stage1_contrast_db: snr as f32,
            stage1_active_band: Some(FrequencyBandHz {
                low_hz: (spec.centre_frequency_hz * CALL_BAND_LOW_FRACTION) as f32,
                high_hz: (spec.centre_frequency_hz * CALL_BAND_HIGH_FRACTION) as f32,
            }),
            anchor_onset_device_sample_index: Some(trigger_sample),
            onset_device_sample_indices,
            regionally_unlikely_in: None,
        };
        self.metrics.detections_by_call.entry(call).or_default().push(device);
        self.deliver_node_input(device, NodeInput::ClassifierFired(classification));
        let key = (NodeId(device as u32), self.devices[device].node.counters.detections_made);
        self.metrics.generated_detections.push((key, device, self.now_s));
        self.metrics.call_index_by_detection.insert(key, call);
    }

    pub(crate) fn emit_chirp(&mut self, emitter: usize, round_id: u32) {
        if !self.network.alive[emitter] {
            return;
        }
        let emission_s = self.now_s;
        let emission_sample = self.world.devices[emitter].sample_index_at(emission_s).round();
        self.devices[emitter].own_emissions.entry(round_id).or_insert(emission_sample);
        let occurrence = self.devices[emitter]
            .round_arrivals
            .get(&round_id)
            .map_or(0, |arrivals| arrivals.iter().filter(|a| a.emitter_node_id.0 as usize == emitter).count()) as u64;
        let source = self.world.position(emitter, emission_s);
        for listener in 0..self.devices.len() {
            if !self.network.alive[listener] {
                continue;
            }
            let snr = self.world.chirp_snr_db(emitter, listener, emission_s);
            if snr < self.world.config.chirp_detection_minimum_snr_db {
                continue;
            }
            let arrival_s = if listener == emitter {
                emission_s + self.world.devices[emitter].spec.self_path_length_m / self.world.sound_speed_mps
            } else {
                self.world.arrival_time(emission_s, source, listener)
            };
            let std_s = self.world.timing_std_s(snr, self.world.config.chirp_pick_std_at_reference_s);
            let noise = hashed_gaussian(self.seed, "chirp_pick", (round_id as u64) << 20 | (emitter as u64) << 10 | listener as u64, occurrence);
            let sample = self.world.devices[listener].sample_index_at(arrival_s) + noise * std_s * DEVICE_SAMPLE_RATE_HZ;
            let index = sample.round();
            self.devices[listener].round_arrivals.entry(round_id).or_default().push(
                minimappr_core::protocol::session_messages::ChirpArrival {
                    emitter_node_id: NodeId(emitter as u32),
                    arrival_device_sample_index: index.max(0.0) as u64,
                    arrival_fractional_sample: (sample - index) as f32,
                    peak_to_noise_db: snr as f32,
                },
            );
        }
    }

    pub(crate) fn end_listen(&mut self, device: usize, round_id: u32) {
        if !self.devices[device].listening_rounds.remove(&round_id) {
            return;
        }
        let arrivals = self.devices[device].round_arrivals.remove(&round_id).unwrap_or_default();
        let own_emission = self.devices[device].own_emissions.remove(&round_id);
        let heard_self = arrivals.iter().any(|a| a.emitter_node_id.0 as usize == device);
        if self.devices[device].chirp_direction_enabled {
            self.send_direction_reports(device, round_id, &arrivals);
        }
        let round = minimappr_core::mesh::node_state_machine::LocalChirpRound {
            round_id,
            own_emission_device_sample_index: own_emission.map(|sample| sample.max(0.0) as u64),
            arrivals,
            own_chirp_inaudible: own_emission.is_some() && !heard_self,
        };
        self.deliver_node_input(device, NodeInput::ChirpRoundHeard(round));
    }

    fn send_direction_reports(&mut self, device: usize, round_id: u32, arrivals: &[minimappr_core::protocol::session_messages::ChirpArrival]) {
        let Some(host_device) = self.current_host_device() else { return };
        let mut emitters: Vec<usize> = arrivals.iter().map(|a| a.emitter_node_id.0 as usize).filter(|e| *e != device).collect();
        emitters.dedup();
        for emitter in emitters {
            let (from, to) = (self.world.position(device, self.now_s), self.world.position(emitter, self.now_s));
            let true_azimuth = (to[1] - from[1]).atan2(to[0] - from[0]).to_degrees();
            let config = &self.world.config;
            let heading_error = config.chirp_direction_heading_std_deg * hashed_gaussian(self.seed, "chirp_heading", round_id as u64, device as u64);
            let doa_noise = config.chirp_direction_noise_std_deg * hashed_gaussian(self.seed, "chirp_doa", round_id as u64, (device * 64 + emitter) as u64);
            let error = heading_error + doa_noise;
            let report = ChirpDirectionReport {
                round_id,
                reporting_node_id: NodeId(device as u32),
                emitter_node_id: NodeId(emitter as u32),
                world_azimuth_deg: (true_azimuth + error) as f32,
                azimuth_standard_deviation_deg: self.world.config.chirp_direction_heading_std_deg.hypot(self.world.config.chirp_direction_noise_std_deg) as f32,
            };
            self.send_message(
                device,
                OutboundMessage::control(MessageRecipient::Node(NodeId(host_device as u32)), FieldMessage::ChirpDirectionReport(report)),
            );
        }
    }
}
