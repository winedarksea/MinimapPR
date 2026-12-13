//! Remote attribution: a waiting stage after the solve (package 10). The
//! phone host has no classifier, so a multi-source call's clusters come back
//! unattributed. The host plans the attribution cascade without audio
//! (`call_rescore_localizers`), asks the phone that hears each source most
//! clearly (and has the call's model) to score its window, the other
//! sources' onsets noise-filled when LOCO needs that, and replays the
//! cascade on the answers. A late or missing answer leaves the source
//! unnamed; it never inherits the window's species.
//!
//! Trust guard: LOCO on same-band overlapped calls can name the stronger
//! species on the weaker source (echo-lag onsets stay unmasked by design,
//! songs outlast the mask, broadband fill erases the target too), so a
//! masked rescore is asked only when no target onset falls inside a mask
//! and no in-band interferer onset in the window is left unmasked.

use std::collections::BTreeMap;

use crate::classifier_chain::session_label_id::decode_session_label_id;
use crate::onset_clustering::attribution_cascade::LocoRerunBudget;
use crate::onset_clustering::attribution_decision::{band_overlap_fraction, InterfererOnset};
use crate::onset_clustering::echo_checks::SAME_BAND_MIN_OVERLAP_FRACTION;
use crate::onset_clustering::numeric::python_round_to_i64;
use crate::protocol::detection_messages::{DeviceSampleSpan, LocoOcclusionRequest, LocoRescoredSpecies};
use crate::protocol::wire_codes::{RescoreOutcomeCode, SpeciesScore};
use crate::protocol::{FieldMessage, NodeId};

use super::super::call_attribution::{attribute_window_clusters, colocated, node_centroid_m};
use super::super::call_rescore_localizers::{rescore_cluster_key, AnsweredRescoreLocalizer, PlannedRescore, PlanningLocalizer};
use super::super::clock_mapping::NodeClockMapping;
use super::super::config::{MeshAttributionConfig, DEVICE_SAMPLE_RATE_HZ};
use super::super::island_sync_engine::IslandSyncEngine;
use super::super::{MeshMilliseconds, MessageRecipient, OutboundMessage};
use super::{CallContext, CallLocalizationRequest, CallPipeline, LocalizedCallRecord, LocalizedCluster};

/// A masked seed is an interferer arrival's own sample index converted to
/// seconds, so it matches that arrival up to float rounding; half a sample
/// tells it apart from every neighbouring sample.
const MASK_SEED_MATCH_TOLERANCE_SAMPLES: f64 = 0.5;

/// One rescore request out to a phone.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct RescoreAsk {
    pub cluster_index: usize,
    pub node_id: NodeId,
    pub planned: PlannedRescore,
    /// The node's clock epoch whose mapping placed the asked window: an
    /// answer after a re-map scored other audio than the host meant.
    pub clock_epoch_at_ask: u32,
}

/// A call waiting on its phones' rescores.
#[derive(Debug, Clone)]
pub(super) struct AttributingCall {
    record: LocalizedCallRecord,
    /// The solve's request without audio (clip clocks and positions).
    request: CallLocalizationRequest,
    /// The clusters, each on its answering node.
    planned_clusters: Vec<LocalizedCluster>,
    asks: BTreeMap<u32, RescoreAsk>,
    deadline_ms: MeshMilliseconds,
}

/// Does this solved call wait for remote attribution?
pub(super) fn needs_remote_attribution(record: &LocalizedCallRecord, config: &MeshAttributionConfig) -> bool {
    config.remote_rescore.enabled
        && record.clusters.len() >= 2
        && record.clusters.iter().any(|cluster| cluster.attributed_species.is_none() && cluster.attribution_evidence.is_some())
}

/// The classifier model of the call's top label (the window's best guess).
fn call_model_id(species_belief: &[SpeciesScore]) -> Option<u16> {
    let top = species_belief.iter().max_by(|a, b| a.score.total_cmp(&b.score))?;
    decode_session_label_id(top.label_id).ok().map(|decoded| decoded.classifier_model_id)
}

/// The clip node that hears the cluster best among present members that can run `model_id`.
fn clearest_node_with_model(cluster: &LocalizedCluster, request: &CallLocalizationRequest, ctx: &CallContext<'_>, model_id: u16) -> Option<NodeId> {
    let evidence = cluster.attribution_evidence.as_ref()?;
    request
        .clips
        .iter()
        .map(|clip| clip.node_id)
        .filter(|node| ctx.present.contains(node))
        .filter(|node| {
            ctx.membership
                .members
                .get(node)
                .is_some_and(|member| !member.mic_only && member.available_classifier_model_ids.contains(&model_id))
        })
        .filter_map(|node| Some((node, *evidence.node_band_snr_db.get(&node.0.to_string())?)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(node, _)| node)
}

/// The mask around one interferer onset, in seconds into the request window.
fn mask_span_s(onset: &InterfererOnset, config: &MeshAttributionConfig) -> (f64, f64) {
    (onset.onset_seconds - config.remote_rescore.mask_pre_onset_seconds, onset.onset_seconds + config.cascade.loco_mask_max_seconds)
}

/// The masked rescore is trusted only when the mask leaves the target whole
/// and covers every in-band interferer onset in the window.
fn masked_rescore_is_trusted(
    target_index: usize,
    clusters: &[LocalizedCluster],
    masked: &[InterfererOnset],
    request: &CallLocalizationRequest,
    config: &MeshAttributionConfig,
) -> bool {
    let target = &clusters[target_index];
    let Some(target_evidence) = target.attribution_evidence.as_ref() else { return false };
    let node = target.classifying_node.0.to_string();
    let start_sample = python_round_to_i64((request.centre_reference_s - request.half_window_s) * DEVICE_SAMPLE_RATE_HZ);
    let end_sample = python_round_to_i64((request.centre_reference_s + request.half_window_s) * DEVICE_SAMPLE_RATE_HZ);
    let seconds_into_window = |span_sample: i64| (span_sample - start_sample) as f64 / DEVICE_SAMPLE_RATE_HZ;
    let target_arrivals = target_evidence.node_onset_arrivals.get(&node).cloned().unwrap_or_default();
    if !target_arrivals.is_empty() {
        let inside = target_arrivals
            .iter()
            .filter(|arrival| {
                let onset_s = seconds_into_window(arrival.span_sample);
                masked.iter().any(|seed| {
                    let (from_s, to_s) = mask_span_s(seed, config);
                    (from_s..=to_s).contains(&onset_s)
                })
            })
            .count();
        if inside as f64 / target_arrivals.len() as f64 > config.remote_rescore.max_masked_target_onset_fraction {
            return false;
        }
    }
    let Some(centroid_m) = node_centroid_m(request) else { return false };
    let lookback_samples = python_round_to_i64(config.cascade.loco_mask_max_seconds * DEVICE_SAMPLE_RATE_HZ);
    let same_onset_tolerance_s = MASK_SEED_MATCH_TOLERANCE_SAMPLES / DEVICE_SAMPLE_RATE_HZ;
    let in_target_band = |band: (f64, f64)| {
        target_arrivals.iter().any(|own| band_overlap_fraction(band, (own.band_min_hz, own.band_max_hz)) >= SAME_BAND_MIN_OVERLAP_FRACTION)
    };
    clusters.iter().enumerate().filter(|(index, _)| *index != target_index).all(|(_, other)| {
        let Some(evidence) = other.attribution_evidence.as_ref() else { return true };
        if colocated(&other.fix.position_m, &target.fix.position_m, &centroid_m, config)
            || evidence.node_band_snr_db.get(&node).copied().unwrap_or(f64::NEG_INFINITY) < config.cascade.thresholds.audible_snr_db
        {
            return true;
        }
        evidence.node_onset_arrivals.get(&node).into_iter().flatten().all(|arrival| {
            let in_window = start_sample - lookback_samples <= arrival.span_sample && arrival.span_sample < end_sample;
            let onset_s = seconds_into_window(arrival.span_sample);
            let is_masked = masked.iter().any(|seed| (seed.onset_seconds - onset_s).abs() <= same_onset_tolerance_s);
            !in_window || is_masked || !in_target_band((arrival.band_min_hz, arrival.band_max_hz))
        })
    })
}

/// Node device samples of a reference-time span, clipped to the scored window.
fn device_span(mapping: &NodeClockMapping, from_reference_s: f64, to_reference_s: f64, window: (u64, u64)) -> Option<DeviceSampleSpan> {
    let first = mapping.node_sample_index_from_reference_seconds(from_reference_s).max(window.0);
    let end = mapping.node_sample_index_from_reference_seconds(to_reference_s).min(window.1);
    (end > first).then(|| DeviceSampleSpan { first_device_sample_index: first, sample_count: (end - first) as u32 })
}

fn rescore_request(
    request_id: u32,
    node_id: NodeId,
    model_id: u16,
    mapping: &NodeClockMapping,
    request: &CallLocalizationRequest,
    masked: &[InterfererOnset],
    config: &MeshAttributionConfig,
) -> LocoOcclusionRequest {
    let half_window_s = 0.5 * config.remote_rescore.classifier_window_seconds;
    let first = mapping.node_sample_index_from_reference_seconds(request.centre_reference_s - half_window_s);
    let sample_count = (config.remote_rescore.classifier_window_seconds * DEVICE_SAMPLE_RATE_HZ).round() as u32;
    let window = (first, first + u64::from(sample_count));
    let window_start_reference_s = request.centre_reference_s - request.half_window_s;
    let masked_spans = masked
        .iter()
        .filter_map(|onset| {
            let (from_s, to_s) = mask_span_s(onset, config);
            device_span(mapping, window_start_reference_s + from_s, window_start_reference_s + to_s, window)
        })
        .collect();
    LocoOcclusionRequest {
        request_id,
        target_node_id: node_id,
        classifier_model_id: model_id,
        window_first_device_sample_index: first,
        window_sample_count: sample_count,
        masked_spans,
    }
}

impl CallPipeline {
    /// Plan a solved multi-source call's rescores; with nothing to ask the
    /// call completes now (its unattributed sources unnamed).
    pub(super) fn start_remote_attribution(&mut self, record: LocalizedCallRecord, request: CallLocalizationRequest, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) {
        let config = ctx.config.attribution;
        if self.attributing.len() >= config.remote_rescore.max_attributing_calls {
            self.counters.rescores_skipped_attributing_full += 1;
            self.completed.push(record);
            return;
        }
        // No model behind the call's label: nobody can score it.
        let Some(model_id) = call_model_id(&record.species_belief) else {
            self.completed.push(record);
            return;
        };
        let mut planned_clusters = record.clusters.clone();
        let mut answering: Vec<(usize, NodeId)> = Vec::new();
        for (index, cluster) in record.clusters.iter().enumerate() {
            if cluster.attributed_species.is_some() || cluster.attribution_evidence.is_none() {
                continue;
            }
            if let Some(node) = clearest_node_with_model(cluster, &request, ctx, model_id) {
                planned_clusters[index].classifying_node = node;
                answering.push((index, node));
            }
        }
        let planner = PlanningLocalizer::default();
        let mut planning_scratch = planned_clusters.clone();
        attribute_window_clusters(&request, &mut planning_scratch, &planner, &config, &mut LocoRerunBudget::default());
        let unmasked_asked = planner.unmasked_asked.into_inner();
        let masked_asked = planner.masked_asked.into_inner();
        let mut asks = BTreeMap::new();
        let mut messages = Vec::new();
        for (index, node) in answering {
            // The cap counts requests sent, so a skipped source never uses a slot.
            if asks.len() >= config.remote_rescore.max_requests_per_call {
                break;
            }
            let key = rescore_cluster_key(&planned_clusters[index]);
            let Some(clip) = request.clips.iter().find(|clip| clip.node_id == node) else { continue };
            if !unmasked_asked.contains(&key) {
                continue;
            }
            let masked_onsets = masked_asked.get(&key).cloned().unwrap_or_default();
            if !masked_onsets.is_empty() && !masked_rescore_is_trusted(index, &planned_clusters, &masked_onsets, &request, &config) {
                // The cascade would rest on an untrusted LOCO rerun: unnamed.
                self.counters.rescores_refused_by_trust_guard += 1;
                continue;
            }
            let request_id = self.allocate_message_id();
            let message = rescore_request(request_id, node, model_id, &clip.clock, &request, &masked_onsets, &config);
            messages.push(OutboundMessage::control(MessageRecipient::Node(node), FieldMessage::LocoOcclusionRequest(message)));
            let planned = PlannedRescore { key, masked_onsets, answer: None };
            asks.insert(request_id, RescoreAsk { cluster_index: index, node_id: node, planned, clock_epoch_at_ask: clip.clock.clock_epoch });
        }
        if asks.is_empty() {
            self.completed.push(record);
            return;
        }
        self.counters.rescore_requests_sent += asks.len() as u64;
        self.planned_rescore_requests.extend(messages);
        let deadline_ms = now_ms + config.remote_rescore.answer_timeout_ms;
        self.attributing.insert(record.call_id, AttributingCall { record, request, planned_clusters, asks, deadline_ms });
    }

    /// Rescore requests planned since the last call, for the host to send.
    pub fn take_planned_rescore_requests(&mut self) -> Vec<OutboundMessage> {
        std::mem::take(&mut self.planned_rescore_requests)
    }

    /// A phone's rescore. One for no waiting call (late, or a dead host's) is
    /// counted and dropped. One from a node whose clock was re-mapped since
    /// the ask scored audio at the old mapping's samples: counted and taken
    /// as a failed answer (the source stays unnamed, the call need not wait).
    pub fn on_rescore_answer(&mut self, answer: &LocoRescoredSpecies, engine: &IslandSyncEngine) {
        for call in self.attributing.values_mut() {
            if let Some(ask) = call.asks.get_mut(&answer.request_id).filter(|ask| ask.node_id == answer.node_id && ask.planned.answer.is_none()) {
                self.counters.rescore_answers_received += 1;
                let mut accepted = answer.clone();
                if engine.node_clock_epoch(answer.node_id) != ask.clock_epoch_at_ask {
                    self.counters.rescore_answers_dropped_clock_remapped += 1;
                    accepted = LocoRescoredSpecies { outcome: RescoreOutcomeCode::WindowNotBuffered, unmasked_scores: Vec::new(), masked_scores: Vec::new(), ..accepted };
                }
                ask.planned.answer = Some(accepted);
                return;
            }
        }
        self.counters.rescore_answers_without_call += 1;
    }

    /// Complete every waiting call whose answers are all in or whose wait ran out.
    pub(super) fn finish_remote_attributions(&mut self, config: &MeshAttributionConfig, now_ms: MeshMilliseconds) {
        let finished: Vec<u64> = self
            .attributing
            .iter()
            .filter(|(_, call)| now_ms >= call.deadline_ms || call.asks.values().all(|ask| ask.planned.answer.is_some()))
            .map(|(call_id, _)| *call_id)
            .collect();
        for call_id in finished {
            let call = self.attributing.remove(&call_id).expect("listed above");
            if call.asks.values().any(|ask| ask.planned.answer.is_none()) {
                self.counters.rescore_waits_expired += 1;
            }
            self.completed.push(replay_remote_attribution(call, config, now_ms));
        }
    }

    pub fn attributing_call_count(&self) -> usize {
        self.attributing.len()
    }
}

/// The cascade again, on the phones' answers; only asked clusters change.
fn replay_remote_attribution(call: AttributingCall, config: &MeshAttributionConfig, now_ms: MeshMilliseconds) -> LocalizedCallRecord {
    let AttributingCall { mut record, request, mut planned_clusters, asks, .. } = call;
    let localizer = AnsweredRescoreLocalizer { rescores: asks.values().map(|ask| &ask.planned).collect() };
    attribute_window_clusters(&request, &mut planned_clusters, &localizer, config, &mut LocoRerunBudget::default());
    for ask in asks.values() {
        let replayed = &planned_clusters[ask.cluster_index];
        let cluster = &mut record.clusters[ask.cluster_index];
        cluster.attributed_species = replayed.attributed_species.clone();
        cluster.attribution_tier = replayed.attribution_tier;
    }
    record.completed_ms = now_ms;
    record
}

#[cfg(test)]
#[path = "call_pipeline_attribution_tests.rs"]
mod tests;
