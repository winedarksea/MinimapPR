//! Remote attribution (package 10): who is asked, what the guard refuses,
//! and that a missing answer leaves a source unnamed, never another's species.

use super::super::clock_model_tests::{context, engine_after_one_round, node, pipeline_with_clips_in, RECEIVED_MS};
use super::*;
use crate::mesh::call_pipeline_types::{CallFix, ClipSetLocalizer};
use crate::classifier_chain::classifier_model_registry::BIRDNET_CLASSIFIER_MODEL_ID;
use crate::mesh::call_solve::CallSolveExecution;
use crate::mesh::config::MeshConfig;
use crate::mesh::host_membership::SessionMembership;
use crate::mesh::island_sync_engine::IslandSyncEngine;
use crate::mesh::node_split_brain_tests::phone;
use crate::onset_clustering::attribution_cascade::AttributionTier;
use crate::onset_clustering::attribution_decision::ClassifierAnswer;
use crate::onset_clustering::attribution_evidence::{ClusterAttributionEvidence, ClusterOnsetArrival};
use crate::protocol::wire_codes::RescoreOutcomeCode;

const ROBIN: u32 = 11;
const TANAGER: u32 = 22;
const CALL_CENTRE_S: f64 = 180.0;
const HALF_WINDOW_S: f64 = 0.8;
const ROBIN_POSITION_M: [f64; 3] = [1.0, 1.0, 1.4];
const TANAGER_POSITION_M: [f64; 3] = [9.0, 1.0, 1.4];
const BAND_HZ: (f64, f64) = (3_000.0, 5_000.0);

fn settled_ms(config: &MeshConfig) -> MeshMilliseconds {
    RECEIVED_MS + config.clip_fetch.clock_hold_maximum_wait_ms
}

fn config() -> MeshConfig {
    let mut config = MeshConfig::default();
    config.attribution.remote_rescore.enabled = true;
    config
}

/// Reference-clock span sample of an onset this far into the call window.
fn span_sample(seconds_into_window: f64) -> i64 {
    ((CALL_CENTRE_S - HALF_WINDOW_S + seconds_into_window) * DEVICE_SAMPLE_RATE_HZ).round() as i64
}

/// Levels that fit 1/r spreading exactly; onsets at `onset_s` on every node.
fn evidence(source_level_db: f64, distances_m: [f64; 3], onset_s: f64) -> ClusterAttributionEvidence {
    let names = ["0", "1", "2"].map(String::from);
    let arrival = ClusterOnsetArrival { span_sample: span_sample(onset_s), band_min_hz: BAND_HZ.0, band_max_hz: BAND_HZ.1 };
    ClusterAttributionEvidence {
        node_band_snr_db: names.iter().cloned().zip(distances_m.map(|d| source_level_db - 20.0 * d.log10())).collect(),
        node_distances_m: names.iter().cloned().zip(distances_m).collect(),
        node_onset_arrivals: names.iter().map(|name| (name.clone(), vec![arrival])).collect(),
        fitted_source_level_db: Some(source_level_db),
        spreading_residual_db: Some(0.0),
    }
}

fn cluster(position_m: [f64; 3], classifying_node: NodeId, evidence: ClusterAttributionEvidence) -> LocalizedCluster {
    let fix = CallFix {
        position_m,
        covariance_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        horizontal_major_sigma_m: 1.0,
        used_nodes: (0..3).map(node).collect(),
        rejected_nodes: Vec::new(),
    };
    LocalizedCluster { attribution_evidence: Some(evidence), ..LocalizedCluster::single(fix, classifying_node) }
}

/// The robin is loud at node 0, the tanager at node 1.
fn well_separated() -> Vec<LocalizedCluster> {
    vec![
        cluster(ROBIN_POSITION_M, node(0), evidence(60.0, [1.0, 10.0, 10.0], 0.2)),
        cluster(TANAGER_POSITION_M, node(1), evidence(55.0, [10.0, 1.0, 10.0], 0.9)),
    ]
}

/// Equal sources the same distance from node 0: no gradient, LOCO decides.
fn overlapping(robin_onset_s: f64, tanager_onset_s: f64) -> Vec<LocalizedCluster> {
    vec![
        cluster(ROBIN_POSITION_M, node(0), evidence(60.0, [2.0, 10.0, 10.0], robin_onset_s)),
        cluster(TANAGER_POSITION_M, node(1), evidence(60.0, [2.5, 1.0, 10.0], tanager_onset_s)),
    ]
}

/// The window's truth at any node: the robin and tanager, each masked out
/// when a masked onset is its own (what both the inline classifier and a
/// phone would hear).
fn truth_answer(clusters: &[LocalizedCluster], masked: &[InterfererOnset]) -> ClassifierAnswer {
    let mut scores = Vec::new();
    for (cluster, (label, score)) in clusters.iter().zip([(ROBIN, 0.9), (TANAGER, 0.7)]) {
        let onset = cluster.attribution_evidence.as_ref().expect("evidence").node_onset_arrivals["0"][0].span_sample;
        let onset_s = (onset - span_sample(0.0)) as f64 / DEVICE_SAMPLE_RATE_HZ;
        if !masked.iter().any(|seed| (seed.onset_seconds - onset_s).abs() < 1e-3) {
            scores.push((label.to_string(), score));
        }
    }
    let (label, confidence) = scores.first().cloned().unwrap_or(("unknown".to_string(), 0.0));
    ClassifierAnswer { label, confidence, scores }
}

/// Fixed clusters; classifies inline only when `inline_classifier` is set.
struct TwoSourceLocalizer {
    clusters: Vec<LocalizedCluster>,
    inline_classifier: bool,
}

impl ClipSetLocalizer for TwoSourceLocalizer {
    fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
        Ok(self.clusters[0].fix.clone())
    }

    fn localize_clusters(&self, _request: &CallLocalizationRequest) -> Result<Vec<LocalizedCluster>, String> {
        Ok(self.clusters.clone())
    }

    fn classify_cluster_window(&self, _request: &CallLocalizationRequest, _cluster: &LocalizedCluster, masked: &[InterfererOnset]) -> Option<(ClassifierAnswer, f64)> {
        self.inline_classifier.then(|| (truth_answer(&self.clusters, masked), if masked.is_empty() { 0.0 } else { 0.5 }))
    }
}

fn membership(models_by_node: [Vec<u16>; 3]) -> SessionMembership {
    let mut membership = SessionMembership::default();
    for (id, models) in models_by_node.into_iter().enumerate() {
        membership.admit(node(id as u32), phone(), None, models, 0.0);
    }
    membership
}

fn all_have_the_model() -> SessionMembership {
    membership([0, 1, 2].map(|_| vec![BIRDNET_CLASSIFIER_MODEL_ID]))
}

struct Fixture {
    pipeline: CallPipeline,
    engine: IslandSyncEngine,
    membership: SessionMembership,
    config: MeshConfig,
    present: Vec<NodeId>,
}

impl Fixture {
    fn new(membership: SessionMembership, config: MeshConfig) -> Self {
        let mut pipeline = pipeline_with_clips_in();
        if let Some(call) = pipeline.pending.front_mut() {
            call.species_belief = vec![SpeciesScore { label_id: ROBIN, score: 0.9 }, SpeciesScore { label_id: TANAGER, score: 0.7 }];
        }
        Self { pipeline, engine: engine_after_one_round(&config), membership, config, present: (0..3).map(node).collect() }
    }

    /// Solve with `localizer`; returns the rescore requests sent.
    fn solve(&mut self, localizer: &dyn ClipSetLocalizer) -> Vec<(NodeId, LocoOcclusionRequest)> {
        let (ctx, now_ms) = (CallContext { present: &self.present, ..context(&self.engine, &self.membership, &self.config) }, settled_ms(&self.config));
        self.pipeline
            .tick_with_solver(&ctx, CallSolveExecution::Inline(localizer), now_ms)
            .into_iter()
            .filter_map(|outbound| match (outbound.recipient, outbound.message) {
                (MessageRecipient::Node(to), FieldMessage::LocoOcclusionRequest(request)) => Some((to, request)),
                _ => None,
            })
            .collect()
    }

    fn tick_at(&mut self, now_ms: MeshMilliseconds) {
        let ctx = CallContext { present: &self.present, ..context(&self.engine, &self.membership, &self.config) };
        let localizer = TwoSourceLocalizer { clusters: Vec::new(), inline_classifier: false };
        self.pipeline.tick_with_solver(&ctx, CallSolveExecution::Inline(&localizer), now_ms);
    }
}

fn scored(request: &LocoOcclusionRequest, unmasked: ClassifierAnswer, masked: Option<ClassifierAnswer>) -> LocoRescoredSpecies {
    let wire = |answer: &ClassifierAnswer| -> Vec<SpeciesScore> {
        answer.scores.iter().map(|(label, score)| SpeciesScore { label_id: label.parse().expect("label"), score: *score as f32 }).collect()
    };
    LocoRescoredSpecies {
        request_id: request.request_id,
        node_id: request.target_node_id,
        outcome: RescoreOutcomeCode::Scored,
        unmasked_scores: wire(&unmasked),
        masked_scores: masked.as_ref().map(wire).unwrap_or_default(),
        masked_fraction: if masked.is_some() { 0.5 } else { 0.0 },
    }
}

fn top_label(cluster: &LocalizedCluster) -> Option<u32> {
    cluster.attributed_species.as_ref()?.iter().max_by(|a, b| a.score.total_cmp(&b.score)).map(|score| score.label_id)
}

#[test]
fn each_source_asks_its_clearest_node_that_has_the_model() {
    let localizer = TwoSourceLocalizer { clusters: well_separated(), inline_classifier: false };
    let mut fixture = Fixture::new(all_have_the_model(), config());
    let requests = fixture.solve(&localizer);
    let targets: Vec<NodeId> = requests.iter().map(|(to, request)| {
        assert_eq!(*to, request.target_node_id);
        assert!(request.masked_spans.is_empty(), "the gradient tier settles: no masking");
        request.target_node_id
    }).collect();
    assert_eq!(targets, vec![node(0), node(1)]);
    assert!(fixture.pipeline.completed.is_empty() && fixture.pipeline.pending_call_count() == 1, "the call waits");

    // Node 0 cannot run the model: the robin goes to its next-clearest node.
    let mut fixture = Fixture::new(membership([vec![], vec![BIRDNET_CLASSIFIER_MODEL_ID], vec![BIRDNET_CLASSIFIER_MODEL_ID]]), config());
    let targets: Vec<NodeId> = fixture.solve(&localizer).into_iter().map(|(to, _)| to).collect();
    assert!(!targets.contains(&node(0)), "{targets:?}");
}

#[test]
fn answers_settle_each_source_on_its_own_species() {
    let clusters = well_separated();
    let localizer = TwoSourceLocalizer { clusters: clusters.clone(), inline_classifier: false };
    let mut fixture = Fixture::new(all_have_the_model(), config());
    let requests = fixture.solve(&localizer);
    // Each phone hears its own bird loudest.
    for (to, request) in &requests {
        let heard = if *to == node(0) { (ROBIN, TANAGER) } else { (TANAGER, ROBIN) };
        let answer = ClassifierAnswer {
            label: heard.0.to_string(),
            confidence: 0.9,
            scores: vec![(heard.0.to_string(), 0.9), (heard.1.to_string(), 0.3)],
        };
        fixture.pipeline.on_rescore_answer(&scored(request, answer, None), &fixture.engine);
    }
    fixture.tick_at(settled_ms(&fixture.config) + 1);
    let record = &fixture.pipeline.completed[0];
    assert_eq!(record.clusters.iter().map(top_label).collect::<Vec<_>>(), vec![Some(ROBIN), Some(TANAGER)]);
    assert!(record.clusters.iter().all(|cluster| cluster.attribution_tier == Some(AttributionTier::SnrGradient)));
    assert_eq!(record.clusters[1].classifying_node, node(1), "the record keeps its own classifying nodes");
}

#[test]
fn a_missing_answer_never_copies_the_stronger_species_onto_both_positions() {
    let localizer = TwoSourceLocalizer { clusters: well_separated(), inline_classifier: false };
    let mut fixture = Fixture::new(all_have_the_model(), config());
    let requests = fixture.solve(&localizer);
    // Only the robin's phone answers; the tanager's answer never comes.
    let robin_answer = ClassifierAnswer { label: ROBIN.to_string(), confidence: 0.9, scores: vec![(ROBIN.to_string(), 0.9)] };
    fixture.pipeline.on_rescore_answer(&scored(&requests[0].1, robin_answer, None), &fixture.engine);
    fixture.tick_at(settled_ms(&fixture.config) + 1);
    assert!(fixture.pipeline.completed.is_empty(), "still waiting before the timeout");
    fixture.tick_at(settled_ms(&fixture.config) + fixture.config.attribution.remote_rescore.answer_timeout_ms);
    let record = &fixture.pipeline.completed[0];
    assert_eq!(top_label(&record.clusters[0]), Some(ROBIN));
    assert_eq!(record.clusters[1].attributed_species, None, "unnamed, not the robin");
    assert_eq!(fixture.pipeline.counters.rescore_waits_expired, 1);
    // A late answer is counted and dropped.
    let late = ClassifierAnswer { label: TANAGER.to_string(), confidence: 0.9, scores: vec![(TANAGER.to_string(), 0.9)] };
    fixture.pipeline.on_rescore_answer(&scored(&requests[1].1, late, None), &fixture.engine);
    assert_eq!(fixture.pipeline.counters.rescore_answers_without_call, 1);
}

#[test]
fn an_answer_after_the_nodes_clock_was_re_mapped_is_counted_and_leaves_the_source_unnamed() {
    let localizer = TwoSourceLocalizer { clusters: well_separated(), inline_classifier: false };
    let mut fixture = Fixture::new(all_have_the_model(), config());
    let requests = fixture.solve(&localizer);
    // While the host waited, the tanager's phone (not the island's clock
    // reference, whose loss re-maps every member) lost its clock: its answer
    // scored audio at the old mapping's samples.
    let remapped = requests.iter().map(|(to, _)| *to).find(|to| *to != node(0)).expect("a non-reference phone was asked");
    fixture.engine.invalidate_node_clock(remapped);
    for (to, request) in &requests {
        let heard = if *to == node(0) { ROBIN } else { TANAGER };
        let answer = ClassifierAnswer { label: heard.to_string(), confidence: 0.9, scores: vec![(heard.to_string(), 0.9)] };
        fixture.pipeline.on_rescore_answer(&scored(request, answer, None), &fixture.engine);
    }
    assert_eq!(fixture.pipeline.counters.rescore_answers_dropped_clock_remapped, 1);
    fixture.tick_at(settled_ms(&fixture.config) + 1);
    let record = &fixture.pipeline.completed[0];
    assert_eq!(top_label(&record.clusters[0]), Some(ROBIN), "the current-clock answer still names its source");
    assert_eq!(record.clusters[1].attributed_species, None, "the re-mapped answer names nothing");
    assert_eq!(fixture.pipeline.counters.rescore_waits_expired, 0, "the call did not wait out the timeout");
}

#[test]
fn failure_answers_finish_the_call_early_and_unnamed() {
    let localizer = TwoSourceLocalizer { clusters: well_separated(), inline_classifier: false };
    let mut fixture = Fixture::new(all_have_the_model(), config());
    for (_, request) in fixture.solve(&localizer) {
        let failed = crate::mesh::node_window_rescore::failed_rescore(&request, RescoreOutcomeCode::WindowNotBuffered);
        fixture.pipeline.on_rescore_answer(&failed, &fixture.engine);
    }
    fixture.tick_at(settled_ms(&fixture.config) + 1);
    let record = &fixture.pipeline.completed[0];
    assert!(record.clusters.iter().all(|cluster| cluster.attributed_species.is_none()));
    assert_eq!(fixture.pipeline.counters.rescore_waits_expired, 0);
}

#[test]
fn the_guard_refuses_a_masked_rescore_when_the_target_onset_is_inside_a_mask() {
    // Equal levels at node 0: the robin needs LOCO there; the tanager
    // settles on the gradient at node 1. Robin first: the tanager's mask
    // (its onset to +1 s) leaves the robin whole, so the robin is asked.
    let mut fixture = Fixture::new(all_have_the_model(), config());
    let requests = fixture.solve(&TwoSourceLocalizer { clusters: overlapping(0.2, 0.5), inline_classifier: false });
    let robin_request = requests.iter().find(|(to, _)| *to == node(0)).map(|(_, request)| request).expect("the robin is asked");
    let mask = *robin_request.masked_spans.first().expect("LOCO: the tanager's onset masked");
    assert!(mask.sample_count > 0 && mask.first_device_sample_index >= robin_request.window_first_device_sample_index);
    assert_eq!(fixture.pipeline.counters.rescores_refused_by_trust_guard, 0);

    // Tanager first: its mask covers the robin's own onset, so masking
    // would erase the robin too. Not asked; only the tanager's gradient ask goes out.
    let mut fixture = Fixture::new(all_have_the_model(), config());
    let requests = fixture.solve(&TwoSourceLocalizer { clusters: overlapping(0.5, 0.2), inline_classifier: false });
    assert_eq!(requests.iter().map(|(to, request)| (*to, request.masked_spans.len())).collect::<Vec<_>>(), vec![(node(1), 0)]);
    assert_eq!(fixture.pipeline.counters.rescores_refused_by_trust_guard, 1);
}

/// The same classifier inline (server) and answered by phones gives the
/// same species and tiers, LOCO included.
#[test]
fn planned_then_answered_matches_the_inline_cascade() {
    for clusters in [well_separated(), overlapping(0.2, 0.5)] {
        let mut inline_config = MeshConfig::default();
        inline_config.attribution.remote_rescore.enabled = false;
        let mut inline = Fixture::new(all_have_the_model(), inline_config);
        inline.solve(&TwoSourceLocalizer { clusters: clusters.clone(), inline_classifier: true });

        let mut remote = Fixture::new(all_have_the_model(), config());
        let requests = remote.solve(&TwoSourceLocalizer { clusters: clusters.clone(), inline_classifier: false });
        for (_, request) in &requests {
            let masked = remote.pipeline.attributing.values().flat_map(|call| call.asks.get(&request.request_id)).next().expect("ask");
            let masked_onsets = masked.planned.masked_onsets.clone();
            let masked_answer = (!masked_onsets.is_empty()).then(|| truth_answer(&clusters, &masked_onsets));
            remote.pipeline.on_rescore_answer(&scored(request, truth_answer(&clusters, &[]), masked_answer), &remote.engine);
        }
        remote.tick_at(settled_ms(&remote.config) + 1);
        let tiers_and_labels = |fixture: &Fixture| -> Vec<(Option<AttributionTier>, Option<u32>)> {
            fixture.pipeline.completed[0].clusters.iter().map(|cluster| (cluster.attribution_tier, top_label(cluster))).collect()
        };
        let inline_result = tiers_and_labels(&inline);
        let remote_result = tiers_and_labels(&remote);
        // The guard may refuse what the inline cascade settled by LOCO;
        // everything else must agree exactly.
        for (inline_cluster, remote_cluster) in inline_result.iter().zip(&remote_result) {
            if remote_cluster.0.is_some() {
                assert_eq!(inline_cluster, remote_cluster, "inline {inline_result:?} remote {remote_result:?}");
            } else {
                assert_eq!(inline_cluster.0, Some(AttributionTier::Loco), "only a guarded LOCO source may stay unnamed");
            }
        }
    }
}

#[test]
fn a_later_single_source_call_completes_while_an_earlier_one_waits() {
    let mut fixture = Fixture::new(all_have_the_model(), config());
    fixture.solve(&TwoSourceLocalizer { clusters: well_separated(), inline_classifier: false });
    let mut single = pipeline_with_clips_in().pending.pop_front().expect("call");
    single.call_id = 8;
    fixture.pipeline.pending.push_back(single);
    fixture.solve(&TwoSourceLocalizer { clusters: well_separated()[..1].to_vec(), inline_classifier: false });
    assert_eq!(fixture.pipeline.completed.iter().map(|record| record.call_id).collect::<Vec<_>>(), vec![8]);
    assert_eq!(fixture.pipeline.attributing_call_count(), 1);
}

#[test]
fn the_request_cap_counts_requests_sent_not_sources_skipped() {
    // The robin (first) is refused by the guard; with one slot the tanager still gets it.
    let mut capped = config();
    capped.attribution.remote_rescore.max_requests_per_call = 1;
    let mut fixture = Fixture::new(all_have_the_model(), capped);
    let requests = fixture.solve(&TwoSourceLocalizer { clusters: overlapping(0.5, 0.2), inline_classifier: false });
    assert_eq!(requests.iter().map(|(to, _)| *to).collect::<Vec<_>>(), vec![node(1)]);
    assert_eq!(fixture.pipeline.counters.rescores_refused_by_trust_guard, 1);
}

#[test]
fn waiting_calls_have_their_own_bound_and_never_fill_the_pending_cap() {
    let mut fixture = Fixture::new(all_have_the_model(), config());
    fixture.solve(&TwoSourceLocalizer { clusters: well_separated(), inline_classifier: false });
    assert_eq!((fixture.pipeline.attributing_call_count(), fixture.pipeline.matcher_held_call_count()), (1, 0));

    let mut no_room = config();
    no_room.attribution.remote_rescore.max_attributing_calls = 0;
    let mut fixture = Fixture::new(all_have_the_model(), no_room);
    let requests = fixture.solve(&TwoSourceLocalizer { clusters: well_separated(), inline_classifier: false });
    assert!(requests.is_empty());
    assert_eq!(fixture.pipeline.completed.len(), 1, "completes now, its sources unnamed");
    assert_eq!(fixture.pipeline.counters.rescores_skipped_attributing_full, 1);
}
