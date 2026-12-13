//! Types shared by the host call pipeline and its localizer seam.

use std::collections::BTreeMap;

use crate::onset_clustering::attribution_cascade::AttributionTier;
use crate::onset_clustering::attribution_decision::{ClassifierAnswer, InterfererOnset};
use crate::onset_clustering::attribution_evidence::ClusterAttributionEvidence;
use crate::protocol::detection_messages::{ClipPayload, ReadinessAnswer, ReadinessQuery};
use crate::protocol::wire_codes::{FrequencyBandHz, SpeciesScore};
use crate::protocol::NodeId;

use super::clock_mapping::NodeClockMapping;
use super::config::MeshConfig;
use super::couple_bearing::{CoupleBearingConfig, CoupleBearingEstimate, PairTdoaMeasurement};
use super::fix_contour::RegionContext;
use super::host_membership::SessionMembership;
use super::island_sync_engine::{IslandSyncEngine, NodePositionForSolve};
use super::{DetectionKey, MeshMilliseconds};

/// Read-only host state a call step needs.
pub struct CallContext<'host> {
    pub engine: &'host IslandSyncEngine,
    pub membership: &'host SessionMembership,
    pub present: &'host [NodeId],
    pub config: &'host MeshConfig,
    /// False on a constrained link or in detection-only mode.
    pub clip_fetch_enabled: bool,
}

/// One usable clip, already placed on the island clock and map.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipLocalizationInput {
    pub node_id: NodeId,
    pub payload: ClipPayload,
    pub clock: NodeClockMapping,
    pub position: NodePositionForSolve,
    pub walked_at_call: bool,
    pub island_id: u32,
    pub island_epoch: u64,
    pub clock_epoch_at_request: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CallLocalizationRequest {
    pub call_id: u64,
    pub island_id: u32,
    pub classifying_node: NodeId,
    pub centre_reference_s: f64,
    /// Half the shared window on the island reference clock.
    pub half_window_s: f64,
    pub clips: Vec<ClipLocalizationInput>,
    /// Map chirality confidence of the island's anchor (None: unanchored).
    pub chirality_confidence: Option<f64>,
    pub chirality_locked: bool,
    /// The island's layout extent and map anchor error at solve time.
    pub region_context: Option<RegionContext>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CallFix {
    pub position_m: [f64; 3],
    pub covariance_m2: [[f64; 3]; 3],
    pub horizontal_major_sigma_m: f64,
    pub used_nodes: Vec<NodeId>,
    pub rejected_nodes: Vec<NodeId>,
}

/// One source in a call's shared window (W4-port-server-track): onset
/// clustering finds every bird in the clips, not only the strongest.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalizedCluster {
    pub fix: CallFix,
    /// The node that hears this cluster best (its classification window).
    pub classifying_node: NodeId,
    /// Per-node levels for S5 attribution; None = no attribution possible.
    pub attribution_evidence: Option<ClusterAttributionEvidence>,
    /// Species after attribution; None = the call's merged belief applies.
    pub attributed_species: Option<Vec<SpeciesScore>>,
    pub attribution_tier: Option<AttributionTier>,
}

impl LocalizedCluster {
    pub fn single(fix: CallFix, classifying_node: NodeId) -> Self {
        Self { fix, classifying_node, attribution_evidence: None, attributed_species: None, attribution_tier: None }
    }
}

/// Seam between the call pipeline and a solver: clip SRP + LM on phones,
/// arrival-time abstraction in the Layer 2 simulator.
pub trait ClipSetLocalizer {
    fn localize(&self, request: &CallLocalizationRequest) -> Result<CallFix, String>;

    /// Every accepted source cluster in the window, strongest first (echoes
    /// and sidelobes already rejected). Default: the single strongest fix.
    fn localize_clusters(&self, request: &CallLocalizationRequest) -> Result<Vec<LocalizedCluster>, String> {
        self.localize(request).map(|fix| vec![LocalizedCluster::single(fix, request.classifying_node)])
    }

    /// The classifier on a cluster's classification window with the given
    /// onset regions masked: (answer, masked cell fraction). None = the host
    /// cannot classify windows here (attribution is skipped).
    fn classify_cluster_window(
        &self,
        _request: &CallLocalizationRequest,
        _cluster: &LocalizedCluster,
        _masked: &[InterfererOnset],
    ) -> Option<(ClassifierAnswer, f64)> {
        None
    }

    /// The share of the cluster's classification window that masking these
    /// onset regions removes (0 = the interferers are silent in the window).
    /// LOCO asks this *before* its rerun budget admits a rerun, so a host
    /// with a costly classifier should override it with the masking alone;
    /// the default runs the classifier to learn it.
    fn masked_cell_fraction(&self, request: &CallLocalizationRequest, cluster: &LocalizedCluster, masked: &[InterfererOnset]) -> f64 {
        self.classify_cluster_window(request, cluster, masked).map_or(0.0, |(_, fraction)| fraction)
    }

    /// The pair TDOA of a two-clip call (`couple_bearing`): pick σ only, the
    /// pipeline adds the clocks. The default cannot measure one.
    /// `call_band` is the detection's Stage-1 band: picks from onsets outside
    /// it (chirp-round sweeps, other birds) are not this call.
    fn measure_couple_tdoa(
        &self,
        _request: &CallLocalizationRequest,
        _call_band: FrequencyBandHz,
        _config: &CoupleBearingConfig,
    ) -> Result<PairTdoaMeasurement, String> {
        Err("this localizer cannot measure a couple TDOA".to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RequestedClip {
    pub request_id: u32,
    pub clock_epoch_at_request: u32,
}

#[derive(Debug, Clone)]
pub enum PendingStage {
    /// Waiting until every phone has captured the clip span
    /// (`call_pipeline_intake::capture_wait_ms`); then readiness starts.
    AwaitingCapture { release_at_ms: MeshMilliseconds },
    AwaitingReadiness {
        deadline_ms: MeshMilliseconds,
        /// When unanswered queries are re-sent once (a 20 B query is cheap;
        /// a lost one would otherwise silently drop that node from the call).
        retry_at_ms: Option<MeshMilliseconds>,
        queries: BTreeMap<NodeId, ReadinessQuery>,
        answers: BTreeMap<NodeId, ReadinessAnswer>,
    },
    FetchingClips {
        deadline_ms: MeshMilliseconds,
        requests: BTreeMap<NodeId, RequestedClip>,
        received: BTreeMap<NodeId, ClipPayload>,
        readiness_excluded_by_cap: usize,
    },
}

#[derive(Debug, Clone)]
pub struct PendingCall {
    pub call_id: u64,
    pub island_id: u32,
    pub island_epoch: u64,
    pub classifying_node: NodeId,
    /// Centre of the shared clip span (onset-centred when the call has one).
    pub centre_reference_s: f64,
    /// The call onset the clip span was placed on (earliest member anchor
    /// when the clips were requested); None for an anchorless call.
    pub call_onset_reference_s: Option<f64>,
    pub half_window_s: f64,
    pub received_ms: MeshMilliseconds,
    pub species_belief: Vec<SpeciesScore>,
    pub detections: Vec<DetectionKey>,
    /// The first detection's Stage-1 band (or the default query band).
    pub call_band: FrequencyBandHz,
    pub stage: PendingStage,
    /// Counted once in `calls_held_for_clock_model`.
    pub held_for_clock_model: bool,
}

/// Outcome of one call, kept for the entity update and for assertions.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LocalizedCallRecord {
    pub call_id: u64,
    pub island_id: u32,
    pub received_ms: MeshMilliseconds,
    pub completed_ms: MeshMilliseconds,
    pub centre_reference_s: f64,
    pub call_onset_reference_s: Option<f64>,
    pub classifying_node: NodeId,
    pub species_belief: Vec<SpeciesScore>,
    pub detections: Vec<DetectionKey>,
    pub requested_nodes: Vec<NodeId>,
    pub clip_nodes: Vec<NodeId>,
    pub walked_nodes: Vec<NodeId>,
    pub readiness_excluded_by_cap: usize,
    /// (node, island id, island epoch, clock epoch at request, at use).
    pub clip_domains: Vec<(NodeId, u32, u64, u32, u32)>,
    pub chirality_confidence: Option<f64>,
    pub chirality_locked: bool,
    /// Layout extent and map anchor error at solve time: what the published
    /// region is calibrated and widened with (`fix_contour`).
    pub region_context: Option<RegionContext>,
    pub fix: Option<CallFix>,
    /// Every localized source (the first is `fix`), with attributed species.
    pub clusters: Vec<LocalizedCluster>,
    /// Two-clip call: the preliminary couple cone (no fix is possible).
    pub couple_bearing: Option<CoupleBearingEstimate>,
    pub failure: Option<String>,
}

impl LocalizedCallRecord {
    pub fn from_call(call: &PendingCall, now_ms: MeshMilliseconds, readiness_excluded_by_cap: usize) -> Self {
        Self {
            call_id: call.call_id,
            island_id: call.island_id,
            received_ms: call.received_ms,
            completed_ms: now_ms,
            centre_reference_s: call.centre_reference_s,
            call_onset_reference_s: call.call_onset_reference_s,
            classifying_node: call.classifying_node,
            species_belief: call.species_belief.clone(),
            detections: call.detections.clone(),
            readiness_excluded_by_cap,
            ..Self::default()
        }
    }

    pub fn abandoned(call: &PendingCall, now_ms: MeshMilliseconds, reason: &str) -> Self {
        Self {
            failure: Some(reason.to_string()),
            ..Self::from_call(call, now_ms, 0)
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallPipelineCounters {
    pub readiness_queries_sent: u64,
    pub readiness_answers_received: u64,
    pub readiness_not_ready: u64,
    pub readiness_excluded_by_cap: u64,
    pub clip_requests_sent: u64,
    pub clips_received: u64,
    pub stale_clips_discarded: u64,
    pub late_clips_discarded: u64,
    pub clips_denied_by_budget: u64,
    pub calls_skipped_for_clip_budget: u64,
    pub calls_dropped_backpressure: u64,
    pub calls_without_clip_fetch: u64,
    pub calls_localized: u64,
    pub calls_abandoned: u64,
    /// Solves whose outcome came back after a clip's clock epoch changed:
    /// discarded (counted in `calls_abandoned` too).
    pub solves_discarded_for_changed_clock: u64,
    /// Solves whose outcome came back after the island layout changed:
    /// re-planned once against the new layout; a second change discards.
    pub solves_replanned_for_changed_layout: u64,
    pub solves_discarded_for_changed_layout: u64,
    /// Solve outcomes that matched no solving call (dropped).
    pub solve_outcomes_without_call: u64,
    /// Two-clip calls that produced a couple cone / failed to.
    pub couple_bearings_estimated: u64,
    pub couple_bearings_failed: u64,
    pub detections_merged_into_calls: u64,
    /// Of those, a node's overlapping window classifying a call it already
    /// reported (same anchor, `MatcherConfig::same_node_anchor_tolerance_s`).
    pub same_node_duplicate_detections_folded: u64,
    /// Calls opened by a detection below the localize-to-track score
    /// (listed in the log, not localized), and of those, calls a later
    /// strong detection promoted to localizable.
    pub weak_calls_listed: u64,
    pub weak_calls_promoted: u64,
    /// Weak calls made localizable by faint-call agreement, and agreed
    /// calls left listed-only because the route's clip budget was short.
    pub weak_calls_promoted_by_agreement: u64,
    pub agreed_calls_skipped_for_clip_budget: u64,
    /// Detections from a node with no island clock yet, listed alone.
    pub detections_without_island_clock: u64,
    /// Calls held for a round because a clip's clock σ at the call was
    /// far above a round's pick σ (a one-round model after a membership change).
    pub calls_held_for_clock_model: u64,
    /// Of those, calls localized when the wait ran out with no round.
    pub clock_model_waits_expired: u64,
    /// Remote attribution (package 10): window rescores asked of phones,
    /// answers matched to a waiting call, answers for none (late), calls
    /// completed with an answer still missing, and sources left unnamed
    /// because their masked rescore failed the trust guard.
    pub rescore_requests_sent: u64,
    pub rescore_answers_received: u64,
    pub rescore_answers_without_call: u64,
    /// Answers from a node whose clock was re-mapped while the host waited (taken as failed).
    pub rescore_answers_dropped_clock_remapped: u64,
    pub rescore_waits_expired: u64,
    pub rescores_refused_by_trust_guard: u64,
    /// Multi-source calls completed unnamed because `max_attributing_calls` were already waiting.
    pub rescores_skipped_attributing_full: u64,
}
