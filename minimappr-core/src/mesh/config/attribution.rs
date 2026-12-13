//! S5 attribution as the host runs it.

/// S5 attribution as the host runs it: the cascade, plus how the host builds
/// each cluster's window context (the server's onset-stage seam,
/// `onset_srp_localization_stage._attach_attribution_context`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshAttributionConfig {
    pub cascade: crate::onset_clustering::attribution_cascade::AttributionCascadeConfig,
    /// Interferer onsets this close (same band) to a target onset are the
    /// target's own note or echo and are never masked (server: `echo_max_lag_seconds`).
    pub shared_onset_max_lag_seconds: f64,
    /// Clusters within `radius + fraction × range` of the target are the same
    /// source split in two, never interferers (server: `cluster_radius_m`,
    /// `cluster_range_fraction`; range from the window's node centroid).
    pub colocated_cluster_radius_m: f64,
    pub colocated_cluster_range_fraction: f64,
    /// Post-window label reconciliation (server: `onset_window_label_reconciliation_enabled`,
    /// default off there too): a gradient-settled cluster drops labels that are
    /// another settled cluster's top label in the same window.
    pub window_label_reconciliation_enabled: bool,
    /// Phones re-score a source's window for the host (package 10).
    pub remote_rescore: RemoteRescoreConfig,
}

impl Default for MeshAttributionConfig {
    fn default() -> Self {
        let onset = crate::onset_clustering::OnsetClusteringConfig::default();
        Self {
            cascade: Default::default(),
            shared_onset_max_lag_seconds: onset.echo_max_lag_seconds,
            colocated_cluster_radius_m: onset.cluster_radius_m,
            colocated_cluster_range_fraction: onset.cluster_range_fraction,
            window_label_reconciliation_enabled: false,
            remote_rescore: RemoteRescoreConfig::default(),
        }
    }
}

/// A host without a classifier of its own (the phone host) asks the phone
/// that hears a source most clearly to score that source's window, with the
/// other sources' onsets noise-filled for LOCO. Off by default (the server
/// and simulator classify inline); the phone mesh turns it on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemoteRescoreConfig {
    pub enabled: bool,
    /// A call waits this long for its answers; a missing one leaves that
    /// source unnamed.
    pub answer_timeout_ms: u64,
    /// Bound on requests one call sends (one per source cluster asked).
    pub max_requests_per_call: usize,
    /// Calls waiting on rescores at once. Past it a new multi-source call
    /// completes now with its unattributed sources unnamed: a slow or dead
    /// phone bounds memory without displacing calls still being matched.
    pub max_attributing_calls: usize,
    /// A masked span opens this long before the interferer onset (the
    /// onset picker lags the true attack).
    pub mask_pre_onset_seconds: f64,
    /// LOCO on a source whose own onsets fall inside the masked spans
    /// would erase the target too; a masked rescore is asked only when at
    /// most this share of the target's onsets at that node is inside one.
    pub max_masked_target_onset_fraction: f64,
    /// The window a phone scores: one classifier window centred on the call.
    pub classifier_window_seconds: f64,
}

impl Default for RemoteRescoreConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            answer_timeout_ms: 5_000,
            max_requests_per_call: 4,
            max_attributing_calls: 16,
            mask_pre_onset_seconds: 0.02,
            max_masked_target_onset_fraction: 0.0,
            classifier_window_seconds: crate::field_classification::config::ClassificationWindowConfig::default().window_seconds,
        }
    }
}

impl RemoteRescoreConfig {
    /// The phone mesh: on (its localizer has no classifier).
    pub fn for_phone_mesh() -> Self {
        Self { enabled: true, ..Self::default() }
    }
}
