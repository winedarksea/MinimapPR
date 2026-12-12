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
        }
    }
}
