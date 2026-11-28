//! Onset-cluster manifest fan-out (plan package 1B; pre-declared by 0A).
//!
//! Intended contract: from one analysis window's
//! `minimappr_core::onset_clustering::OnsetClusteringResult`, build one
//! `localization_result` manifest per reported cluster, each with its own
//! `solve_id`, `attempt_kind = onset_cluster`, the triggering family in
//! `solve_provenance.detector_family`, and `solve_provenance.onset_cluster`
//! (`OnsetClusterProvenance`: shared `analysis_window_id`, `cluster_index`,
//! `sibling_cluster_count`, status, onset time, member count, band, window
//! span, loudest node). Called from `actors/dsp_compute_onset_clusters.rs`;
//! no hot-file call site is needed.

#[cfg(test)]
#[path = "onset_cluster_manifest_fanout_tests.rs"]
mod onset_cluster_manifest_fanout_tests;
