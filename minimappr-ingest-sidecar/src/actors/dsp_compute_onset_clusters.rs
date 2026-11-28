//! Onset-cluster localization in the compute actor (plan package 1B;
//! pre-declared by 0A).
//!
//! Intended contract: for a `ComputePayload` carrying
//! `onset_cluster_window` (cut by `dsp_onset_cluster_window.rs`), run
//! `minimappr_core::onset_clustering::localize_onset_clusters` with
//! `config.onset_clustering.clustering` on the window and publish one
//! `localization_result` per cluster through
//! `onset_cluster_manifest_fanout.rs` (template:
//! `minimappr-core/src/mesh/onset_clip_set_localizer.rs`). The call site
//! goes in `actors/dsp_compute.rs` (not a hot file), so 1B adds it itself.

#[cfg(test)]
#[path = "dsp_compute_onset_clusters_tests.rs"]
mod dsp_compute_onset_clusters_tests;
