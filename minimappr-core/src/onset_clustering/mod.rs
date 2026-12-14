//! Onset-frame SRP-PHAT clustering with echo checks: localizes several
//! simultaneous calling sources (typically birds) from a short window of
//! multi-node audio.
//!
//! Available with the default-on `field-mode` feature.
//!
//! Entry point: [`pipeline::localize_onset_clusters`] takes one analysis window
//! of multi-sensor audio on a shared sample timeline (sensor positions in
//! metres, local east/north/up) and returns the candidate sources (accepted,
//! tentative or echo, with reasons), each with a refined position, covariance,
//! range-projection mode, SRP range interval and height-ambiguity verdict. It
//! detects note onsets per channel, runs SRP-PHAT on the frames around each
//! onset, clusters the frames by position, and rejects clusters that look like
//! reflections of a stronger one. Use it instead of a single
//! [`crate::srp_layout`] solve when more than one source may be calling in the
//! same window.
//!
//! Sans-IO and synchronous: no threads, clocks or files. Mirrors the reference
//! Python implementation in the MinimapPR repository; a cross-language parity
//! test compares the two on shared scenes.

pub mod attribution_cascade;
pub mod attribution_decision;
pub mod attribution_evidence;
pub mod bounded_trf;
mod bounded_trf_step;
pub mod cell_pooling;
mod cluster_finalization;
pub mod config;
// Use-case plan 1A (pre-declared by 0A): per-buffer consumed-onset memory.
pub mod consumed_onset_memory;
pub mod echo_checks;
mod frame_assembly;
pub mod frame_correlation;
pub mod geometry_cache;
pub mod geometry_prior;
pub mod geometry_resolution;
pub mod height_and_range;
pub mod numeric;
pub mod onset_detection;
pub mod pipeline;
pub mod python_set_order;
pub mod refinement;
#[cfg(test)]
mod scenario_tests;
pub mod srp_grid;
mod srp_lag_tables;
pub mod tdoa_votes;
pub mod trace;
pub mod types;
pub mod uncertainty;
pub mod window_label_reconciliation;

pub use config::OnsetClusteringConfig;
pub use geometry_cache::OnsetClusteringGeometryCache;
pub use pipeline::{
    localize_onset_clusters, localize_onset_clusters_traced, localize_onset_clusters_traced_with_cache,
    localize_onset_clusters_with_cache, OnsetClusteringInput,
};
pub use trace::OnsetClusteringTrace;
pub use types::{ClusterStatus, LocalizedOnsetCluster, OnsetClusteringResult};
