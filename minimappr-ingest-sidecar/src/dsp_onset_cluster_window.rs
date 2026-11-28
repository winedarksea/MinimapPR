//! Onset-clustering analysis windows on the live sidecar path (plan package
//! 1A; pre-declared with no-op call sites by 0A).
//!
//! Intended contract:
//! - `register_onset_cluster_trigger` is called once per committed event
//!   trigger while `config.onset_clustering.enabled`. It records a pending
//!   window `[centre - analysis_pre_trigger_seconds, centre +
//!   analysis_post_trigger_seconds]` for the trigger's buffer.
//! - `take_ready_onset_cluster_windows` is called after every ingested
//!   manifest and at each batch boundary (same points as the coverage-wait
//!   release). It returns one `ComputePayload` per pending window whose
//!   audio every streaming member now covers (or whose
//!   `buffer_wait_max_seconds` ran out), with `onset_cluster_window` set and
//!   `attempt_kind = onset_cluster`. Windows of one buffer are cut serially
//!   (per-buffer lane) so the consumed-onset memory
//!   (`minimappr_core::onset_clustering::consumed_onset_memory`) sees them in order.
//! - `OnsetClusterWindowState::forget_buffer` drops a purged buffer's state.

use super::*;

/// The multi-sensor audio of one analysis window on the buffer's shared
/// sample timeline, plus what compute needs to localize its clusters
/// (plan 1A defines the fields; 1B consumes them in
/// `actors/dsp_compute_onset_clusters.rs`).
#[derive(Clone, Debug, Default)]
pub(crate) struct OnsetClusterAnalysisWindow {}

/// Pending windows and consumed-onset memory, per buffer key.
#[derive(Default)]
pub(crate) struct OnsetClusterWindowState {}

impl OnsetClusterWindowState {
    pub(crate) fn forget_buffer(&mut self, _buffer_key: &str) {}
}

impl DspWorker {
    /// No-op until plan 1A. Call site: `dispatch_buffered_manifest`, right
    /// after the trigger commits, guarded by `config.onset_clustering.enabled`.
    pub(super) fn register_onset_cluster_trigger(
        &mut self,
        _gate_key: &str,
        _owned: &OwnedManifestAudio,
        _event_center_time_ns: i128,
        _trigger: LocalizationTriggerSource,
    ) {
    }

    /// No-op until plan 1A. Call sites: `ingest_batch_and_dispatch` (per
    /// manifest and at the batch boundary), guarded by
    /// `config.onset_clustering.enabled`.
    pub(super) fn take_ready_onset_cluster_windows(
        &mut self,
        _at_batch_boundary: bool,
    ) -> Vec<ComputePayload> {
        Vec::new()
    }
}

#[cfg(test)]
#[path = "dsp_onset_cluster_window_tests.rs"]
mod dsp_onset_cluster_window_tests;
