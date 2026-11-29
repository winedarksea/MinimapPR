//! One onset-clustering analysis window cut from a cluster buffer (plan 1A):
//! the span policy mirroring Python's onset stage, the cut, and the window
//! handed to compute (plan 1B) in `ComputePayload::onset_cluster_window`.

use std::collections::BTreeMap;
use std::sync::Arc;

use minimappr_core::onset_clustering::{OnsetClusteringInput, OnsetClusteringResult};

use super::onset_cluster_buffer_lane::OnsetClusterLaneTicket;
use crate::dsp::SensorStreamBuffer;
use crate::dsp_worker::LocalizationTriggerSource;

const NANOSECONDS_PER_SECOND_F64: f64 = 1_000_000_000.0;

/// `[trigger - pre, trigger + post + max inter-sensor delay]` (Python
/// `OnsetSrpLocalizationStage.localize_candidate`): the trailing extra lets
/// the farthest sensor hear the last onset of the active window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OnsetAnalysisSpan {
    pub(crate) trigger_event_time_ns: i128,
    pub(crate) span_start_ns: i128,
    pub(crate) span_end_ns: i128,
}

impl OnsetAnalysisSpan {
    /// Python truncates each seconds->ns product with `int()`.
    pub(crate) fn for_trigger(
        trigger_event_time_ns: i128,
        analysis_pre_trigger_seconds: f64,
        analysis_post_trigger_seconds: f64,
        sensor_positions_m: &[[f64; 3]],
        sound_speed_mps: f64,
    ) -> Self {
        let max_delay_seconds = max_pairwise_distance_m(sensor_positions_m) / sound_speed_mps;
        let pre_ns = (analysis_pre_trigger_seconds * NANOSECONDS_PER_SECOND_F64).trunc() as i128;
        let post_ns = ((analysis_post_trigger_seconds + max_delay_seconds)
            * NANOSECONDS_PER_SECOND_F64)
            .trunc() as i128;
        Self {
            trigger_event_time_ns,
            span_start_ns: trigger_event_time_ns - pre_ns,
            span_end_ns: trigger_event_time_ns + post_ns,
        }
    }

    /// Python `(start + end) // 2`.
    pub(crate) fn center_time_ns(&self) -> i128 {
        (self.span_start_ns + self.span_end_ns).div_euclid(2)
    }

    pub(crate) fn window_seconds(&self) -> f64 {
        (self.span_end_ns - self.span_start_ns) as f64 / NANOSECONDS_PER_SECOND_F64
    }
}

fn max_pairwise_distance_m(positions_m: &[[f64; 3]]) -> f64 {
    let mut max_distance_m = 0.0_f64;
    for (index, a) in positions_m.iter().enumerate() {
        for b in &positions_m[index + 1..] {
            let distance_m =
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            max_distance_m = max_distance_m.max(distance_m);
        }
    }
    max_distance_m
}

/// Each channel's centred window (Python `get_synchronized_window`), channels
/// whose buffer cannot serve it left out, all truncated to the shortest.
pub(crate) fn cut_channel_windows(
    buffers: &[SensorStreamBuffer],
    channel_indices: &[usize],
    span: &OnsetAnalysisSpan,
) -> Vec<(usize, Vec<f32>)> {
    let center_time_ns = span.center_time_ns();
    let window_seconds = span.window_seconds();
    let mut windows: Vec<(usize, Vec<f32>)> = channel_indices
        .iter()
        .filter_map(|&channel| {
            let window = buffers
                .get(channel)?
                .window_centered_at(center_time_ns, window_seconds)?;
            Some((channel, window))
        })
        .collect();
    if let Some(shortest) = windows.iter().map(|(_, window)| window.len()).min() {
        for (_, window) in &mut windows {
            window.truncate(shortest);
        }
    }
    windows
}

/// What compute needs to localize one window's clusters (plan 1B consumes it
/// in `actors/dsp_compute_onset_clusters.rs`).
///
/// Contract for compute:
/// 1. `minimappr_core::onset_clustering::localize_onset_clusters(
///    &window.clustering_input, &payload.config.onset_clustering.clustering)`
///    (set `clustering_input.attribution_audible_snr_db` first if wanted);
/// 2. `window.record_clustering_result(&result)` so the buffer's next window
///    does not re-cluster these onsets;
/// 3. drop the window (dropping the payload does it) to free the buffer's
///    serial lane. Sample 0 of every signal is `span_start_ns`.
// Read by compute (plan 1B); until that lands only tests read the fields.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct OnsetClusterAnalysisWindow {
    /// Siblings' `solve_provenance.onset_cluster.analysis_window_id`.
    pub(crate) analysis_window_id: String,
    pub(crate) trigger: LocalizationTriggerSource,
    pub(crate) span: OnsetAnalysisSpan,
    /// Covered sensors only, consumed onsets from the buffer's memory, the
    /// sidecar's GCC interpolation factor and far-field default range.
    pub(crate) clustering_input: OnsetClusteringInput,
    /// Sensor id -> buffer channel index (= index into `sensor_layout`).
    pub(crate) buffer_channel_by_sensor_id: BTreeMap<String, usize>,
    /// Why the coverage wait ended (`onset_cluster_span_coverage` reasons).
    pub(crate) coverage_stop_reason: &'static str,
    /// Eligible sensors left out because their audio did not cover the span.
    pub(crate) uncovered_sensor_ids: Vec<String>,
    pub(crate) lane_ticket: Arc<OnsetClusterLaneTicket>,
}

#[allow(dead_code)] // Called by compute (plan 1B).
impl OnsetClusterAnalysisWindow {
    pub(crate) fn record_clustering_result(&self, result: &OnsetClusteringResult) {
        self.lane_ticket.record_clustering_result(result);
    }

    /// Packet time of a sample of this window (Python's
    /// `span_start_ns + int(sample * 1e9 / sample_rate)`).
    pub(crate) fn sample_time_ns(&self, sample_index: usize) -> i128 {
        let offset_ns = (sample_index as f64 * NANOSECONDS_PER_SECOND_F64)
            / f64::from(self.clustering_input.sample_rate_hz);
        self.span.span_start_ns + offset_ns.trunc() as i128
    }
}
