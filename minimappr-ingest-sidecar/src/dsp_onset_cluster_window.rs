//! Onset-clustering analysis windows on the live sidecar path (plan package
//! 1A; call sites placed by 0A in `dsp_dispatch_gates.rs` / `dsp_worker.rs`).
//!
//! - `register_onset_cluster_trigger` (once per committed event trigger while
//!   `config.onset_clustering.enabled`) queues a window `[centre - pre,
//!   centre + post + max inter-sensor delay]` on the trigger's buffer, with a
//!   localization-free payload template snapshotted at trigger.
//! - `take_ready_onset_cluster_windows` decides at batch boundaries only
//!   (network skew interleaves members within a batch, so mid-batch a channel
//!   can look covered while a hole the same batch backfills is still open;
//!   same rule as the coverage-wait scheduler). Per buffer, the oldest window
//!   is released once the Python span wait would end
//!   (`onset_cluster_span_coverage`) and the buffer's serial lane is free; its
//!   covered channels are cut and it leaves as one `ComputePayload` with
//!   `onset_cluster_window` set and `attempt_kind = onset_cluster`.
//! - One window per buffer is in flight at a time, so the consumed-onset
//!   memory (`onset_cluster_buffer_lane`) sees results in trigger order.
//!
//! The payload has `run_srp = false`, `run_classifier_render = false` and
//! `skip_localization_result = true`: the legacy SRP / render paths and the
//! covered-event ledger ignore it, and compute (plan 1B) branches on
//! `onset_cluster_window.is_some()`. Audio stays in memory throughout.

use std::collections::{HashMap, VecDeque};

use super::*;
use crate::localization_coverage_wait::{seconds_to_ns, CoverageWaitClock};

#[path = "onset_cluster_analysis_window.rs"]
mod onset_cluster_analysis_window;
#[path = "onset_cluster_buffer_lane.rs"]
mod onset_cluster_buffer_lane;
#[path = "onset_cluster_span_coverage.rs"]
mod onset_cluster_span_coverage;

use self::onset_cluster_analysis_window::cut_channel_windows;
pub(crate) use self::onset_cluster_analysis_window::{
    OnsetAnalysisSpan, OnsetClusterAnalysisWindow,
};
pub(crate) use self::onset_cluster_buffer_lane::OnsetClusterBufferLane;
use self::onset_cluster_span_coverage::{
    decide_onset_span_coverage, ChannelTimeRange, OnsetSpanCoverageDecision, OnsetSpanWaitBudget,
    SpanActivityTracker,
};
use minimappr_core::onset_clustering::OnsetClusteringInput;

/// A window waiting for its span to be covered (and for its buffer's lane).
struct PendingOnsetClusterWindow {
    span: OnsetAnalysisSpan,
    trigger: LocalizationTriggerSource,
    /// Solve-eligible buffer channels of the trigger's layout.
    eligible_channels: Vec<usize>,
    tracker: SpanActivityTracker,
    registered_at_ns: u128,
    payload_template: ComputePayload,
}

#[derive(Default)]
struct BufferOnsetClusterWindows {
    /// Oldest first.
    pending: VecDeque<PendingOnsetClusterWindow>,
    lane: OnsetClusterBufferLane,
}

/// Pending windows and consumed-onset memory, per buffer key.
#[derive(Default)]
pub(crate) struct OnsetClusterWindowState {
    clock: CoverageWaitClock,
    by_buffer_key: HashMap<String, BufferOnsetClusterWindows>,
}

impl OnsetClusterWindowState {
    pub(crate) fn forget_buffer(&mut self, buffer_key: &str) {
        self.by_buffer_key.remove(buffer_key);
    }

    #[cfg(test)]
    pub(crate) fn set_clock(&mut self, clock: CoverageWaitClock) {
        self.clock = clock;
    }

    #[cfg(test)]
    pub(crate) fn pending_count(&self, buffer_key: &str) -> usize {
        self.by_buffer_key
            .get(buffer_key)
            .map_or(0, |windows| windows.pending.len())
    }

    #[cfg(test)]
    pub(crate) fn lane_is_busy(&self, buffer_key: &str) -> bool {
        self.by_buffer_key
            .get(buffer_key)
            .is_some_and(|windows| windows.lane.is_busy())
    }
}

fn channel_time_ranges(
    buffers: &[SensorStreamBuffer],
    channels: &[usize],
) -> Vec<Option<ChannelTimeRange>> {
    channels
        .iter()
        .map(|&channel| {
            let buffer = buffers.get(channel)?;
            Some(ChannelTimeRange {
                start_ns: buffer.start_time_ns()?,
                end_ns: buffer.end_time_ns()?,
            })
        })
        .collect()
}

fn solve_eligible_channels(layout: &SolveSensorLayout, buffer_channel_count: usize) -> Vec<usize> {
    (0..layout.sensor_count().min(buffer_channel_count))
        .filter(|index| {
            !layout
                .excluded_sensors
                .iter()
                .any(|excluded| excluded.sensor_index == *index)
        })
        .collect()
}

impl DspWorker {
    /// Queue the analysis window of one committed trigger. Call site:
    /// `dispatch_buffered_manifest`, guarded by `config.onset_clustering.enabled`.
    pub(super) fn register_onset_cluster_trigger(
        &mut self,
        _gate_key: &str,
        owned: &OwnedManifestAudio,
        event_center_time_ns: i128,
        trigger: LocalizationTriggerSource,
    ) {
        let layout = &owned.sensor_layout;
        let buffer_channel_count = self.buffers.get(&owned.buffer_key).map_or(0, Vec::len);
        let eligible_channels = solve_eligible_channels(layout, buffer_channel_count);
        if eligible_channels.is_empty() {
            return;
        }
        let eligible_positions: Vec<[f64; 3]> = eligible_channels
            .iter()
            .map(|&channel| layout.sensors[channel].position_m)
            .collect();
        let launch = &self.config.onset_clustering;
        let span = OnsetAnalysisSpan::for_trigger(
            event_center_time_ns,
            launch.analysis_pre_trigger_seconds,
            launch.analysis_post_trigger_seconds,
            &eligible_positions,
            f64::from(owned.effective_sound_speed_mps),
        );
        let payload_template = self.onset_cluster_payload_template(owned, &span);
        let max_pending = self
            .config
            .localization_solve
            .localization_coverage_max_pending_per_buffer
            .max(1);
        let now_ns = self.onset_cluster_windows.clock.now_ns();
        let windows = self
            .onset_cluster_windows
            .by_buffer_key
            .entry(owned.buffer_key.clone())
            .or_default();
        // Bounded: a compute backlog must not grow memory without limit. The
        // oldest window's audio is the likeliest to be pruned by the time the
        // lane frees, so it goes first.
        while windows.pending.len() >= max_pending {
            if let Some(dropped) = windows.pending.pop_front() {
                warn!(
                    buffer_key = %owned.buffer_key,
                    trigger_event_time_ns = %dropped.span.trigger_event_time_ns,
                    "onset cluster window dropped: per-buffer pending limit reached"
                );
            }
        }
        let mut tracker = SpanActivityTracker::default();
        if let Some(buffers) = self.buffers.get(&owned.buffer_key) {
            tracker.observe(&channel_time_ranges(buffers, &eligible_channels), now_ns);
        }
        windows.pending.push_back(PendingOnsetClusterWindow {
            span,
            trigger,
            eligible_channels,
            tracker,
            registered_at_ns: now_ns,
            payload_template,
        });
    }

    /// Release ready windows (one per buffer whose lane is free). Call sites:
    /// `ingest_batch_and_dispatch`, per manifest (progress only) and at the
    /// batch boundary (decisions), guarded by `config.onset_clustering.enabled`.
    pub(super) fn take_ready_onset_cluster_windows(
        &mut self,
        at_batch_boundary: bool,
    ) -> Vec<ComputePayload> {
        let now_ns = self.onset_cluster_windows.clock.now_ns();
        let launch = &self.config.onset_clustering;
        let budget = OnsetSpanWaitBudget {
            stall_budget_ns: seconds_to_ns(launch.buffer_wait_max_seconds),
            total_cap_ns: seconds_to_ns(launch.buffer_wait_total_cap_seconds),
        };
        let mut ready = Vec::new();
        let mut evicted_buffer_keys = Vec::new();
        for (buffer_key, windows) in self.onset_cluster_windows.by_buffer_key.iter_mut() {
            let Some(buffers) = self.buffers.get(buffer_key) else {
                evicted_buffer_keys.push(buffer_key.clone());
                continue;
            };
            for pending in windows.pending.iter_mut() {
                let ranges = channel_time_ranges(buffers, &pending.eligible_channels);
                pending.tracker.observe(&ranges, now_ns);
            }
            if !at_batch_boundary || windows.lane.is_busy() {
                continue;
            }
            // Windows that end without audio are dropped, so the next one in
            // line is tried in the same pass.
            while let Some(front) = windows.pending.front() {
                let ranges = channel_time_ranges(buffers, &front.eligible_channels);
                let decision = decide_onset_span_coverage(
                    &ranges,
                    front.span.span_start_ns,
                    front.span.span_end_ns,
                    &front.tracker,
                    budget,
                    now_ns.saturating_sub(front.registered_at_ns),
                    now_ns,
                );
                let OnsetSpanCoverageDecision::Ready {
                    covered_channel_positions,
                    stop_reason,
                } = decision
                else {
                    break;
                };
                let pending = windows.pending.pop_front().expect("front exists");
                if let Some(payload) = release_window(
                    pending,
                    buffers,
                    &windows.lane,
                    &covered_channel_positions,
                    stop_reason,
                    launch.dedupe_ttl_seconds,
                ) {
                    ready.push(payload);
                    break;
                }
            }
        }
        for buffer_key in evicted_buffer_keys {
            self.onset_cluster_windows.forget_buffer(&buffer_key);
        }
        ready
    }

    /// Localization-free payload snapshotted at trigger (layout, clock
    /// evidence, noise floors, environment); the window is attached at release.
    fn onset_cluster_payload_template(
        &self,
        owned: &OwnedManifestAudio,
        span: &OnsetAnalysisSpan,
    ) -> ComputePayload {
        let mut manifest = owned.manifest.clone();
        // Disk-backed ingest still persists the cluster manifests, even though
        // the marker below makes the template memory-path.
        let persist_results_to_disk = source_manifest_was_persisted(&manifest);
        // Memory path: the trigger frame's own payload stays the only one
        // that consumes a persisted source manifest.
        manifest.raw_payload = Some(Vec::new());
        let channel_count = owned.buffer_channel_count;
        let node_clock_assessments = self
            .node_clock_quality
            .snapshot_for_layout(&owned.sensor_layout);
        let pair_admission = SolvePairAdmission::compute(
            &owned.sensor_layout,
            &[],
            &node_clock_assessments,
            &self.config.localization_solve,
        );
        ComputePayload {
            persist_results_to_disk,
            manifest,
            stream_key: owned.buffer_key.clone(),
            channel_states: Vec::new(),
            active_channels: Vec::new(),
            classification_windows: vec![Vec::new(); channel_count],
            listenable_classification_windows: vec![Vec::new(); channel_count],
            classification_coverage: vec![None; channel_count],
            classifier_render_start_ns: None,
            classifier_render_end_ns: None,
            localization_window_center_time_ns: span.center_time_ns(),
            localization_window_seconds: span.window_seconds(),
            node_noise_floor_rms: self
                .localization_trigger
                .node_noise_floor_snapshot(&owned.sensor_layout),
            sensor_layout: owned.sensor_layout.clone(),
            solve_id: new_solve_id(),
            attempt_kind: SolveAttemptKind::OnsetCluster,
            detector_family: SolveAttemptKind::OnsetCluster.detector_family(),
            classifier_clip_kind: ClassifierClipKind::Survey,
            onset_cluster_window: None,
            shared_event_solve: None,
            pair_admission,
            node_clock_assessments,
            source_ids: owned.source_ids.clone(),
            sr: owned.sr,
            now_ns: owned.now_ns,
            effective_sound_speed_mps: owned.effective_sound_speed_mps,
            reported_temperature_c: owned.decoded.temperature_c,
            reported_humidity_fraction: owned.decoded.humidity_fraction,
            reported_environment_source: owned.decoded.environment_source.clone(),
            run_srp: false,
            run_classifier_render: false,
            skip_localization_result: true,
            omni_fallback_reason: None,
            omni_channels_override: None,
            listenable_omni_channels_override: None,
            manifest_store: self.manifest_store.clone(),
            derived_cache: self.derived_cache.clone(),
            state: self.state.clone(),
            classification_tx: self.classification_tx.clone(),
            dsp_event_publisher: self.dsp_event_publisher.clone(),
            config: self.config.clone(),
            consumed_since_prune: self.consumed_manifests_since_prune.clone(),
            diagnostics: self.diagnostics.clone(),
        }
    }
}

/// Cut the covered channels and attach the window, or `None` (logged) when
/// no channel covers the span (Python's `onset_span_uncovered` drop).
fn release_window(
    pending: PendingOnsetClusterWindow,
    buffers: &[SensorStreamBuffer],
    lane: &OnsetClusterBufferLane,
    covered_channel_positions: &[usize],
    stop_reason: &'static str,
    dedupe_ttl_seconds: f64,
) -> Option<ComputePayload> {
    let PendingOnsetClusterWindow {
        span,
        trigger,
        eligible_channels,
        payload_template: mut payload,
        ..
    } = pending;
    let covered_channels: Vec<usize> = covered_channel_positions
        .iter()
        .map(|&position| eligible_channels[position])
        .collect();
    let windows = cut_channel_windows(buffers, &covered_channels, &span);
    if windows.is_empty() || windows[0].1.is_empty() {
        debug!(
            buffer_key = %payload.stream_key,
            trigger_event_time_ns = %span.trigger_event_time_ns,
            stop_reason,
            "onset cluster window dropped: span uncovered"
        );
        return None;
    }
    let layout = payload.sensor_layout.clone();
    let mut clustering_input = OnsetClusteringInput {
        sensor_signals: Default::default(),
        sensor_positions_m: Default::default(),
        sensor_node_ids: Default::default(),
        sample_rate_hz: payload.sr,
        sound_speed_mps: f64::from(payload.effective_sound_speed_mps),
        interpolation_factor: payload.config.gcc_phat_interp_factor,
        far_field_default_range_m: f64::from(payload.config.localization_far_field_default_range_m),
        compact_array_guard: payload.config.compact_array_guard,
        consumed_onset_samples_by_node: Default::default(),
        attribution_audible_snr_db: None,
    };
    let mut buffer_channel_by_sensor_id = std::collections::BTreeMap::new();
    let mut active_channels = Vec::with_capacity(windows.len());
    for (channel, window) in windows {
        let sensor = &layout.sensors[channel];
        clustering_input.sensor_signals.insert(
            sensor.sensor_id.clone(),
            window.into_iter().map(f64::from).collect(),
        );
        clustering_input
            .sensor_positions_m
            .insert(sensor.sensor_id.clone(), sensor.position_m);
        clustering_input
            .sensor_node_ids
            .insert(sensor.sensor_id.clone(), sensor.node_id.clone());
        buffer_channel_by_sensor_id.insert(sensor.sensor_id.clone(), channel);
        active_channels.push(channel);
    }
    let uncovered_sensor_ids = eligible_channels
        .iter()
        .filter(|channel| !active_channels.contains(channel))
        .map(|&channel| layout.sensors[channel].sensor_id.clone())
        .collect();
    let opened = lane.open(
        span.span_start_ns,
        payload.sr,
        span.trigger_event_time_ns,
        dedupe_ttl_seconds,
    );
    clustering_input.consumed_onset_samples_by_node = opened.consumed_onset_samples_by_node;
    payload.pair_admission = SolvePairAdmission::compute(
        &layout,
        &active_channels,
        &payload.node_clock_assessments,
        &payload.config.localization_solve,
    );
    payload.active_channels = active_channels;
    payload.onset_cluster_window = Some(OnsetClusterAnalysisWindow {
        analysis_window_id: new_solve_id(),
        trigger,
        span,
        clustering_input,
        buffer_channel_by_sensor_id,
        coverage_stop_reason: stop_reason,
        uncovered_sensor_ids,
        lane_ticket: std::sync::Arc::new(opened.ticket),
    });
    Some(payload)
}

#[cfg(test)]
#[path = "dsp_onset_cluster_window_tests.rs"]
mod dsp_onset_cluster_window_tests;
