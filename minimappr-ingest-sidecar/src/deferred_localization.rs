//! Per-cluster-buffer parking lot for localizations held by the coverage wait
//! (see `localization_coverage_wait.rs` for the policy and why it exists).
//!
//! Bounded by construction: at most `max_pending_per_buffer` pending
//! localizations per buffer key (one more supersedes and dispatches the
//! oldest), and buffer keys are evicted together with their stream buffers.
//! More than one may be parked because on a km-spread network a second event
//! can trigger while the first still waits seconds for the far node's audio;
//! superseding it would solve it without that node. Ready payloads go to a
//! small outbox the worker drains after every manifest and poll tick.
//!
//! A released solve re-reads its clock evidence (`NodeClockQualityTracker`)
//! instead of keeping the trigger-time snapshot: a step re-anchor during the
//! wait retimes the parked window's audio, so its penalty must apply, and a
//! recovery that cleared during the wait must not keep the stale penalty.

use std::collections::{HashMap, VecDeque};

use crate::{
    dsp::SensorStreamBuffer,
    dsp_worker::{
        channel_coverage_ending_at, channel_windows_ending_at,
        channel_windows_ending_at_with_gap_concealment, classifier_render_bounds_from_windows,
        eligible_localization_channels, localization_channel_states_centered, new_solve_id,
        ComputePayload, NodeClockQualityTracker, SolvePairAdmission,
    },
    localization_coverage_wait::{
        evaluate_window_coverage, ChannelStreamActivityTracker, CoverageWaitClock,
        CoverageWaitDecision, LocalizationCoverageWaitConfig, LocalizationWindowSpan,
        STOP_REASON_SUPERSEDED,
    },
};

/// A join or eviction reordered the buffer's channels; the parked solve is
/// dispatched against the old order its layout snapshot indexes.
pub(crate) const STOP_REASON_LAYOUT_REORDERED: &str = "layout_reordered";

/// One finished coverage decision, for the `/api/v1/dsp/status` counters that
/// mirror Python's `localization_coverage_wait_stop_reasons` / `_max_ms`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CoverageWaitOutcome {
    pub(crate) stop_reason: &'static str,
    pub(crate) waited_ns: u128,
}

/// A classifier render that fell due on a parked trigger frame. It rides the
/// deferred payload (review M3): rendering on the trigger frame published a
/// second, poorer `localization_result`, and the render's `derived_handle`
/// must reach Python on the single cross-node result instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DeferredClassifierRender {
    pub(crate) end_ns: i128,
    pub(crate) window_seconds: f64,
}

struct PendingLocalization {
    span: LocalizationWindowSpan,
    first_deferred_ns: u128,
    /// The trigger node's onset, when the window was started at it.
    trigger_onset_time_ns: Option<i128>,
    payload_template: ComputePayload,
    classifier_render: Option<DeferredClassifierRender>,
}

#[derive(Default)]
struct BufferCoverageWaitState {
    tracker: ChannelStreamActivityTracker,
    /// Oldest first.
    pending: VecDeque<PendingLocalization>,
}

pub(crate) struct DeferredLocalizationScheduler {
    config: LocalizationCoverageWaitConfig,
    max_pending_per_buffer: usize,
    clock: CoverageWaitClock,
    states_by_buffer_key: HashMap<String, BufferCoverageWaitState>,
    ready_payloads: Vec<ComputePayload>,
    outcomes: Vec<CoverageWaitOutcome>,
}

impl DeferredLocalizationScheduler {
    pub(crate) fn new(config: LocalizationCoverageWaitConfig, max_pending_per_buffer: usize) -> Self {
        Self {
            config,
            max_pending_per_buffer: max_pending_per_buffer.max(1),
            clock: CoverageWaitClock::default(),
            states_by_buffer_key: HashMap::new(),
            ready_payloads: Vec::new(),
            outcomes: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_clock(&mut self, clock: CoverageWaitClock) {
        self.clock = clock;
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    #[cfg(test)]
    pub(crate) fn has_pending(&self, buffer_key: &str) -> bool {
        self.states_by_buffer_key
            .get(buffer_key)
            .is_some_and(|state| !state.pending.is_empty())
    }

    /// Window centres of the solves parked on `buffer_key`, oldest first.
    pub(crate) fn pending_window_center_times_ns(&self, buffer_key: &str) -> Vec<i128> {
        self.states_by_buffer_key
            .get(buffer_key)
            .map(|state| {
                state
                    .pending
                    .iter()
                    .map(|pending| pending.span.center_time_ns)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Record channel progress for `buffer_key` (stall accounting). Called
    /// after every append to that buffer; never dispatches mid-batch.
    pub(crate) fn observe_channel_progress(
        &mut self,
        buffer_key: &str,
        buffers: &[SensorStreamBuffer],
    ) {
        if !self.config.enabled {
            return;
        }
        let now_ns = self.clock.now_ns();
        self.states_by_buffer_key
            .entry(buffer_key.to_string())
            .or_default()
            .tracker
            .observe(buffers, now_ns);
    }

    /// Batch-boundary path (end of every DSP poll cycle): re-evaluates every
    /// pending window. Deciding only here, never mid-batch, matters because
    /// network skew interleaves members within one batch: mid-batch a member
    /// can show frame k+1 with frame k still a hole that the same batch
    /// backfills a moment later.
    pub(crate) fn service_all(
        &mut self,
        buffers_by_key: &HashMap<String, Vec<SensorStreamBuffer>>,
        clock_evidence: &NodeClockQualityTracker,
    ) {
        if !self.config.enabled {
            return;
        }
        let now_ns = self.clock.now_ns();
        for (buffer_key, state) in self.states_by_buffer_key.iter_mut() {
            if state.pending.is_empty() {
                continue;
            }
            let Some(buffers) = buffers_by_key.get(buffer_key) else {
                state.pending.clear();
                continue;
            };
            state.tracker.observe(buffers, now_ns);
            Self::service_state(
                state,
                buffers,
                clock_evidence,
                self.config,
                now_ns,
                &mut self.ready_payloads,
                &mut self.outcomes,
            );
        }
    }

    /// Decision for a fresh localization candidate (no time waited yet).
    pub(crate) fn evaluate_new_candidate(
        &self,
        buffer_key: &str,
        buffers: &[SensorStreamBuffer],
        span: LocalizationWindowSpan,
    ) -> CoverageWaitDecision {
        let Some(state) = self.states_by_buffer_key.get(buffer_key) else {
            return CoverageWaitDecision::Ready {
                stop_reason: crate::localization_coverage_wait::STOP_REASON_ALL_COVERED,
            };
        };
        evaluate_window_coverage(
            buffers,
            span,
            &state.tracker,
            self.config,
            0,
            self.clock.now_ns(),
        )
    }

    /// Park a localization-only payload (plus any classifier render due on
    /// the same frame) until `span` is covered. When the buffer already holds
    /// `max_pending_per_buffer`, the oldest is dispatched first.
    pub(crate) fn defer(
        &mut self,
        buffer_key: &str,
        buffers: &[SensorStreamBuffer],
        span: LocalizationWindowSpan,
        payload_template: ComputePayload,
        classifier_render: Option<DeferredClassifierRender>,
        trigger_onset_time_ns: Option<i128>,
        clock_evidence: &NodeClockQualityTracker,
    ) {
        let now_ns = self.clock.now_ns();
        let state = self
            .states_by_buffer_key
            .entry(buffer_key.to_string())
            .or_default();
        while state.pending.len() >= self.max_pending_per_buffer {
            let Some(superseded) = state.pending.pop_front() else {
                break;
            };
            let waited_ns = now_ns.saturating_sub(superseded.first_deferred_ns);
            self.ready_payloads
                .push(finalize_pending_payload(superseded, buffers, clock_evidence));
            self.outcomes.push(CoverageWaitOutcome {
                stop_reason: STOP_REASON_SUPERSEDED,
                waited_ns,
            });
        }
        state.pending.push_back(PendingLocalization {
            span,
            first_deferred_ns: now_ns,
            trigger_onset_time_ns,
            payload_template,
            classifier_render,
        });
    }

    /// Another node heard the event at `onset_time_ns`: every solve parked on
    /// `buffer_key` whose window starts later moves back to start there, if the
    /// onset precedes its trigger's by no more than `max_lead_ns(trigger_node)`
    /// (`dsp_event_first_arrival.rs`). Measured from the trigger's own onset,
    /// not the moved window, so moves cannot chain past that lead.
    pub(crate) fn start_no_later_than_onset(
        &mut self,
        buffer_key: &str,
        onset_time_ns: i128,
        max_lead_ns: impl Fn(&str) -> Option<i128>,
    ) {
        let Some(state) = self.states_by_buffer_key.get_mut(buffer_key) else {
            return;
        };
        for pending in &mut state.pending {
            let Some(trigger_onset_time_ns) = pending.trigger_onset_time_ns else {
                continue;
            };
            let (window_start_ns, _) = pending.span.start_and_end_ns();
            let trigger_node_id = &pending.payload_template.sensor_layout.reporting_node_id;
            if onset_time_ns < window_start_ns
                && max_lead_ns(trigger_node_id)
                    .is_some_and(|max_lead_ns| trigger_onset_time_ns - onset_time_ns <= max_lead_ns)
            {
                pending.span.center_time_ns -= window_start_ns - onset_time_ns;
            }
        }
    }

    pub(crate) fn record_immediate_outcome(&mut self, stop_reason: &'static str) {
        self.outcomes.push(CoverageWaitOutcome {
            stop_reason,
            waited_ns: 0,
        });
    }

    pub(crate) fn take_ready_payloads(&mut self) -> Vec<ComputePayload> {
        std::mem::take(&mut self.ready_payloads)
    }

    pub(crate) fn take_outcomes(&mut self) -> Vec<CoverageWaitOutcome> {
        std::mem::take(&mut self.outcomes)
    }

    /// Dispatch any parked solve now, against `buffers` as they are, and drop
    /// the buffer's state (its channel order is about to change).
    pub(crate) fn release_pending_and_forget(
        &mut self,
        buffer_key: &str,
        buffers: &[SensorStreamBuffer],
        clock_evidence: &NodeClockQualityTracker,
    ) {
        let Some(state) = self.states_by_buffer_key.remove(buffer_key) else {
            return;
        };
        for pending in state.pending {
            let waited_ns = self
                .clock
                .now_ns()
                .saturating_sub(pending.first_deferred_ns);
            self.ready_payloads
                .push(finalize_pending_payload(pending, buffers, clock_evidence));
            self.outcomes.push(CoverageWaitOutcome {
                stop_reason: STOP_REASON_LAYOUT_REORDERED,
                waited_ns,
            });
        }
    }

    /// Drop all state for an evicted buffer (stale-stream purge).
    pub(crate) fn forget(&mut self, buffer_key: &str) {
        self.states_by_buffer_key.remove(buffer_key);
    }

    fn service_state(
        state: &mut BufferCoverageWaitState,
        buffers: &[SensorStreamBuffer],
        clock_evidence: &NodeClockQualityTracker,
        config: LocalizationCoverageWaitConfig,
        now_ns: u128,
        ready_payloads: &mut Vec<ComputePayload>,
        outcomes: &mut Vec<CoverageWaitOutcome>,
    ) {
        // Released oldest first, so solves leave in trigger order.
        let mut still_waiting = VecDeque::with_capacity(state.pending.len());
        while let Some(pending) = state.pending.pop_front() {
            let waited_ns = now_ns.saturating_sub(pending.first_deferred_ns);
            let decision = evaluate_window_coverage(
                buffers,
                pending.span,
                &state.tracker,
                config,
                waited_ns,
                now_ns,
            );
            match decision {
                CoverageWaitDecision::Ready { stop_reason } => {
                    ready_payloads.push(finalize_pending_payload(pending, buffers, clock_evidence));
                    outcomes.push(CoverageWaitOutcome {
                        stop_reason,
                        waited_ns,
                    });
                }
                CoverageWaitDecision::Wait => still_waiting.push_back(pending),
            }
        }
        state.pending = still_waiting;
    }
}

/// Re-read the (now fuller) buffers at the original window centre, so the
/// solve uses the trigger frame's span with every channel that arrived.
///
/// Only the channels the parked geometry describes are re-read: while a solve
/// is parked a cluster buffer only grows (a reorder releases it first), and a
/// channel index past the parked `sensor_layout` would panic SRP on the rayon
/// pool (process abort). The parked layout's exclusions (rate, cap) and the
/// pair admission (recomputed for the released coverage and the release-time
/// clock evidence) still apply.
fn finalize_pending_payload(
    pending: PendingLocalization,
    buffers: &[SensorStreamBuffer],
    clock_evidence: &NodeClockQualityTracker,
) -> ComputePayload {
    let PendingLocalization {
        span,
        payload_template: mut payload,
        classifier_render,
        ..
    } = pending;
    let parked_geometry_channel_count = payload.sensor_layout.sensor_count().min(buffers.len());
    let parked_buffers = &buffers[..parked_geometry_channel_count];
    payload.channel_states = localization_channel_states_centered(
        parked_buffers,
        span.center_time_ns,
        span.window_seconds,
    );
    payload
        .sensor_layout
        .clear_solve_excluded_channels(&mut payload.channel_states);
    payload.localization_window_center_time_ns = span.center_time_ns;
    payload.active_channels =
        eligible_localization_channels(&payload.channel_states, span.min_coverage_ratio);
    // Clock evidence may have changed while parked (a step, its re-anchor, a
    // cleared holdoff): admission, pair weights, covariance and provenance all
    // read this refreshed snapshot.
    payload.node_clock_assessments = clock_evidence.snapshot_for_layout(&payload.sensor_layout);
    // Coverage changed while parked, so admission is recomputed for the
    // released sensor set; baseline and timeline rejections still apply.
    payload.pair_admission = SolvePairAdmission::compute(
        &payload.sensor_layout,
        &payload.active_channels,
        &payload.node_clock_assessments,
        &payload.config.localization_solve,
    );
    payload.pair_admission.exclude_low_joint_coverage_pairs(
        &payload.sensor_layout,
        &payload.channel_states,
        &payload.config.localization_solve,
        payload.sr,
    );
    if let Some(render) = classifier_render {
        attach_classifier_render_windows(&mut payload, parked_buffers, render);
    }
    payload
}

/// Re-extract the trigger frame's trailing render windows from the fuller
/// buffers, so the render includes the late members too.
fn attach_classifier_render_windows(
    payload: &mut ComputePayload,
    parked_buffers: &[SensorStreamBuffer],
    render: DeferredClassifierRender,
) {
    payload.classification_windows =
        channel_windows_ending_at(parked_buffers, render.end_ns, render.window_seconds);
    payload.listenable_classification_windows = channel_windows_ending_at_with_gap_concealment(
        parked_buffers,
        render.end_ns,
        render.window_seconds,
    );
    payload.classification_coverage =
        channel_coverage_ending_at(parked_buffers, render.end_ns, render.window_seconds);
    let layout = &payload.sensor_layout;
    layout.clear_solve_excluded_channels(&mut payload.classification_windows);
    layout.clear_solve_excluded_channels(&mut payload.listenable_classification_windows);
    layout.clear_solve_excluded_channels(&mut payload.classification_coverage);
    let (render_start_ns, render_end_ns) = classifier_render_bounds_from_windows(
        render.end_ns,
        &payload.classification_windows,
        payload.sr,
    );
    payload.classifier_render_start_ns = render_start_ns;
    payload.classifier_render_end_ns = render_end_ns;
    payload.run_classifier_render = true;
}

/// Localization-only copy of a buffered-manifest payload: SRP on, no
/// classifier render (release attaches a deferred one), and the source manifest marked memory-path so the
/// original payload stays the only one that consumes a persisted manifest.
pub(crate) fn localization_only_template(
    payload: &ComputePayload,
    trigger_attempt_kind: crate::dsp_worker::SolveAttemptKind,
) -> ComputePayload {
    let mut manifest = payload.manifest.clone();
    manifest.raw_payload = Some(Vec::new());
    let channel_count = payload.channel_states.len();
    ComputePayload {
        persist_results_to_disk: payload.persist_results_to_disk,
        manifest,
        stream_key: payload.stream_key.clone(),
        channel_states: Vec::new(),
        active_channels: Vec::new(),
        classification_windows: vec![Vec::new(); channel_count],
        listenable_classification_windows: vec![Vec::new(); channel_count],
        classification_coverage: vec![None; channel_count],
        classifier_render_start_ns: None,
        classifier_render_end_ns: None,
        localization_window_center_time_ns: payload.localization_window_center_time_ns,
        localization_window_seconds: payload.localization_window_seconds,
        node_noise_floor_rms: payload.node_noise_floor_rms.clone(),
        sensor_layout: payload.sensor_layout.clone(),
        solve_id: new_solve_id(),
        attempt_kind: trigger_attempt_kind,
        detector_family: trigger_attempt_kind.detector_family(),
        classifier_clip_kind: payload.classifier_clip_kind,
        onset_cluster_window: None,
        pair_admission: payload.pair_admission.clone(),
        node_clock_assessments: payload.node_clock_assessments.clone(),
        source_ids: payload.source_ids.clone(),
        sr: payload.sr,
        now_ns: payload.now_ns,
        effective_sound_speed_mps: payload.effective_sound_speed_mps,
        reported_temperature_c: payload.reported_temperature_c,
        reported_humidity_fraction: payload.reported_humidity_fraction,
        reported_environment_source: payload.reported_environment_source.clone(),
        run_srp: channel_count >= crate::dsp_worker::MIN_SRP_CHANNEL_COUNT,
        run_classifier_render: false,
        skip_localization_result: false,
        omni_fallback_reason: payload.omni_fallback_reason.clone(),
        shared_event_solve: None,
        omni_channels_override: None,
        listenable_omni_channels_override: None,
        manifest_store: payload.manifest_store.clone(),
        derived_cache: payload.derived_cache.clone(),
        state: payload.state.clone(),
        classification_tx: payload.classification_tx.clone(),
        dsp_event_publisher: payload.dsp_event_publisher.clone(),
        config: payload.config.clone(),
        consumed_since_prune: payload.consumed_since_prune.clone(),
        diagnostics: payload.diagnostics.clone(),
    }
}
