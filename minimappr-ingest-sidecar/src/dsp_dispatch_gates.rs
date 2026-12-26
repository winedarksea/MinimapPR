//! Dispatch decisions for a buffered manifest: cadence/cooldown/render
//! gates and the `ComputePayload` they produce.

use super::dsp_event_first_arrival::onset_aligned_trigger_time_ns;
use super::dsp_same_sound_gate::array_crossing_seconds;
use super::*;
use crate::dsp_detection_funnel_counters::{record_detection_funnel, TriggerRejectionReason};

pub(super) struct BufferedManifestTimingGates {
    /// The gate that opened an event solve on this frame (cooldown and
    /// cadence open); not yet committed.
    pub(super) event_trigger: Option<LocalizationTriggerSource>,
    /// The frame that trigger is placed on and committed under: this one, or
    /// on a wide array the earlier one its sound began in.
    pub(super) event_frame: TriggerFrame,
    pub(super) on_localization_cadence: bool,
    pub(super) on_heartbeat_cadence: bool,
    pub(super) run_classifier_render: bool,
    pub(super) run_srp: bool,
}

impl BufferedManifestTimingGates {
    /// A solve forced by a due classifier render between triggers is a
    /// scheduled render.
    fn solve_attempt_kind(&self) -> SolveAttemptKind {
        match (self.run_srp, self.event_trigger) {
            (false, _) => SolveAttemptKind::NotAttempted,
            (true, Some(source)) => source.attempt_kind(),
            (true, None) => SolveAttemptKind::ScheduledClassifierRender,
        }
    }

    /// The family whose trigger opened the solve; `broadband` otherwise.
    fn solve_detector_family(&self) -> DetectorFamily {
        match (self.run_srp, self.event_trigger) {
            (true, Some(source)) => source.detector_family(),
            _ => DetectorFamily::Broadband,
        }
    }
}

impl DspWorker {
    pub(super) fn dispatch_large_array_manifest(
        &mut self,
        owned: OwnedManifestAudio,
        pending_backlog_depth: usize,
        reason: &str,
    ) -> Option<ComputePayload> {
        if !self.should_publish_classifier_render(
            &owned.sensor_layout.dispatch_gate_key(&owned.buffer_key),
            owned.now_ns,
            pending_backlog_depth,
        ) {
            self.defer_source_manifest_consumption(&owned.manifest);
            return None;
        }

        let omni_channels = owned.decoded.channels.clone();
        let node_clock_assessments = self
            .node_clock_quality
            .snapshot_for_layout(&owned.sensor_layout);
        let pair_admission = SolvePairAdmission::compute(
            &owned.sensor_layout,
            &[],
            &node_clock_assessments,
            &self.config.localization_solve,
        );
        Some(ComputePayload {
            persist_results_to_disk: source_manifest_was_persisted(&owned.manifest),
            manifest: owned.manifest,
            stream_key: owned.buffer_key,
            channel_states: (0..owned.buffer_channel_count)
                .map(|_| LocalizationChannelState::default())
                .collect(),
            active_channels: Vec::new(),
            classification_windows: (0..owned.buffer_channel_count)
                .map(|_| Vec::new())
                .collect(),
            listenable_classification_windows: (0..owned.buffer_channel_count)
                .map(|_| Vec::new())
                .collect(),
            classification_coverage: (0..owned.buffer_channel_count).map(|_| None).collect(),
            classifier_render_start_ns: Some(owned.buffer_start_time_ns.max(0) as u128),
            classifier_render_end_ns: Some(owned.buffer_end_time_ns.max(0) as u128),
            localization_window_center_time_ns: owned.buffer_start_time_ns
                + (owned.buffer_end_time_ns - owned.buffer_start_time_ns) / 2,
            localization_window_seconds: self.config.window_seconds,
            node_noise_floor_rms: self
                .localization_trigger
                .node_noise_floor_snapshot(&owned.sensor_layout),
            sensor_layout: owned.sensor_layout,
            node_clock_assessments,
            solve_id: new_solve_id(),
            attempt_kind: SolveAttemptKind::NotAttempted,
            detector_family: DetectorFamily::Broadband,
            classifier_clip_kind: ClassifierClipKind::Survey,
            onset_cluster_window: None,
            pair_admission,
            source_ids: owned.source_ids,
            sr: owned.sr,
            now_ns: owned.now_ns,
            effective_sound_speed_mps: owned.effective_sound_speed_mps,
            reported_temperature_c: owned.decoded.temperature_c,
            reported_humidity_fraction: owned.decoded.humidity_fraction,
            reported_environment_source: owned.decoded.environment_source,
            run_srp: false,
            run_classifier_render: true,
            skip_localization_result: true,
            omni_fallback_reason: Some(reason.to_string()),
            shared_event_solve: None,
            omni_channels_override: Some(omni_channels.clone()),
            listenable_omni_channels_override: Some(omni_channels),
            manifest_store: self.manifest_store.clone(),
            derived_cache: self.derived_cache.clone(),
            state: self.state.clone(),
            classification_tx: self.classification_tx.clone(),
            dsp_event_publisher: self.dsp_event_publisher.clone(),
            config: self.config.clone(),
            consumed_since_prune: self.consumed_manifests_since_prune.clone(),
            diagnostics: self.diagnostics.clone(),
        })
    }

    pub(super) fn resolve_buffered_manifest_timing_gates(
        &mut self,
        gate_key: &str,
        layout_can_solve: bool,
        audio_end_ns: u128,
        pending_backlog_depth: usize,
        trigger_evidence: LocalizationTriggerEvidence<'_>,
    ) -> BufferedManifestTimingGates {
        // A buffer that cannot solve has no event trigger; its node stays
        // visible through the heartbeat cadence.
        let mut event_frame = trigger_evidence.frame;
        let (event_trigger, broadband_rejection) = if layout_can_solve {
            let broadband_outcome =
                self.localization_trigger_opening(gate_key, trigger_evidence);
            let broadband_trigger = broadband_outcome.ok().map(|opened| opened.source);
            if let Ok(opened) = broadband_outcome {
                event_frame = opened.frame;
            }
            // Each enabled family sees every frame (its detector keeps state);
            // the broadband trigger, then earlier families, win a tie.
            let family_policies = &self.config.detector_families.policies;
            let impulse_enabled = family_policies.is_enabled(DetectorFamily::Impulse);
            let sustained_narrowband_enabled =
                family_policies.is_enabled(DetectorFamily::SustainedNarrowband);
            let continuous_source_enabled =
                family_policies.is_enabled(DetectorFamily::ContinuousSource);
            let impulse_trigger = if impulse_enabled {
                self.impulse_family_trigger_opening(gate_key, audio_end_ns, trigger_evidence)
            } else {
                None
            };
            let sustained_narrowband_trigger =
                if sustained_narrowband_enabled {
                    self.sustained_narrowband_family_trigger_opening(
                        gate_key,
                        audio_end_ns,
                        trigger_evidence,
                    )
                } else {
                    None
                };
            let continuous_source_trigger =
                if continuous_source_enabled {
                    self.continuous_source_cadence_opening(
                        gate_key,
                        audio_end_ns,
                        trigger_evidence,
                        broadband_trigger.is_some()
                            || impulse_trigger.is_some()
                            || sustained_narrowband_trigger.is_some(),
                    )
                } else {
                    None
                };
            // A closed call that loses the frame to an earlier source is not
            // solved, so it must not become the family's same-event anchor.
            if sustained_narrowband_trigger.is_some()
                && (broadband_trigger.is_some() || impulse_trigger.is_some())
            {
                self.discard_pending_sustained_narrowband_call(gate_key);
            }
            let opened = broadband_trigger
                .or(impulse_trigger)
                .or(sustained_narrowband_trigger)
                .or(continuous_source_trigger);
            (opened, broadband_outcome.err())
        } else {
            (None, Some(TriggerRejectionReason::SinglePointNode))
        };
        if let (None, Some(reason)) = (event_trigger, broadband_rejection) {
            record_detection_funnel(self.diagnostics.as_ref(), |funnel| {
                funnel.record_trigger_rejected(reason)
            });
        }
        let on_localization_cadence = event_trigger.is_some();
        let run_classifier_render =
            self.should_publish_classifier_render(gate_key, audio_end_ns, pending_backlog_depth);
        let run_srp = layout_can_solve && (on_localization_cadence || run_classifier_render);
        let on_heartbeat_cadence =
            on_localization_cadence || self.should_emit_heartbeat(gate_key, audio_end_ns);
        BufferedManifestTimingGates {
            event_trigger,
            event_frame,
            on_localization_cadence,
            on_heartbeat_cadence,
            run_classifier_render,
            run_srp,
        }
    }

    pub(super) async fn dispatch_buffered_manifest(
        &mut self,
        owned: OwnedManifestAudio,
        buffered: BufferedManifestAudio,
        pending_backlog_depth: usize,
    ) -> Option<ComputePayload> {
        let gate_key = owned.sensor_layout.dispatch_gate_key(&owned.buffer_key);
        let solve_eligible_sensor_count = owned.sensor_layout.solve_eligible_sensor_count();
        // SRP's minimum, or (height-constrained solve on) three point nodes;
        // flag off this is exactly `solve_eligible_sensor_count >= 4`.
        let layout_can_solve = self
            .config
            .localization_solve
            .height_constrained
            .layout_can_solve(&owned.sensor_layout);
        // Only the final contiguous segment of an upload reaches dispatch, so
        // the floor follows the audio each solve decision is made on.
        self.localization_trigger.observe_node_session(
            &owned.sensor_layout.reporting_node_id,
            owned
                .decoded
                .frame_timing
                .last()
                .and_then(|frame| frame.boot_session),
            owned.now_ns,
            u128::from(self.config.stream_inactivity_evict_seconds) * 1_000_000_000,
        );
        let node_frame = self.localization_trigger.observe_node_frame(
            &owned.sensor_layout.reporting_node_id,
            &owned.decoded.channels,
            owned.sr,
            array_crossing_seconds(&owned.sensor_layout),
        );
        self.localization_trigger.observe_node_audio(
            &owned.decoded.channels,
            owned.sr,
            &owned.sensor_layout,
            buffered.end_ns,
        );
        if let Some(buffers) = self.buffers.get(&owned.buffer_key) {
            self.deferred_localizations
                .observe_channel_progress(&owned.buffer_key, buffers);
        }
        if buffered
            .channel_states
            .iter()
            .all(|state| state.coverage.is_none())
        {
            let run_classifier_render = self.should_publish_classifier_render(
                &gate_key,
                buffered.audio_end_ns,
                pending_backlog_depth,
            );
            if run_classifier_render {
                debug!(
                    manifest_id = %owned.manifest.manifest_id,
                    "DSP worker: no localization coverage window after buffering; publishing omni fallback render"
                );
                let Some(buffers) = self.buffers.get(&owned.buffer_key) else {
                    error!(stream_key = %owned.stream_key, buffer_key = %owned.buffer_key, "stream buffers missing after append in omni fallback path — skipping");
                    return None;
                };
                let fallback_render_windows = channel_windows_ending_at(
                    buffers,
                    buffered.end_ns,
                    owned.classification_window_sec,
                );
                let listenable_fallback_render_windows =
                    channel_windows_ending_at_with_gap_concealment(
                        buffers,
                        buffered.end_ns,
                        owned.classification_window_sec,
                    );
                let mut fallback_render_coverage = channel_coverage_ending_at(
                    buffers,
                    buffered.end_ns,
                    owned.classification_window_sec,
                );
                let layout = &owned.sensor_layout;
                let mut fallback_render_windows = fallback_render_windows;
                let mut listenable_fallback_render_windows = listenable_fallback_render_windows;
                layout.clear_solve_excluded_channels(&mut fallback_render_windows);
                layout.clear_solve_excluded_channels(&mut listenable_fallback_render_windows);
                layout.clear_solve_excluded_channels(&mut fallback_render_coverage);
                let fallback_render_channels = if fallback_render_windows
                    .iter()
                    .any(|window| !window.is_empty())
                {
                    fallback_render_windows.clone()
                } else {
                    owned.decoded.channels.clone()
                };
                let listenable_fallback_render_channels = if listenable_fallback_render_windows
                    .iter()
                    .any(|window| !window.is_empty())
                {
                    listenable_fallback_render_windows.clone()
                } else {
                    fallback_render_channels.clone()
                };
                let (classifier_render_start_ns, classifier_render_end_ns) =
                    classifier_render_bounds_from_windows(
                        buffered.end_ns,
                        &fallback_render_channels,
                        owned.sr,
                    );
                let node_clock_assessments = self
                    .node_clock_quality
                    .snapshot_for_layout(&owned.sensor_layout);
                let active_channels = eligible_coverage_channels(
                    &fallback_render_coverage,
                    self.config.min_coverage_ratio,
                );
                let pair_admission = SolvePairAdmission::compute(
                    &owned.sensor_layout,
                    &active_channels,
                    &node_clock_assessments,
                    &self.config.localization_solve,
                );
                return Some(ComputePayload {
                    persist_results_to_disk: source_manifest_was_persisted(&owned.manifest),
                    manifest: owned.manifest,
                    stream_key: owned.buffer_key,
                    channel_states: buffered.channel_states,
                    active_channels,
                    classification_windows: (0..owned.buffer_channel_count)
                        .map(|_| Vec::new())
                        .collect(),
                    listenable_classification_windows: (0..owned.buffer_channel_count)
                        .map(|_| Vec::new())
                        .collect(),
                    classification_coverage: fallback_render_coverage,
                    classifier_render_start_ns,
                    classifier_render_end_ns,
                    localization_window_center_time_ns: buffered.localization_center_time_ns,
                    localization_window_seconds: self.config.window_seconds,
                    node_noise_floor_rms: self
                        .localization_trigger
                        .node_noise_floor_snapshot(&owned.sensor_layout),
                    sensor_layout: owned.sensor_layout,
                    node_clock_assessments,
                    solve_id: new_solve_id(),
                    attempt_kind: SolveAttemptKind::NotAttempted,
                    detector_family: DetectorFamily::Broadband,
                    classifier_clip_kind: ClassifierClipKind::Survey,
                    onset_cluster_window: None,
                    pair_admission,
                    source_ids: owned.source_ids,
                    sr: owned.sr,
                    now_ns: owned.now_ns,
                    effective_sound_speed_mps: owned.effective_sound_speed_mps,
                    reported_temperature_c: owned.decoded.temperature_c,
                    reported_humidity_fraction: owned.decoded.humidity_fraction,
                    reported_environment_source: owned.decoded.environment_source,
                    run_srp: false,
                    run_classifier_render: true,
                    skip_localization_result: true,
                    omni_fallback_reason: Some("localization_coverage_unavailable".to_string()),
                    shared_event_solve: None,
                    omni_channels_override: Some(fallback_render_channels),
                    listenable_omni_channels_override: Some(listenable_fallback_render_channels),
                    manifest_store: self.manifest_store.clone(),
                    derived_cache: self.derived_cache.clone(),
                    state: self.state.clone(),
                    classification_tx: self.classification_tx.clone(),
                    dsp_event_publisher: self.dsp_event_publisher.clone(),
                    config: self.config.clone(),
                    consumed_since_prune: self.consumed_manifests_since_prune.clone(),
                    diagnostics: self.diagnostics.clone(),
                });
            }
        }

        let mut active_channels = eligible_localization_channels(
            &buffered.channel_states,
            self.config.min_coverage_ratio,
        );
        let windows: Vec<Vec<f32>> = buffered
            .channel_states
            .iter()
            .map(|state| state.window.clone())
            .collect();
        let mut timing_gates = self.resolve_buffered_manifest_timing_gates(
            &gate_key,
            layout_can_solve,
            buffered.audio_end_ns,
            pending_backlog_depth,
            LocalizationTriggerEvidence {
                windows: &windows,
                frame: TriggerFrame {
                    audio_end_ns: buffered.audio_end_ns,
                    end_time_ns: buffered.end_ns,
                    buffered_center_time_ns: buffered.localization_center_time_ns,
                    node_frame,
                },
                layout: &owned.sensor_layout,
                sound_speed_mps: owned.effective_sound_speed_mps,
            },
        );
        if timing_gates.event_trigger.is_none() {
            self.start_parked_events_at_first_arrival(&owned, node_frame, buffered.end_ns);
        }
        // Taken before a coverage deferral clears `run_srp`: the parked
        // template solves for this same trigger.
        let trigger_attempt_kind = timing_gates.solve_attempt_kind();
        // A sustained call solves over its open..close span (plan 2C); every
        // other trigger's family sets the window length and where it sits
        // around the onset (plan 2A; impulse: a tight onset-centred window).
        let sustained_narrowband_window =
            if timing_gates.event_trigger == Some(LocalizationTriggerSource::SustainedNarrowband) {
                self.take_sustained_narrowband_solve_window(
                    &gate_key,
                    &owned.sensor_layout,
                    owned.effective_sound_speed_mps,
                )
            } else {
                None
            };
        let mut buffered = buffered;
        let (event_timing, localization_window_seconds) =
            if let Some(sustained_window) = sustained_narrowband_window {
                active_channels = self.recenter_sustained_narrowband_window(
                    &owned,
                    &mut buffered,
                    sustained_window,
                )?;
                let mut event_timing = derived_event_timing(
                    &owned.sensor_layout,
                    &self.config,
                    owned.effective_sound_speed_mps,
                );
                // The window already holds the call plus the cross-node padding.
                event_timing.event_span_seconds = sustained_window.window_seconds;
                (event_timing, sustained_window.window_seconds)
            } else {
                let event_frame = timing_gates.event_frame;
                let event_window = family_event_solve_window_placement(
                    timing_gates.event_trigger,
                    event_frame.node_frame,
                    event_frame.end_time_ns,
                    event_frame.buffered_center_time_ns,
                    &self.config,
                    self.deferred_localizations.is_enabled(),
                );
                if event_window.center_time_ns != buffered.localization_center_time_ns
                    || event_window.window_seconds != self.config.window_seconds
                {
                    // A solve not parked below reads the onset window now.
                    active_channels =
                        self.place_localization_window(&owned, &mut buffered, event_window)?;
                }
                (
                    derived_event_timing_for_node_local_window(
                        &owned.sensor_layout,
                        &self.config,
                        owned.effective_sound_speed_mps,
                        event_window.window_seconds,
                    ),
                    event_window.window_seconds,
                )
            };
        let coverage_deferral_span = self.coverage_deferral_span(
            &owned.buffer_key,
            buffered.localization_center_time_ns,
            event_timing,
            timing_gates.on_localization_cadence,
            // A three-point-node solve is not parked: the released template
            // (`deferred_localization.rs`) re-derives `run_srp` from SRP's minimum.
            solve_eligible_sensor_count,
        );
        let mut deferred_classifier_render = None;
        if coverage_deferral_span.is_some() {
            // The cadence-triggered solve and any classifier render due on this
            // frame move to the deferred payload, so the trigger publishes one
            // localization_result (carrying the render handle). This frame
            // still emits its heartbeat.
            deferred_classifier_render =
                timing_gates
                    .run_classifier_render
                    .then_some(DeferredClassifierRender {
                        end_ns: buffered.end_ns,
                        window_seconds: owned.classification_window_sec,
                    });
            timing_gates.run_srp = false;
            timing_gates.run_classifier_render = false;
        }

        if !timing_gates.on_heartbeat_cadence && !timing_gates.run_classifier_render {
            // Parity with Python's localization "no_window" silent-drop reason:
            // when every per-channel window is empty AND no cadence wants a
            // result, the frame is dropped invisibly. The Python pipeline now
            // counts the corresponding state via
            // `localization_drops_by_reason["no_window"]`; bump the equivalent
            // here so a Rust-backed deployment exposes the same signal via
            // /api/v1/dsp/status.total_window_underrun_drops. Heartbeat /
            // classifier-render dispatches are intentional emissions and not
            // counted as a drop.
            let all_windows_empty = windows.iter().all(|window| window.is_empty());
            if all_windows_empty {
                self.note_window_underrun_drop().await;
            }
            self.defer_source_manifest_consumption(&owned.manifest);
            return None;
        }

        let (
            mut classification_windows,
            mut listenable_classification_windows,
            mut classification_coverage,
        ) = if timing_gates.run_classifier_render {
            let Some(buffers) = self.buffers.get(&owned.buffer_key) else {
                error!(stream_key = %owned.stream_key, buffer_key = %owned.buffer_key, "stream buffers missing after append in classifier render path — skipping");
                return None;
            };
            (
                channel_windows_ending_at(
                    buffers,
                    buffered.end_ns,
                    owned.classification_window_sec,
                ),
                channel_windows_ending_at_with_gap_concealment(
                    buffers,
                    buffered.end_ns,
                    owned.classification_window_sec,
                ),
                channel_coverage_ending_at(
                    buffers,
                    buffered.end_ns,
                    owned.classification_window_sec,
                ),
            )
        } else {
            (
                buffered.channel_states.iter().map(|_| Vec::new()).collect(),
                buffered.channel_states.iter().map(|_| Vec::new()).collect(),
                buffered.channel_states.iter().map(|_| None).collect(),
            )
        };
        let layout = &owned.sensor_layout;
        layout.clear_solve_excluded_channels(&mut classification_windows);
        layout.clear_solve_excluded_channels(&mut listenable_classification_windows);
        layout.clear_solve_excluded_channels(&mut classification_coverage);
        // Past the last early return: the triggered solve now either leaves
        // with this payload or parks for the coverage wait, so it counts.
        if let Some(trigger) = timing_gates.event_trigger {
            record_detection_funnel(self.diagnostics.as_ref(), |funnel| {
                funnel.record_trigger_opened(trigger.attempt_kind())
            });
            // Each family's cooldown/cadence lives under its own gate key
            // (`broadband`: the plain gate key, as before).
            self.commit_localization_trigger(
                &detector_family_gate_key(&gate_key, trigger.detector_family()),
                timing_gates.event_frame.audio_end_ns,
                &owned.sensor_layout.reporting_node_id,
            );
            if trigger == LocalizationTriggerSource::ContinuousSourceCadence {
                // Plan 2D (exact cadence): a cadence solve also holds the
                // broadband event trigger off for its cooldown, so the next
                // fix of an open period is the cadence's, not a broadband
                // re-trigger. Trade-off: only the first event fix of an open
                // period can start a track (cadence fixes never do).
                self.commit_localization_trigger(
                    &gate_key,
                    buffered.audio_end_ns,
                    &owned.sensor_layout.reporting_node_id,
                );
            }
            if self.config.onset_clustering.enabled {
                self.register_onset_cluster_trigger(
                    &gate_key,
                    &owned,
                    buffered.localization_center_time_ns,
                    trigger,
                );
            }
        }
        let node_noise_floor_rms = self
            .localization_trigger
            .node_noise_floor_snapshot(&owned.sensor_layout);
        let (classifier_render_start_ns, classifier_render_end_ns) =
            if timing_gates.run_classifier_render {
                classifier_render_bounds_from_windows(
                    buffered.end_ns,
                    &classification_windows,
                    owned.sr,
                )
            } else {
                (None, None)
            };

        // Snapshot at trigger: a deferred copy of this payload keeps it.
        let node_clock_assessments = self
            .node_clock_quality
            .snapshot_for_layout(&owned.sensor_layout);
        let mut pair_admission = SolvePairAdmission::compute(
            &owned.sensor_layout,
            &active_channels,
            &node_clock_assessments,
            &self.config.localization_solve,
        );
        // The windows placed by the broadband, onset-event and sustained
        // narrowband paths (`buffered.channel_states`) all solve here.
        pair_admission.exclude_low_joint_coverage_pairs(
            &owned.sensor_layout,
            &buffered.channel_states,
            &self.config.localization_solve,
            owned.sr,
        );
        let payload = ComputePayload {
            persist_results_to_disk: source_manifest_was_persisted(&owned.manifest),
            manifest: owned.manifest,
            stream_key: owned.buffer_key,
            channel_states: buffered.channel_states,
            active_channels,
            classification_windows,
            listenable_classification_windows,
            classification_coverage,
            classifier_render_start_ns,
            classifier_render_end_ns,
            localization_window_center_time_ns: buffered.localization_center_time_ns,
            localization_window_seconds,
            node_noise_floor_rms,
            sensor_layout: owned.sensor_layout,
            node_clock_assessments,
            solve_id: new_solve_id(),
            attempt_kind: if timing_gates.run_srp {
                trigger_attempt_kind
            } else {
                SolveAttemptKind::NotAttempted
            },
            detector_family: timing_gates.solve_detector_family(),
            classifier_clip_kind: ClassifierClipKind::Survey,
            onset_cluster_window: None,
            pair_admission,
            source_ids: owned.source_ids,
            sr: owned.sr,
            now_ns: owned.now_ns,
            effective_sound_speed_mps: owned.effective_sound_speed_mps,
            reported_temperature_c: owned.decoded.temperature_c,
            reported_humidity_fraction: owned.decoded.humidity_fraction,
            reported_environment_source: owned.decoded.environment_source,
            run_srp: timing_gates.run_srp,
            run_classifier_render: timing_gates.run_classifier_render,
            skip_localization_result: false,
            // Fewer usable sensors than SRP needs (a point node, or the only
            // node at its rate in a mixed-rate cluster): omni render. Three
            // point nodes stay omni too (nodes metres to km apart are no
            // beamforming array); their height-constrained solve rides along.
            omni_fallback_reason: (solve_eligible_sensor_count < MIN_SRP_CHANNEL_COUNT)
                .then(|| "single_point_node".to_string()),
            shared_event_solve: None,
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
        };
        if let (Some(span), Some(buffers)) = (
            coverage_deferral_span,
            self.buffers.get(&payload.stream_key),
        ) {
            let mut template = localization_only_template(&payload, trigger_attempt_kind);
            // Released, the parked solve re-reads `span` (the event span).
            template.localization_window_seconds = span.window_seconds;
            self.deferred_localizations.defer(
                &payload.stream_key,
                buffers,
                span,
                template,
                deferred_classifier_render,
                onset_aligned_trigger_time_ns(timing_gates.event_trigger, timing_gates.event_frame),
                &self.node_clock_quality,
            );
        }
        Some(payload)
    }

    /// Time-only cadence check for node liveness heartbeats.
    /// Never blocked by the RMS energy gate or trigger cooldown.
    pub(super) fn should_emit_heartbeat(&mut self, stream_key: &str, audio_ns: u128) -> bool {
        let cadence_ns = (self.config.localization_cadence_ms as u128) * 1_000_000;
        if cadence_ns == 0 {
            return true;
        }
        match self.last_heartbeat_ns_by_stream.get(stream_key).copied() {
            Some(last_ns) if audio_ns.saturating_sub(last_ns) < cadence_ns => false,
            _ => {
                self.last_heartbeat_ns_by_stream
                    .insert(stream_key.to_string(), audio_ns);
                true
            }
        }
    }

    pub(super) fn should_publish_classifier_render(
        &mut self,
        stream_key: &str,
        audio_ns: u128,
        pending_backlog_depth: usize,
    ) -> bool {
        let min_interval_ns = classifier_render_min_interval_ns(
            self.config.classifier_render_min_interval_seconds,
            pending_backlog_depth,
        );
        if min_interval_ns == 0 {
            return true;
        }
        match self
            .last_classifier_render_ns_by_stream
            .get(stream_key)
            .copied()
        {
            Some(last_ns) if audio_ns.saturating_sub(last_ns) < min_interval_ns => false,
            _ => {
                self.last_classifier_render_ns_by_stream
                    .insert(stream_key.to_string(), audio_ns);
                true
            }
        }
    }
}
