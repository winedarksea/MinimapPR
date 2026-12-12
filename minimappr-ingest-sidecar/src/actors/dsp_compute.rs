use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use serde_json::{Map, Value};
use tracing::warn;

use minimappr_core::height_constrained::localization::HEIGHT_CONSTRAINED_ALGORITHM;

use crate::{
    dsp_detection_funnel_counters::record_detection_funnel,
    dsp_sensor_polarity_monitor::pair_polarity_checks,
    dsp_render_output::{
        compute_render_bytes, write_render_to_cache, RenderComputeRequest, RenderMeta,
    },
    dsp_worker::{
        consume_manifest_standalone, dispatch_classification_result_standalone,
        render_coverage_json, ComputePayload, DspWorkerState,
        PairTdoa,
    },
    localization_solve_provenance::{localization_manifest_payload, localization_result_manifest},
    manifests::DspManifest,
    srp_phat::{SrpPhatEvaluation, SrpPhatLocalization},
};

use super::dsp_compute_onset_clusters::{
    compute_onset_cluster_window, publish_onset_cluster_manifests, OnsetClusterComputeOutput,
};

/// Results kept in `DspWorkerState::recent_results` without an SSE publisher.
const RECENT_RESULTS_MAX_LEN: usize = 50;

#[path = "dsp_compute_srp_solve.rs"]
mod dsp_compute_srp_solve;
#[cfg(test)]
pub(crate) use dsp_compute_srp_solve::COMPUTED_SRP_SOLVE_IDS;
use dsp_compute_srp_solve::{max_window_rms, solve_srp_phat};
#[path = "dsp_compute_height_constrained.rs"]
mod dsp_compute_height_constrained;
use dsp_compute_height_constrained::{payload_admits_three_point_nodes, resolve_three_point_node_solve};

/// Intermediate result passed from the sync CPU math phase to the async I/O phase.
pub(crate) enum ComputeMathResult {
    /// The SRP solve and/or classifier render of a manifest.
    Srp(SrpComputeMathResult),
    /// An onset analysis window: one localization_result per cluster.
    OnsetClusters {
        payload: ComputePayload,
        output: OnsetClusterComputeOutput,
    },
}

pub(crate) struct SrpComputeMathResult {
    pub(crate) payload: ComputePayload,
    pub(crate) localization: SrpPhatLocalization,
    pub(crate) pair_tdoas: Vec<PairTdoa>,
    /// Canonical render PCM bytes used for BirdNET classification.
    pub(crate) pcm_bytes: Option<Vec<u8>>,
    /// Listener-facing render bytes that may conceal missing spans on copied windows.
    pub(crate) listenable_pcm_bytes: Option<Vec<u8>>,
    pub(crate) render_meta: Option<RenderMeta>,
    /// Coverage JSON for the classifier_render manifest.
    pub(crate) render_coverage_json: Option<serde_json::Value>,
    /// Coverage JSON for the localization_result manifest.
    pub(crate) localization_coverage_json: Option<serde_json::Value>,
    /// The three-point-node outcome record (`dsp_compute_height_constrained`).
    pub(crate) height_constraint: Option<serde_json::Value>,
}

/// CPU-only math phase. Runs on a Rayon thread — no I/O, no .await.
///
/// Performs SRP-PHAT and PCM rendering synchronously. All I/O is deferred to
/// `run_io`, which is spawned onto the Tokio runtime after this returns.
pub fn run_math(payload: ComputePayload) -> ComputeMathResult {
    if let Some(output) = compute_onset_cluster_window(&payload) {
        return ComputeMathResult::OnsetClusters { payload, output };
    }
    ComputeMathResult::Srp(run_srp_math(payload))
}

fn run_srp_math(payload: ComputePayload) -> SrpComputeMathResult {
    let solves = payload.run_srp
        && (payload.channel_states.len() >= 4 || payload_admits_three_point_nodes(&payload));
    let localization_evaluation = if solves {
        // A covering render repeats its event's solve on the same inputs, so
        // the evaluation is computed once per solve (`dsp_covered_event_solve`).
        match payload.shared_event_solve.as_deref() {
            Some(shared_evaluation) => shared_evaluation
                .get_or_init(|| solve_srp_phat(&payload))
                .clone(),
            None => solve_srp_phat(&payload),
        }
    } else {
        let skipped_reason = if payload.run_srp {
            // run_srp was true but channel count was insufficient — shouldn't happen
            // after the ingest_one guard, but kept as a safety net.
            "insufficient_channels"
        } else {
            "localization_cadence_skipped"
        };
        SrpPhatEvaluation {
            localization: SrpPhatLocalization {
                attempted_algorithm: skipped_reason.to_string(),
                resolved_algorithm: skipped_reason.to_string(),
                steering_direction: [0.0, 0.0, 0.0],
                position_m: None,
                position_covariance_m2: None,
                range_observability: None,
                range_projection_mode: None,
                confidence: 0.0,
                residual_rms_seconds: f32::INFINITY,
                sound_speed_mps: payload.effective_sound_speed_mps,
                dominant_frequency_hz: None,
            },
            pair_tdoas: vec![],
        }
    };

    let (localization_evaluation, height_constraint) =
        resolve_three_point_node_solve(&payload, localization_evaluation);
    let pair_tdoas = localization_evaluation.pair_tdoas;
    let localization = localization_evaluation.localization;
    // Same attempt definition as `total_localization_attempts`: a repeated
    // event solve (event/continuous clip) is not a second attempt.
    if payload.run_srp && !payload.repeats_published_event_solve() {
        record_detection_funnel(payload.diagnostics.as_ref(), |funnel| {
            funnel.record_solve_outcome(
                &localization.resolved_algorithm,
                localization.confidence,
                payload.config.min_localization_confidence,
            );
            funnel.record_cross_node_pairs_untrusted_clock_excluded(
                payload.pair_admission.cross_node_clock_untrusted_pair_count(),
            );
        });
        record_sensor_polarity_checks(&payload, &pair_tdoas);
    }

    let fallback_reason = if let Some(ref reason) = payload.omni_fallback_reason {
        Some(reason.clone())
    } else if localization.resolved_algorithm != "srp_phat" {
        Some(localization.resolved_algorithm.clone())
    } else if localization.confidence < payload.config.min_localization_confidence {
        Some("low_localization_confidence".to_string())
    } else {
        None
    };

    let (pcm_bytes, listenable_pcm_bytes, render_meta, render_cov) =
        if payload.run_classifier_render {
            let admitted_classification_windows =
                pair_admitted_render_windows(&payload, &payload.classification_windows);
            let admitted_listenable_classification_windows =
                pair_admitted_render_windows(&payload, &payload.listenable_classification_windows);
            let render_channels: &[Vec<f32>] = payload
                .omni_channels_override
                .as_deref()
                .unwrap_or(admitted_classification_windows.as_ref());
            let listenable_render_channels: &[Vec<f32>] = payload
                .listenable_omni_channels_override
                .as_deref()
                .unwrap_or(admitted_listenable_classification_windows.as_ref());

            let cov = render_coverage_json(
                &payload.classification_coverage,
                &payload.active_channels,
                payload.config.min_coverage_ratio,
                "classification_trailing",
            );

            let (bytes, meta) = compute_render_bytes(RenderComputeRequest {
                config: &payload.config,
                sound_speed_mps: payload.effective_sound_speed_mps,
                channels: render_channels,
                mic_positions_m: payload.sensor_layout.positions_m.as_slice(),
                sample_rate_hz: payload.sr,
                localization: Some(&localization),
                fallback_reason: fallback_reason.clone(),
                render_start_ns: payload.classifier_render_start_ns,
                render_end_ns: payload.classifier_render_end_ns,
            });
            let meta = meta.with_classifier_clip(payload.classifier_render_clip());
            // Concealment only changes windows with missing spans; with none,
            // the listenable render is the canonical one, so it is not redone.
            let listenable_bytes =
                if windows_bit_identical(listenable_render_channels, render_channels) {
                    bytes.clone()
                } else {
                    compute_render_bytes(RenderComputeRequest {
                        config: &payload.config,
                        sound_speed_mps: payload.effective_sound_speed_mps,
                        channels: listenable_render_channels,
                        mic_positions_m: payload.sensor_layout.positions_m.as_slice(),
                        sample_rate_hz: payload.sr,
                        localization: Some(&localization),
                        fallback_reason: fallback_reason.clone(),
                        render_start_ns: payload.classifier_render_start_ns,
                        render_end_ns: payload.classifier_render_end_ns,
                    })
                    .0
                };
            (Some(bytes), Some(listenable_bytes), Some(meta), cov)
        } else {
            (None, None, None, None)
        };

    let localization_coverage_json = serde_json::to_value(serde_json::json!({
        "per_channel": payload.channel_states
            .iter()
            .map(|state| state.coverage.clone())
            .collect::<Vec<_>>(),
        "active_channels": payload.active_channels,
        "threshold": payload.config.min_coverage_ratio,
    }))
    .ok();

    SrpComputeMathResult {
        payload,
        localization,
        pair_tdoas,
        pcm_bytes,
        listenable_pcm_bytes,
        render_meta,
        render_coverage_json: render_cov,
        localization_coverage_json,
        height_constraint,
    }
}

/// Feeds the solve's positive-lobe (intra-array) pairs to the inverted-mic
/// check. Pair channels index the solve's buffer, as `sensor_layout.sensors` does.
fn record_sensor_polarity_checks(payload: &ComputePayload, pair_tdoas: &[PairTdoa]) {
    let Some(diagnostics) = payload.diagnostics.as_ref() else {
        return;
    };
    let sensor_ids: Vec<&str> = payload
        .sensor_layout
        .sensors
        .iter()
        .map(|sensor| sensor.sensor_id.as_str())
        .collect();
    diagnostics
        .sensor_polarity()
        .record(&pair_polarity_checks(pair_tdoas, &sensor_ids));
}

/// Async I/O phase: build manifests, broadcast via SSE, forward to ClassificationWorker.
/// No disk writes for memory-path (channel-delivered) manifests.
pub async fn run_io(result: ComputeMathResult) {
    match result {
        ComputeMathResult::Srp(srp_result) => run_srp_io(srp_result).await,
        ComputeMathResult::OnsetClusters { payload, output } => {
            publish_onset_cluster_manifests(&payload, output).await
        }
    }
}

async fn run_srp_io(result: SrpComputeMathResult) {
    let SrpComputeMathResult {
        mut payload,
        localization,
        pair_tdoas,
        pcm_bytes,
        listenable_pcm_bytes,
        render_meta,
        render_coverage_json,
        localization_coverage_json,
        height_constraint,
    } = result;

    // INVARIANT: runtime telemetry must be enriched onto node_context BEFORE
    // build_render_result / write_render_to_cache clones payload.manifest's
    // node_context into the classifier_render manifest. Reordering this drops
    // telemetry from downstream manifests (historical node-offline bug in
    // memory-only mode — see project notes on dsp_render_output.rs).
    enrich_node_context_with_runtime_telemetry(&mut payload);

    // Build the classifier_render manifest and keep PCM bytes in memory.
    let mut render_result = if let (Some(bytes), Some(meta)) = (pcm_bytes, render_meta) {
        Some(
            write_render_to_cache(
                &payload.derived_cache,
                &payload.manifest,
                &payload.stream_key,
                bytes,
                meta,
                render_coverage_json.clone(),
                payload.source_ids.clone(),
                payload.now_ns,
                payload.sr,
            )
            .await,
        )
    } else {
        None
    };

    if let Some(ref r) = render_result {
        if r.failure_count > 0 {
            let mut st = payload.state.write().await;
            st.total_failures += r.failure_count;
        }
    }

    // Received level (dBFS) of the loudest (reference) channel, for the Python
    // amplitude/SNR range prior (Phase 1c). Per-node gain calibration is applied
    // downstream; here we report the raw full-scale level.
    let received_level_dbfs = max_window_rms(&payload.channel_states)
        .map(|rms| 20.0 * (rms.max(1.0e-9)).log10())
        .map(|db| db as f32);
    let mut localization_payload =
        localization_manifest_payload(&payload, &localization, &pair_tdoas, received_level_dbfs);
    localization_payload.height_constraint = height_constraint;

    let has_classifier_render = render_result
        .as_ref()
        .and_then(|r| r.pending_manifest.as_ref())
        .and_then(|m| m.classifier_render.as_ref())
        .is_some();

    // Base64-encode PCM bytes for inline SSE delivery (no disk file).
    let raw_render_b64: Option<String> = render_result
        .as_ref()
        .and_then(|r| listenable_pcm_bytes.as_ref().or(r.pcm_bytes.as_ref()))
        .map(|bytes| BASE64.encode(bytes));

    // derived_handle from the render result, propagated to localization_result so Python
    // can identify the render (Bug A fix — without this Python drops the event).
    let render_derived_handle = render_result
        .as_ref()
        .and_then(|r| r.pending_manifest.as_ref())
        .and_then(|m| m.derived_handle.clone());

    // Attach localization to classifier_render manifests so the standalone
    // classifier_render event remains self-contained when localization_result does
    // not embed classifier payloads.
    if let Some(ref mut r) = render_result {
        if let Some(ref mut pending) = r.pending_manifest {
            pending.localization = Some(localization_payload.clone());
        }
    }

    // Dispatch PCM bytes to ClassificationWorker (via flume channel, no disk).
    let render_pending = if let Some(r) = render_result {
        dispatch_classification_result_standalone(
            r,
            &payload.classification_tx,
            &payload.state,
            raw_render_b64.clone(),
            payload.diagnostics.as_ref(),
        )
        .await
    } else {
        None
    };

    // Memory-path manifests (seg-mem-*) are delivered exclusively via SSE.
    // Only persist to disk for disk-backed ingest paths.
    // The payload's own flag, not the manifest marker: templates (deferred
    // solves, clips) carry the memory-path marker whatever the ingest path.
    let arrived_via_channel = !payload.persist_results_to_disk;

    let published = if !payload.skip_localization_result {
        let m = localization_result_manifest(
            &payload,
            localization_payload,
            // Carry derived_handle from the render so Python's
            // load_localized_render_manifest_bundle can find the render metadata.
            render_derived_handle,
            render_coverage_json.or(localization_coverage_json),
        );
        if !arrived_via_channel {
            // Disk-backed ingest: persist manifest (without bulky base64 data).
            let mut disk_m = m.clone();
            disk_m.raw_render_bytes = None;
            if let Err(err) = payload.manifest_store.publish(disk_m).await {
                warn!(
                    manifest_id = %payload.manifest.manifest_id,
                    error = %err,
                    "DSP worker failed to publish localization manifest"
                );
            }
        }
        Some(m)
    } else {
        None
    };

    consume_manifest_standalone(
        &payload.manifest,
        &payload.manifest_store,
        &payload.consumed_since_prune,
        payload.config.consumed_manifest_prune_interval.max(1),
        payload.config.consumed_manifest_retention_max_files,
    )
    .await;

    {
        let mut st = payload.state.write().await;
        st.last_processed_ns = Some(payload.now_ns);
        let real_localization = localization.resolved_algorithm == "srp_phat"
            || localization
                .resolved_algorithm
                .starts_with("srp_phat_degraded")
            || localization.attempted_algorithm == HEIGHT_CONSTRAINED_ALGORITHM;
        if real_localization && !payload.repeats_published_event_solve() {
            st.total_tdoa_results += 1;
        }
        if let Some(ref m) = published {
            if m.localization.is_some() && real_localization {
                st.total_localization_results += 1;
            }
        }
        if has_classifier_render {
            st.total_classifier_renders += 1;
        }
    }

    if let Some(ref publisher) = payload.dsp_event_publisher {
        if let Some(ref pending) = render_pending {
            let _ = publisher.publish(pending.clone()).await;
            if let Some(ref m) = published {
                let _ = publisher.publish(m.clone()).await;
            }
        } else if let Some(ref m) = published {
            let _ = publisher.publish(m.clone()).await;
        }
    } else {
        let mut st = payload.state.write().await;
        if let Some(pending) = render_pending {
            push_recent_result(&mut st, pending);
        }
        if let Some(m) = published {
            push_recent_result(&mut st, m);
        }
    }
}

/// Without an SSE publisher, results land in a bounded ring for the API.
pub(crate) fn push_recent_result(state: &mut DspWorkerState, manifest: DspManifest) {
    state.recent_results.push(manifest);
    if state.recent_results.len() > RECENT_RESULTS_MAX_LEN {
        state.recent_results.remove(0);
    }
}

/// Bitwise, so a NaN or a signed zero never lets two different inputs pass.
fn windows_bit_identical(left: &[Vec<f32>], right: &[Vec<f32>]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left_window, right_window)| {
            left_window.len() == right_window.len()
                && left_window
                    .iter()
                    .zip(right_window)
                    .all(|(left_sample, right_sample)| {
                        left_sample.to_bits() == right_sample.to_bits()
                    })
        })
}

/// The trailing classification windows with every channel the pair admission
/// keeps out of a beamformed render emptied (the render drops empty channels).
/// Override channels (omni fallbacks) are node-local or unaligned mixes and
/// pass through untouched.
fn pair_admitted_render_windows<'a>(
    payload: &ComputePayload,
    windows: &'a [Vec<f32>],
) -> std::borrow::Cow<'a, [Vec<f32>]> {
    let render_excluded = payload
        .pair_admission
        .render_excluded_sensor_indices(&payload.sensor_layout);
    if render_excluded.is_empty() {
        return std::borrow::Cow::Borrowed(windows);
    }
    let mut admitted = windows.to_vec();
    for sensor_index in render_excluded {
        if let Some(window) = admitted.get_mut(sensor_index) {
            window.clear();
        }
    }
    std::borrow::Cow::Owned(admitted)
}

fn enrich_node_context_with_runtime_telemetry(payload: &mut ComputePayload) {
    let Some(node_context) = payload.manifest.node_context.as_mut() else {
        return;
    };
    let Some(node_context_map) = node_context.as_object_mut() else {
        return;
    };

    let mut audio_debug = Map::new();
    audio_debug.insert(
        "sample_rate_hz".to_string(),
        Value::from(u64::from(payload.sr)),
    );
    audio_debug.insert(
        "active_sensor_count".to_string(),
        Value::from(payload.active_channels.len() as u64),
    );
    if let Some(rms) = max_window_rms(&payload.channel_states) {
        audio_debug.insert("rms".to_string(), Value::from(rms));
    }
    node_context_map.insert("audio_debug".to_string(), Value::Object(audio_debug));

    if payload.reported_temperature_c.is_none() && payload.reported_humidity_fraction.is_none() {
        return;
    }

    let mut environment = Map::new();
    if let Some(temperature_c) = payload.reported_temperature_c {
        environment.insert("temperature_c".to_string(), Value::from(temperature_c));
    }
    if let Some(humidity_fraction) = payload.reported_humidity_fraction {
        environment.insert(
            "humidity_fraction".to_string(),
            Value::from(humidity_fraction),
        );
    }
    if let Some(source) = payload.reported_environment_source.as_ref() {
        environment.insert("source".to_string(), Value::from(source.clone()));
    } else {
        environment.insert("source".to_string(), Value::from("embedded_audio_frame"));
    }
    node_context_map.insert("environment".to_string(), Value::Object(environment));
}

/// Entry point dispatched onto the Rayon pool from `process_pending`.
pub fn run_compute(payload: ComputePayload, handle: tokio::runtime::Handle) {
    let diagnostics = payload.diagnostics.clone();
    let result = {
        // Timer records elapsed compute time on drop regardless of which
        // branch `run_math` returns through — mirrors the Python
        // `localization_stage_total_time_ms` measurement window (pure
        // compute, excluding ingest queue wait and result persistence I/O).
        let _timer = diagnostics
            .as_deref()
            .map(crate::diagnostics::ScopedProcessingTimer::start);
        run_math(payload)
    };
    handle.spawn(run_io(result));
}
