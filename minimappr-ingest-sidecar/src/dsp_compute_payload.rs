//! The ingest -> compute hand-off: everything `actors/dsp_compute` needs to
//! solve, render and publish one manifest.

use super::*;
pub(crate) use minimappr_core::detector_families::{ClassifierClipKind, DetectorFamily};
pub(crate) use minimappr_core::localization_sensor_entry::SolveAttemptKind;

/// A new `solve_provenance.solve_id`.
pub(crate) fn new_solve_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

/// Default = no coverage and an empty window (a channel left out of the solve).
#[derive(Clone, Debug, Default)]
pub(crate) struct LocalizationChannelState {
    pub(crate) coverage: Option<AudioCoverageStats>,
    /// Per sample of `window`: received audio (true) or zero fill (false);
    /// empty when the buffer holds no window there. Feeds the joint-coverage
    /// pair rule and pair weights (`SolvePairAdmission`).
    pub(crate) coverage_mask: Vec<bool>,
    pub(crate) window: Vec<f32>,
}

/// Carries a pre-built classifier_render manifest + raw PCM bytes to the
/// ClassificationWorker. The worker keeps the PCM in memory and hands the
/// annotated manifest back to the shared DSP event publisher (no disk persist).
pub struct ClassificationRequest {
    pub pcm_bytes: Vec<u8>,
    pub sample_rate_hz: u32,
    pub pending_manifest: DspManifest,
    pub raw_render_bytes: Option<String>,
    /// Protocol v2 request options (event clips); `None` = a v1 request.
    pub helper_options: Option<crate::classifier_helper_protocol::ClassifierHelperRequestOptions>,
}

/// All owned data needed to run the compute phase (SRP-PHAT + render + publish)
/// for a single manifest after the ingest (buffer-append) phase completes.
pub(crate) struct ComputePayload {
    /// The source manifest came from disk (disk-backed ingest), so result
    /// manifests are persisted too. Kept apart from `manifest.raw_payload`,
    /// which templates (deferred localizations, onset windows, clips) set to
    /// the memory-path marker so only the original payload consumes the source.
    pub(crate) persist_results_to_disk: bool,
    pub(crate) manifest: DspManifest,
    pub(crate) stream_key: String,
    pub(crate) channel_states: Vec<LocalizationChannelState>,
    pub(crate) active_channels: Vec<usize>,
    pub(crate) classification_windows: Vec<Vec<f32>>,
    pub(crate) listenable_classification_windows: Vec<Vec<f32>>,
    pub(crate) classification_coverage: Vec<Option<AudioCoverageStats>>,
    pub(crate) classifier_render_start_ns: Option<u128>,
    pub(crate) classifier_render_end_ns: Option<u128>,
    /// Packet-derived centre of the solve window: the stored observation time.
    pub(crate) localization_window_center_time_ns: i128,
    /// Length of the solve window (the event span: node-local window, or wider
    /// so a cross-node layout holds the whole TDOA range).
    pub(crate) localization_window_seconds: f64,
    /// Tracked noise-floor RMS of each layout node at trigger; the solver's
    /// reference floor is stated relative to it (`dsp_solver_reference_floor`).
    pub(crate) node_noise_floor_rms: Arc<std::collections::BTreeMap<String, f32>>,
    /// Ordered sensors + positions snapshot taken at ingest; index = buffer channel.
    pub(crate) sensor_layout: Arc<SolveSensorLayout>,
    /// `solve_provenance.solve_id`. Fresh per payload, except a render that
    /// covers an earlier event-triggered solve, which repeats that solve's id.
    pub(crate) solve_id: String,
    /// Why this payload solves (or `not_attempted`).
    pub(crate) attempt_kind: SolveAttemptKind,
    /// The detector family whose trigger opened the solve; `broadband` for
    /// the original gates and every non-event payload
    /// (`solve_provenance.detector_family`).
    pub(crate) detector_family: DetectorFamily,
    /// What the classifier render's audio is (`classifier_render.clip_kind`);
    /// `survey` for the scheduled render. Plan 1E builds `event` clips.
    pub(crate) classifier_clip_kind: ClassifierClipKind,
    /// An onset-clustering analysis window cut from the buffers (plan 1A);
    /// compute localizes its clusters (plan 1B). `None` = no clustering.
    #[allow(dead_code)]
    pub(crate) onset_cluster_window: Option<OnsetClusterAnalysisWindow>,
    /// The SRP evaluation of `solve_id`, shared by an event-triggered solve
    /// and every covering render that repeats it (`dsp_covered_event_solve`);
    /// `None` for a solve no other payload repeats.
    pub(crate) shared_event_solve: Option<SharedEventSolveEvaluation>,
    /// Pairs SRP/covariance/render may use and their timing uncertainty (R7).
    pub(crate) pair_admission: SolvePairAdmission,
    /// Clock evidence of every layout node, snapshotted at trigger; a parked
    /// or deferred solve keeps the snapshot it triggered with.
    pub(crate) node_clock_assessments: Arc<NodeClockAssessments>,
    pub(crate) source_ids: Vec<String>,
    pub(crate) sr: u32,
    pub(crate) now_ns: u128,
    pub(crate) effective_sound_speed_mps: f32,
    pub(crate) reported_temperature_c: Option<f32>,
    pub(crate) reported_humidity_fraction: Option<f32>,
    pub(crate) reported_environment_source: Option<String>,
    pub(crate) run_srp: bool,
    pub(crate) run_classifier_render: bool,
    /// Suppress the localization_result manifest for this frame (e.g. omni-only single-point node).
    pub(crate) skip_localization_result: bool,
    /// Pre-computed reason to force omni fallback render (e.g. "single_point_node").
    pub(crate) omni_fallback_reason: Option<String>,
    /// Canonical render channels used for localization/BirdNET-facing render bytes.
    pub(crate) omni_channels_override: Option<Vec<Vec<f32>>>,
    /// Listener-facing render channels; may conceal missing spans on copied windows only.
    pub(crate) listenable_omni_channels_override: Option<Vec<Vec<f32>>>,
    pub(crate) manifest_store: ManifestStore,
    pub(crate) derived_cache: DerivedCache,
    pub(crate) state: SharedDspState,
    pub(crate) classification_tx: Option<flume::Sender<ClassificationRequest>>,
    pub(crate) dsp_event_publisher: Option<DspEventPublisher>,
    pub(crate) config: DspWorkerConfig,
    pub(crate) consumed_since_prune: Arc<AtomicU64>,
    pub(crate) diagnostics: Option<Arc<IngestDiagnostics>>,
}
