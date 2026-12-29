mod actors;
// Modules re-homed into `minimappr-core`; re-imported at the crate root so
// existing `crate::<module>::...` paths keep resolving.
use minimappr_core::{
    audio_payload, dsp_math, range_projection, sensor_stream_buffer as dsp, srp_phat,
};
mod attribution_oracle;
mod capture_route_guard;
mod birdnet_render;
mod blocking_endpoint;
mod classifier_helper;
// Use-case plan 0A: classifier helper protocol v2 wire shape.
mod classifier_helper_protocol;
mod deferred_localization;
mod derived_cache;
// Use-case plan 0A: detector-family / event-clip / score-pooling launch config.
mod detector_family_config;
// Use-case plan 0A (2B extends): `detector-family-oracle` subcommand.
mod detector_family_oracle;
mod diagnostics;
mod dsp_compute_queue_bound;
mod dsp_detection_funnel_counters;
mod dsp_events;
mod dsp_geometry_config;
mod dsp_geometry_config_api;
mod dsp_node_audio_override;
mod dsp_render_output;
mod dsp_sensor_polarity_monitor;
mod dsp_worker;
mod env_payload;
mod envelope;
mod geo_restriction;
#[allow(dead_code)]
mod iamf_writer;
mod ingest_backend;
mod journal_reader;
mod leases;
mod localization_coverage_wait;
mod height_constrained_solve_config;
mod localization_solve_config;
mod localization_solve_provenance;
mod manifests;
mod object_render_endpoint;
// Use-case plan 1B (pre-declared by 0A): per-cluster localization manifests.
#[allow(dead_code)]
mod onset_cluster_manifest_fanout;
// Use-case plan 0A (1C owns validation): `onset_*` Settings as one JSON env var.
mod onset_clustering_launch_config;
mod onset_clustering_oracle;
mod render_mvdr;
mod runtime;
mod sensor_polarity_oracle;
mod site_geometry_oracle;
mod spatial_audio;
mod sequence_gap_tracker;
mod storage_class;
mod store_forward_sample_count;
mod tdoa_solver_oracle;
mod unusable_packet_time;
mod wildlife_tracking_oracle;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use actors::environment::EnvironmentCache;
use axum::{
    body::Body,
    extract::{Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use clap::Parser;
use derived_cache::DerivedCache;
use diagnostics::IngestDiagnostics;
use dsp_events::{DspEventPublisher, ReplayableDspEvent};
use dsp_node_audio_override::{requested_node_audio_override, store_node_audio_override};
use dsp_worker::{
    DspWorker, DspWorkerConfig, DspWorkerState, NodeAudioConfig, NodeAudioState, PreprocessStage,
    SharedDspState,
};
use env_payload::{EnvIngestPayload, EnvIngestResponse};
use ingest_backend::{
    BodyTooLargeError, ClientDisconnectError, IngestBackend, IngestStorageMode,
    InvalidIngestEnvelopeError, JournalCapacityExceededError, JournalRuntimeConfig,
    RawManifestChannelFullError, RawManifestQueueBackpressure, RawManifestQueueBytesExceededError,
};
use journal_reader::JournalPayloadHandle;
use leases::{PinKind, PinLeaseRequest, PinTargetKind};
use render_mvdr::{
    render_mvdr, MvdrRenderDiagnostics, MvdrRenderOptions, MvdrRenderRequest, TrajectoryWaypoint,
};
use serde::{Deserialize, Serialize};
use spatial_audio::{encode_ambisonics, AmbisonicsProfile, AmbisonicsRenderRequest};
use tokio::sync::{mpsc, OwnedSemaphorePermit, RwLock, Semaphore};
use tokio_stream::StreamExt;
use tower_http::trace::TraceLayer;
use tracing::{info, warn};
use uuid::Uuid;

use iamf_writer::{
    split_bed_into_frames, split_object_into_frames_with_dither_seed, object_dither_seed, IamfScene, IamfWriter, LoudnessInfo,
    ObjectPosition, ObjectPositions,
};

const BINARY_ENDPOINT: &str = "/api/v1/ingest/binary";
const STORE_FORWARD_ENDPOINT: &str = "/api/v1/ingest/store-forward";
const ENV_ENDPOINT: &str = "/api/v1/ingest/env";
// Kept (plan 1E asked to remove it): with a 3 s classification window the
// km point-network e2e (`test_localization_km_range_e2e.py`) publishes no
// event solve at all. Default 30 s windows never reach the floor.
const MIN_BIRDNET_CLASSIFICATION_WINDOW_SECONDS: f64 = 15.0;
const DEFAULT_BIRDNET_CLASSIFICATION_WINDOW_SECONDS: f64 = 30.0;
const DEFAULT_CLASSIFIER_RENDER_OVERLAP_SECONDS: f64 = 2.0;
const OVERLOAD_RETRY_AFTER_SECONDS: &str = "1";
const DSP_EVENT_CHANNEL_CAPACITY: usize = 4096;
const DSP_EVENT_REPLAY_CAPACITY: usize = 512;
const DSP_RESULTS_RECENT_CAPACITY: usize = 50;
const DEFAULT_MAX_DSP_SSE_CLIENTS: usize = 8;

#[derive(Parser, Debug)]
#[command(author, version, about = "MinimapPR firmware ingest sidecar")]
struct Args {
    #[arg(long, env = "MINIMAPPR_SIDECAR_HOST", default_value = "0.0.0.0")]
    host: String,

    #[arg(long, env = "MINIMAPPR_INGEST_PORT", default_value_t = 8081)]
    port: u16,

    #[arg(
        long,
        env = "MINIMAPPR_INGEST_STORAGE_DIR",
        default_value = "data/ingest"
    )]
    storage_dir: PathBuf,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_MAX_BODY_BYTES",
        default_value_t = 33_554_432
    )]
    max_body_bytes: usize,

    #[arg(
        long,
        env = "MINIMAPPR_INGEST_PREPROCESS_STAGES_JSON",
        default_value = "[]"
    )]
    ingest_preprocess_stages_json: String,

    #[arg(
        long,
        env = "MINIMAPPR_NODE_AUDIO_OVERRIDES_JSON",
        default_value = "{}"
    )]
    node_audio_overrides_json: String,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_SEGMENT_MAX_BYTES",
        default_value_t = 8_388_608
    )]
    segment_max_bytes: u64,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_TOTAL_JOURNAL_BUDGET_BYTES",
        default_value_t = 268_435_456
    )]
    total_journal_budget_bytes: u64,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_ADMISSION_RESERVE_BYTES",
        default_value_t = 16_777_216
    )]
    admission_reserve_bytes: u64,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_ALLOW_NON_TMPFS_JOURNAL",
        default_value_t = false
    )]
    allow_non_tmpfs_journal: bool,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_MEMORY_ONLY_LIVE_PATH",
        default_value_t = true
    )]
    memory_only_live_path: bool,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_MAX_DSP_SSE_CLIENTS",
        default_value_t = DEFAULT_MAX_DSP_SSE_CLIENTS
    )]
    max_dsp_sse_clients: usize,

    /// Byte bound of the DSP SSE replay ring (also bounded to
    /// `DSP_EVENT_REPLAY_CAPACITY` events); oldest events are evicted first.
    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_DSP_EVENT_REPLAY_MAX_BYTES",
        default_value_t = dsp_events::DEFAULT_DSP_EVENT_REPLAY_MAX_BYTES
    )]
    dsp_event_replay_max_bytes: usize,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_DERIVED_CACHE_BUDGET_BYTES",
        default_value_t = 67_108_864
    )]
    derived_cache_budget_bytes: u64,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_DERIVED_CACHE_ADMISSION_RESERVE_BYTES",
        default_value_t = 33_554_432
    )]
    derived_cache_admission_reserve_bytes: u64,

    #[arg(
        long,
        env = "MINIMAPPR_SIDECAR_HYBRID_RENDER_ENABLED",
        default_value_t = false
    )]
    hybrid_render_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE",
        default_value = "beamformed"
    )]
    classification_audio_source: String,

    #[arg(
        long,
        env = "MINIMAPPR_MIN_LOCALIZATION_CONFIDENCE",
        default_value_t = 0.20
    )]
    min_localization_confidence: f64,

    // Forwarded keys default to the Python Settings defaults so a standalone
    // sidecar runs as deployed (tests/test_settings_default_drift.py).
    // `<= 0` classification window / `< 0` cooldown still mean "derive".
    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_WINDOW_SECONDS",
        default_value_t = 0.08
    )]
    localization_window_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS",
        default_value_t = 30.0
    )]
    classification_window_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFIER_RENDER_MIN_INTERVAL_SECONDS",
        default_value_t = -1.0
    )]
    classifier_render_min_interval_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS",
        default_value_t = 32.0
    )]
    max_sensor_buffer_seconds: f64,

    #[arg(long, env = "MINIMAPPR_DSP_PENDING_BATCH_SIZE", default_value_t = 128)]
    dsp_pending_batch_size: usize,

    /// Compute payloads queued on the DSP pool before new ones are dropped
    /// (counted as `compute_queue_full_drops` in diagnostics).
    #[arg(
        long,
        env = "MINIMAPPR_DSP_MAX_QUEUED_COMPUTE_PAYLOADS",
        default_value_t = dsp_compute_queue_bound::DEFAULT_MAX_QUEUED_COMPUTE_PAYLOADS
    )]
    dsp_max_queued_compute_payloads: usize,

    #[arg(
        long,
        env = "MINIMAPPR_DSP_RAW_MANIFEST_CHANNEL_CAPACITY",
        default_value_t = 2048
    )]
    dsp_raw_manifest_channel_capacity: usize,

    #[arg(
        long,
        env = "MINIMAPPR_DSP_RAW_MANIFEST_QUEUE_BYTE_LIMIT",
        default_value_t = 67_108_864
    )]
    dsp_raw_manifest_queue_byte_limit: usize,

    #[arg(
        long,
        env = "MINIMAPPR_DSP_SKIP_STALE_MANIFESTS",
        default_value_t = true
    )]
    dsp_skip_stale_manifests: bool,

    #[arg(
        long,
        env = "MINIMAPPR_DSP_CONSUMED_MANIFEST_RETENTION_MAX_FILES",
        default_value_t = 20_000
    )]
    dsp_consumed_manifest_retention_max_files: usize,

    #[arg(
        long,
        env = "MINIMAPPR_DSP_CONSUMED_MANIFEST_PRUNE_INTERVAL",
        default_value_t = 256
    )]
    dsp_consumed_manifest_prune_interval: u64,

    #[arg(
        long,
        env = "MINIMAPPR_DSP_CONSUMED_MANIFEST_PRUNE_MAX_AGE_SECONDS",
        default_value_t = 300
    )]
    dsp_consumed_manifest_prune_max_age_seconds: u64,

    #[arg(
        long,
        env = "MINIMAPPR_DSP_STREAM_INACTIVITY_EVICT_SECONDS",
        default_value_t = 3600
    )]
    dsp_stream_inactivity_evict_seconds: u64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_BAND_MIN_HZ",
        default_value_t = 50.0
    )]
    localization_band_min_hz: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_BAND_MAX_HZ",
        default_value_t = 0.0
    )]
    /// Intra-array GCC-PHAT ceiling override; 0 derives c / (2 d_max) per array.
    localization_band_max_hz: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CROSS_NODE_BAND_MAX_HZ",
        default_value_t = 11_000.0
    )]
    /// Cross-node pair GCC-PHAT ceiling; 0 means Nyquist.
    localization_cross_node_band_max_hz: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CROSS_NODE_WINDOW_TAPER_FRACTION",
        default_value_t = 0.2
    )]
    /// Tukey taper fraction on cross-node pair windows; 0 keeps the rectangular cut.
    localization_cross_node_window_taper_fraction: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_INTRA_ARRAY_WINDOW_TAPER_FRACTION",
        default_value_t = minimappr_core::localization_band_policy::INTRA_ARRAY_WINDOW_TAPER_FRACTION_DEFAULT
    )]
    /// Tukey taper fraction on intra-array pair windows; 0 keeps the rectangular cut.
    localization_intra_array_window_taper_fraction: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_INTRA_ARRAY_PHAT_BETA",
        default_value_t = minimappr_core::localization_band_policy::INTRA_ARRAY_PHAT_BETA_DEFAULT
    )]
    /// Intra-array pair PHAT-beta whitening exponent; 1 is plain PHAT.
    localization_intra_array_phat_beta: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CROSS_NODE_PHAT_BETA",
        default_value_t = 0.7
    )]
    /// Cross-node PHAT-beta whitening exponent; 1 is plain PHAT.
    localization_cross_node_phat_beta: f32,

    #[arg(long, env = "MINIMAPPR_GCC_PHAT_INTERP_FACTOR", default_value_t = 4)]
    gcc_phat_interp_factor: usize,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_SRP_GRID_RESOLUTION_M",
        default_value_t = 0.5
    )]
    localization_srp_grid_resolution_m: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_SEARCH_PADDING_M",
        default_value_t = 2.0
    )]
    localization_search_padding_m: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_FAR_FIELD_DEFAULT_RANGE_M",
        default_value_t = 50.0
    )]
    localization_far_field_default_range_m: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_FAR_FIELD_MAX_RANGE_M",
        default_value_t = 5000.0
    )]
    localization_far_field_max_range_m: f32,

    /// Compact-array collapse guard (onset-cluster single-array refinement).
    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS",
        default_value_t = minimappr_core::tdoa_solver::far_field_model_selection::DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
    )]
    localization_curvature_evidence_timing_floor_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_APERTURES",
        default_value_t = minimappr_core::tdoa_solver::far_field_model_selection::DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES
    )]
    localization_compact_array_minimum_near_field_range_apertures: f64,

    /// Inverted-mic check thresholds (Python `core/sensor_polarity.py`).
    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_POLARITY_CHECK_DECISIVE_LOBE_RATIO",
        default_value_t = 2.0
    )]
    localization_polarity_check_decisive_lobe_ratio: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_POLARITY_CHECK_MIN_DECISIVE_PAIRS",
        default_value_t = 30
    )]
    localization_polarity_check_min_decisive_pairs: u64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_POLARITY_CHECK_INVERTED_FRACTION",
        default_value_t = 0.8
    )]
    localization_polarity_check_inverted_fraction: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_AMPLITUDE_RANGE_PRIOR_ENABLED",
        default_value_t = false
    )]
    localization_amplitude_range_prior_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_AMPLITUDE_REFERENCE_LEVEL_DB",
        default_value_t = 100.0
    )]
    localization_amplitude_reference_level_db: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_AMPLITUDE_PRIOR_MIN_RANGE_M",
        default_value_t = 5.0
    )]
    localization_amplitude_prior_min_range_m: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_AMPLITUDE_PRIOR_MAX_RANGE_M",
        default_value_t = 1000.0
    )]
    localization_amplitude_prior_max_range_m: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_AMPLITUDE_PRIOR_STD_FACTOR",
        default_value_t = 2.0
    )]
    localization_amplitude_prior_std_factor: f32,

    #[arg(
        long,
        env = "MINIMAPPR_DSP_LOCALIZATION_CADENCE_MS",
        default_value_t = 250
    )]
    dsp_localization_cadence_ms: u64,

    #[arg(
        long,
        env = "MINIMAPPR_DSP_LOCALIZATION_RMS_GATE",
        default_value_t = 0.001
    )]
    dsp_localization_rms_gate: f32,

    /// Whole-channel coverage gate (localization channels, classifier clip
    /// channels, the coverage wait). Not Settings-backed yet: the per-pair
    /// rule has its own `localization_pair_min_covered_fraction`.
    #[arg(
        long,
        env = "MINIMAPPR_DSP_MIN_COVERAGE_RATIO",
        default_value_t = 0.85
    )]
    dsp_min_coverage_ratio: f64,

    #[arg(
        long,
        env = "MINIMAPPR_TRIGGER_COOLDOWN_SECONDS",
        default_value_t = 0.8
    )]
    trigger_cooldown_seconds: f64,

    /// Coverage race fix: hold a cluster localization until every streaming
    /// member node covers the window (Python `localization_coverage_*` keys).
    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_COVERAGE_WAIT_ALL_STREAMING_NODES_ENABLED",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    localization_coverage_wait_all_streaming_nodes_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_COVERAGE_STALL_BUDGET_SECONDS",
        default_value_t = 0.5
    )]
    localization_coverage_stall_budget_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_COVERAGE_TOTAL_CAP_SECONDS",
        default_value_t = 0.0
    )]
    localization_coverage_total_cap_seconds: f64,

    /// Legacy override: clamps the top of the steered band. The band-split
    /// render derives its top from array geometry (alias cutoff); when set,
    /// the effective top is min(this, alias_cutoff_hz).
    #[arg(long, env = "MINIMAPPR_BIRDNET_SPATIAL_BLEND_MAX_HZ")]
    birdnet_spatial_blend_max_hz: Option<f32>,

    #[arg(
        long,
        env = "MINIMAPPR_BIRDNET_PRE_BLEND_HIGHPASS_HZ",
        default_value_t = 100.0
    )]
    birdnet_pre_blend_highpass_hz: f32,

    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFIER_RENDER_HIGH_BAND_REFERENCE_MIC_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    classifier_render_high_band_reference_mic_enabled: bool,

    /// Plan 4E: classifier render / helper request audio as `f32le` (no re-quantisation).
    #[arg(
        long,
        env = "MINIMAPPR_CLASSIFIER_RENDER_F32LE_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    classifier_render_f32le_enabled: bool,

    /// Plan 4E: `raw_audio_frame` manifests as packed `pcm24le`.
    #[arg(
        long,
        env = "MINIMAPPR_RAW_AUDIO_FRAME_PCM24LE_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    raw_audio_frame_pcm24le_enabled: bool,

    /// Plan 4J: the no-environment sound speed comes from the shared model at the
    /// forwarded defaults (= Python) instead of the legacy 343.2 m/s constant.
    #[arg(
        long,
        env = "MINIMAPPR_SHARED_SOUND_SPEED_ENABLED",
        default_value_t = minimappr_core::sound_speed::DEFAULT_SHARED_SOUND_SPEED_ENABLED,
        action = clap::ArgAction::Set
    )]
    shared_sound_speed_enabled: bool,

    #[arg(long, env = "MINIMAPPR_DEFAULT_TEMPERATURE_C", default_value_t = 20.0)]
    default_temperature_c: f32,

    #[arg(long, env = "MINIMAPPR_DEFAULT_HUMIDITY", default_value_t = 0.5)]
    default_humidity_fraction: f32,

    #[arg(long, env = "MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON")]
    classifier_command_json: Option<String>,

    #[command(flatten)]
    localization_solve: localization_solve_config::LocalizationSolveArgs,

    #[command(flatten)]
    detector_families: detector_family_config::DetectorFamilyArgs,

    #[command(flatten)]
    onset_clustering: onset_clustering_launch_config::OnsetClusteringLaunchArgs,
}

#[derive(Clone, Debug)]
struct AppState {
    backend: IngestBackend,
    max_body_bytes: usize,
    dsp_state: SharedDspState,
    accepting_ingest: Arc<AtomicBool>,
    #[allow(dead_code)]
    derived_cache: Option<DerivedCache>,
    env_cache: EnvironmentCache,
    raw_manifest_queue_backpressure: Arc<RawManifestQueueBackpressure>,
    dsp_event_publisher: DspEventPublisher,
    dsp_sse_client_permits: Arc<Semaphore>,
    dsp_sse_client_limit: usize,
    diagnostics: Arc<IngestDiagnostics>,
    process_start: std::time::Instant,
}

#[derive(Debug, Serialize)]
struct EnqueueResponse {
    accepted: bool,
    queued: bool,
    journal_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<&'static str>,
}

#[derive(Debug, Serialize)]
struct ErrorResponse {
    accepted: bool,
    queued: bool,
    detail: String,
}

fn run_srp_oracle() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::io::Read;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let value: serde_json::Value = serde_json::from_str(&input)?;

    let sample_rate_hz = value["sample_rate_hz"].as_u64().ok_or("sample_rate_hz")? as u32;
    let sound_speed_mps = value["sound_speed_mps"].as_f64().ok_or("sound_speed_mps")? as f32;

    let mut mic_positions_m: Vec<[f32; 3]> = Vec::new();
    for mic in value["mic_positions_m"]
        .as_array()
        .ok_or("mic_positions_m")?
    {
        let coords = mic.as_array().ok_or("mic entry")?;
        mic_positions_m.push([
            coords[0].as_f64().ok_or("mic x")? as f32,
            coords[1].as_f64().ok_or("mic y")? as f32,
            coords[2].as_f64().ok_or("mic z")? as f32,
        ]);
    }

    let mut windows: Vec<Vec<f32>> = Vec::new();
    for channel in value["channels"].as_array().ok_or("channels")? {
        let samples = channel.as_array().ok_or("channel entry")?;
        windows.push(
            samples
                .iter()
                .map(|sample| sample.as_f64().unwrap_or(0.0) as f32)
                .collect(),
        );
    }

    let active_channels: Vec<usize> = (0..windows.len()).collect();
    // Optional: which node each channel is on, and a band policy (parity
    // tests of the intra-array / cross-node band split). Absent = one array
    // with the shipped policy.
    let array_index_by_channel: Option<Vec<usize>> = value
        .get("array_index_by_channel")
        .and_then(|indices| serde_json::from_value(indices.clone()).ok());
    let mut band_policy = minimappr_core::localization_band_policy::LocalizationBandPolicy::default();
    if let Some(policy) = value.get("band_policy") {
        let field = |name: &str, default: f32| policy[name].as_f64().map_or(default, |v| v as f32);
        band_policy.band_min_hz = field("band_min_hz", band_policy.band_min_hz);
        band_policy.intra_array_band_max_hz = field("intra_array_band_max_hz", band_policy.intra_array_band_max_hz);
        band_policy.cross_node_band_max_hz = field("cross_node_band_max_hz", band_policy.cross_node_band_max_hz);
        band_policy.cross_node_window_taper_fraction =
            field("cross_node_window_taper_fraction", band_policy.cross_node_window_taper_fraction);
        band_policy.intra_array_window_taper_fraction =
            field("intra_array_window_taper_fraction", band_policy.intra_array_window_taper_fraction);
        band_policy.intra_array_phat_beta = field("intra_array_phat_beta", band_policy.intra_array_phat_beta);
        band_policy.cross_node_phat_beta = field("cross_node_phat_beta", band_policy.cross_node_phat_beta);
        band_policy.phase_slope_max_tau_s = field("phase_slope_max_tau_s", band_policy.phase_slope_max_tau_s);
    }
    // Optional: per-channel coverage masks and the pair-coverage policy
    // (parity of the joint-coverage pair rule and pair weights). Absent =
    // every pair admitted at weight 1.0.
    let coverage_masks: Option<Vec<Vec<bool>>> = value
        .get("coverage_masks")
        .and_then(|masks| serde_json::from_value(masks.clone()).ok());
    let pair_coverage_policy = {
        use minimappr_core::localization_pair_coverage::PairCoveragePolicy;
        let defaults = PairCoveragePolicy::default();
        PairCoveragePolicy {
            minimum_pair_covered_fraction: value["pair_min_covered_fraction"]
                .as_f64()
                .unwrap_or(defaults.minimum_pair_covered_fraction),
            gap_dilation_seconds: value["pair_coverage_gap_dilation_seconds"]
                .as_f64()
                .unwrap_or(defaults.gap_dilation_seconds),
        }
    };
    let pair_coverage = coverage_masks.as_ref().and_then(|masks| {
        let mask_slices: Vec<&[bool]> = masks.iter().map(Vec::as_slice).collect();
        minimappr_core::localization_pair_coverage::SensorPairCoverage::from_coverage_masks(
            pair_coverage_policy,
            &mask_slices,
            sample_rate_hz,
        )
    });
    let admits_pair = |ch_a: usize, ch_b: usize| {
        pair_coverage
            .as_ref()
            .is_none_or(|coverage| coverage.admits_pair(ch_a, ch_b))
    };
    let pair_weight = |ch_a: usize, ch_b: usize| {
        pair_coverage
            .as_ref()
            .map_or(1.0, |coverage| coverage.pair_weight(ch_a, ch_b) as f32)
    };
    // Optional: the coplanar up/down constraint ("upper" | "lower"); absent = none.
    let half_space = srp_phat::HalfSpace::from_wire_str(value["half_space"].as_str().unwrap_or_default());
    // Compute-only wall time (excludes JSON parse/print) for the Python-vs-Rust
    // scorecard. `compute_repeats` (default 1) re-runs the solve so the
    // scorecard can time warm calls; the output is the last run's.
    let compute_repeats = value["compute_repeats"].as_u64().unwrap_or(1).max(1);
    let mut compute_seconds_runs = Vec::new();
    let mut evaluation = None;
    for _ in 0..compute_repeats {
        let compute_started = std::time::Instant::now();
        let mut solve_config = srp_phat::SrpPhatConfig::default();
        solve_config.band_policy = band_policy;
        solve_config.half_space = half_space;
        evaluation = Some(srp_phat::estimate_tetrahedral_steering_with_solve_constraints(
            &windows,
            &active_channels,
            &mic_positions_m,
            sample_rate_hz,
            sound_speed_mps,
            solve_config,
            srp_phat::SolveChannelConstraints {
                array_index_by_channel: array_index_by_channel.as_deref(),
                admitted_pair_filter: pair_coverage.as_ref().map(|_| &admits_pair as _),
                pair_weight: pair_coverage.as_ref().map(|_| &pair_weight as _),
                ..srp_phat::SolveChannelConstraints::default()
            },
        ));
        compute_seconds_runs.push(compute_started.elapsed().as_secs_f64());
    }
    let evaluation = evaluation.expect("compute_repeats >= 1");
    let compute_seconds = compute_seconds_runs[0];
    let pair_coverage_report: Option<Vec<serde_json::Value>> = pair_coverage.as_ref().map(|coverage| {
        active_channels
            .iter()
            .flat_map(|&ch_a| active_channels.iter().filter(move |&&ch_b| ch_b > ch_a).map(move |&ch_b| (ch_a, ch_b)))
            .map(|(ch_a, ch_b)| {
                serde_json::json!({
                    "ch_a": ch_a,
                    "ch_b": ch_b,
                    "covered_fraction": coverage.pair_covered_fraction(ch_a, ch_b),
                    "admitted": coverage.admits_pair(ch_a, ch_b),
                    "weight": coverage.pair_weight(ch_a, ch_b),
                })
            })
            .collect()
    });

    let pair_tdoas: Vec<serde_json::Value> = evaluation
        .pair_tdoas
        .iter()
        .map(|pair| {
            serde_json::json!({
                "ch_a": pair.ch_a,
                "ch_b": pair.ch_b,
                "lag_seconds": pair.tdoa.lag_seconds,
                "delay_samples": pair.tdoa.delay_samples,
                "band_hz": pair.band_hz,
                "window_taper_fraction": pair.window_taper_fraction,
            })
        })
        .collect();

    let output = serde_json::json!({
        "steering_direction": evaluation.localization.steering_direction,
        "position_m": evaluation.localization.position_m,
        "range_observability": evaluation.localization.range_observability,
        "range_projection_mode": evaluation.localization.range_projection_mode,
        "confidence": evaluation.localization.confidence,
        "position_covariance_m2": evaluation.localization.position_covariance_m2,
        "residual_rms_seconds": evaluation.localization.residual_rms_seconds,
        "pair_tdoas": pair_tdoas,
        "pair_coverage": pair_coverage_report,
        "compute_seconds": compute_seconds,
        "compute_seconds_runs": compute_seconds_runs,
        "resolved_algorithm": evaluation.localization.resolved_algorithm,
        "half_space_applied": evaluation.localization.half_space_applied,
    });
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

/// Hidden golden-vector harness for Python/Rust ingest preprocessing parity.
fn run_preprocess_oracle() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::io::Read;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let value: serde_json::Value = serde_json::from_str(&input)?;
    let sample_rate_hz = value["sample_rate_hz"].as_u64().ok_or("sample_rate_hz")? as u32;
    let stages: Vec<PreprocessStage> = serde_json::from_value(value["stages"].clone())?;
    validate_preprocess_stages(&stages).map_err(|error| format!("invalid stages: {error}"))?;
    let config = NodeAudioConfig {
        stages,
        ..NodeAudioConfig::default()
    };
    let mut state = NodeAudioState::default();
    let mut output_frames: Vec<Vec<Vec<f32>>> = Vec::new();
    for raw_frame in value["frames"].as_array().ok_or("frames")? {
        let mut channels: Vec<Vec<f32>> = serde_json::from_value(raw_frame.clone())?;
        state.apply(&mut channels, &config, sample_rate_hz);
        output_frames.push(channels);
    }
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({"frames": output_frames}))?
    );
    Ok(())
}

/// Hidden test harness: run the live band-split DAS render on synthetic
/// channels supplied as JSON on stdin and emit the rendered samples as JSON on
/// stdout. Used by tests/test_beamform_cross_language_parity.py to compare the
/// Rust live render against the Python BandSplitDasRenderer per
/// BEAMFORMED_RENDER_CONTRACT.md.
fn run_beamform_oracle() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::io::Read;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let value: serde_json::Value = serde_json::from_str(&input)?;

    let sample_rate_hz = value["sample_rate_hz"].as_u64().ok_or("sample_rate_hz")? as u32;
    let steer = value["steer_position_m"]
        .as_array()
        .ok_or("steer_position_m")?;
    let steer_position_m = [
        steer[0].as_f64().ok_or("steer x")? as f32,
        steer[1].as_f64().ok_or("steer y")? as f32,
        steer[2].as_f64().ok_or("steer z")? as f32,
    ];

    let mut mic_positions_m: Vec<[f32; 3]> = Vec::new();
    for mic in value["mic_positions_m"]
        .as_array()
        .ok_or("mic_positions_m")?
    {
        let coords = mic.as_array().ok_or("mic entry")?;
        mic_positions_m.push([
            coords[0].as_f64().ok_or("mic x")? as f32,
            coords[1].as_f64().ok_or("mic y")? as f32,
            coords[2].as_f64().ok_or("mic z")? as f32,
        ]);
    }

    let mut channels: Vec<Vec<f32>> = Vec::new();
    for channel in value["channels"].as_array().ok_or("channels")? {
        let samples = channel.as_array().ok_or("channel entry")?;
        channels.push(
            samples
                .iter()
                .map(|sample| sample.as_f64().unwrap_or(0.0) as f32)
                .collect(),
        );
    }

    let mut config = birdnet_render::BandSplitRenderConfig::default();
    if let Some(hp) = value["highpass_hz"].as_f64() {
        config.highpass_hz = hp as f32;
    }
    if let Some(w) = value["low_crossover_width_hz"].as_f64() {
        config.low_crossover_width_hz = w as f32;
    }
    if let Some(w) = value["high_crossover_width_min_hz"].as_f64() {
        config.high_crossover_width_min_hz = w as f32;
    }
    if let Some(f) = value["high_crossover_width_fraction"].as_f64() {
        config.high_crossover_width_fraction = f as f32;
    }
    if let Some(c) = value["sound_speed_mps"].as_f64() {
        config.sound_speed_mps = c as f32;
    }
    if let Some(clamp) = value["band_max_clamp_hz"].as_f64() {
        config.band_max_clamp_hz = Some(clamp as f32);
    }

    let output = birdnet_render::render_band_split_f32(
        &channels,
        steer_position_m,
        &mic_positions_m,
        sample_rate_hz,
        config,
    );
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "samples": output.samples,
            "effective_spatial_band": output.effective_spatial_band,
            "alias_cutoff_hz": output.alias_cutoff_hz,
        }))?
    );
    Ok(())
}

fn run_ambi_oracle() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::io::Read;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let value: serde_json::Value = serde_json::from_str(&input)?;

    let sample_rate_hz = value["sample_rate_hz"].as_u64().ok_or("sample_rate_hz")? as u32;
    let profile = value["profile"].as_str().unwrap_or("linear_v1");
    let profile_config = AmbisonicsProfile::from_name(profile)?;
    let block_size = value["block_size"].as_u64().unwrap_or(4096) as usize;
    let hop_size = value["hop_size"]
        .as_u64()
        .map(|value| value as usize)
        .unwrap_or(block_size / 2);

    let mut mic_positions_m: Vec<[f64; 3]> = Vec::new();
    for mic in value["mic_positions_m"]
        .as_array()
        .ok_or("mic_positions_m")?
    {
        let coords = mic.as_array().ok_or("mic entry")?;
        mic_positions_m.push([
            coords[0].as_f64().ok_or("mic x")?,
            coords[1].as_f64().ok_or("mic y")?,
            coords[2].as_f64().ok_or("mic z")?,
        ]);
    }

    let mut channels: Vec<Vec<f32>> = Vec::new();
    for channel in value["channels"].as_array().ok_or("channels")? {
        let samples = channel.as_array().ok_or("channel entry")?;
        channels.push(
            samples
                .iter()
                .map(|sample| sample.as_f64().unwrap_or(0.0) as f32)
                .collect(),
        );
    }

    let output = encode_ambisonics(
        spatial_audio::AmbisonicsRenderRequest {
            channels,
            mic_positions_m,
            sample_rate_hz,
            block_size,
            hop_size,
        },
        &profile_config,
    );
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "profile": profile,
            "sample_rate_hz": output.sample_rate_hz,
            "bformat": output.bformat,
        }))?
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // Hidden test harness: run the single-node SRP-PHAT estimator on synthetic
    // channels supplied as JSON on stdin and emit the localization as JSON on
    // stdout. Used by the cross-language agreement test (tests/test_localization_
    // cross_language_parity.py) to compare Rust vs the Python Cartesian solver on
    // identical input. Intercepted before clap parsing so it needs no CLI flags.
    let raw_args: Vec<String> = std::env::args().collect();
    if raw_args.get(1).map(String::as_str) == Some("srp-oracle") {
        return run_srp_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("ambi-oracle") {
        return run_ambi_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("beamform-oracle") {
        return run_beamform_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("tdoa-solver-oracle") {
        return tdoa_solver_oracle::run_tdoa_solver_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("onset-clustering-oracle") {
        return onset_clustering_oracle::run_onset_clustering_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("attribution-oracle") {
        return attribution_oracle::run_attribution_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("wildlife-tracking-oracle") {
        return wildlife_tracking_oracle::run_wildlife_tracking_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("sensor-polarity-oracle") {
        return sensor_polarity_oracle::run_sensor_polarity_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("site-geometry-oracle") {
        return site_geometry_oracle::run_site_geometry_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("preprocess-oracle") {
        return run_preprocess_oracle();
    }
    if raw_args.get(1).map(String::as_str) == Some("detector-family-oracle") {
        return detector_family_oracle::run_detector_family_oracle();
    }

    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    if std::env::var_os("MINIMAPPR_INGEST_PORT").is_none() {
        if let Some(legacy_port) = std::env::var_os("MINIMAPPR_SIDECAR_PORT") {
            std::env::set_var("MINIMAPPR_INGEST_PORT", legacy_port);
        }
    }
    let args = Args::parse();
    // A policy JSON that resolves to an invalid policy stops startup.
    let detector_families_config = args
        .detector_families
        .clone()
        .into_config()
        .map_err(|error| format!("MINIMAPPR_LOCALIZATION_DETECTOR_FAMILY_POLICIES: {error}"))?;
    let onset_clustering_config = args.onset_clustering.clone().into_config();
    let default_preprocess_stages: Vec<PreprocessStage> =
        serde_json::from_str(&args.ingest_preprocess_stages_json)
            .map_err(|error| format!("invalid MINIMAPPR_INGEST_PREPROCESS_STAGES_JSON: {error}"))?;
    validate_preprocess_stages(&default_preprocess_stages)
        .map_err(|error| format!("invalid default ingest preprocessing: {error}"))?;
    let node_audio_overrides: HashMap<String, NodeAudioConfig> =
        serde_json::from_str(&args.node_audio_overrides_json)
            .map_err(|error| format!("invalid MINIMAPPR_NODE_AUDIO_OVERRIDES_JSON: {error}"))?;
    for (node_id, config) in &node_audio_overrides {
        validate_preprocess_stages(&config.stages)
            .map_err(|error| format!("invalid preprocessing override for {node_id}: {error}"))?;
    }
    let storage_dir = args.storage_dir.clone();
    let raw_manifest_channel_capacity = args.dsp_raw_manifest_channel_capacity.max(1);
    let raw_manifest_queue_byte_limit = args.dsp_raw_manifest_queue_byte_limit.max(1);
    let raw_manifest_queue_backpressure = Arc::new(RawManifestQueueBackpressure::new(
        raw_manifest_queue_byte_limit,
    ));
    let (raw_manifest_tx, raw_manifest_rx) =
        mpsc::channel::<ingest_backend::QueuedRawManifest>(raw_manifest_channel_capacity);
    let accepting_ingest = Arc::new(AtomicBool::new(true));
    // This is deliberately separate from `accepting_ingest`: graceful HTTP
    // shutdown first rejects new requests, then Axum waits for requests that
    // were already in flight.  Only after that wait may the DSP worker decide
    // its manifest queue is fully drained.
    let dsp_shutdown_requested = Arc::new(AtomicBool::new(false));
    let sensor_polarity_check = dsp_sensor_polarity_monitor::SensorPolarityCheckConfig {
        decisive_lobe_ratio: args.localization_polarity_check_decisive_lobe_ratio,
        min_decisive_pairs: args.localization_polarity_check_min_decisive_pairs,
        inverted_fraction: args.localization_polarity_check_inverted_fraction,
    }
    .validated()?;
    let diagnostics = Arc::new(IngestDiagnostics::with_sensor_polarity_check(
        sensor_polarity_check,
    ));
    let process_start = std::time::Instant::now();
    let journal_runtime_config = JournalRuntimeConfig {
        total_journal_budget_bytes: args.total_journal_budget_bytes,
        admission_reserve_bytes: args.admission_reserve_bytes,
        enforce_tmpfs: !args.allow_non_tmpfs_journal,
        memory_only_live_path: args.memory_only_live_path,
        derived_cache_budget_bytes: args.derived_cache_budget_bytes,
        derived_cache_admission_reserve_bytes: args.derived_cache_admission_reserve_bytes,
        raw_manifest_channel_capacity,
        raw_manifest_queue_backpressure: Some(raw_manifest_queue_backpressure.clone()),
        raw_manifest_tx: Some(raw_manifest_tx),
        sequence_tracker_idle_evict_seconds: args.dsp_stream_inactivity_evict_seconds,
    };
    let backend = IngestBackend::open(
        args.storage_dir,
        IngestStorageMode::Journal,
        args.segment_max_bytes,
        journal_runtime_config,
    )
    .await?;

    // A launch geometry that fails validation stops startup: solving in a
    // frame Python did not ask for would publish positions it then rejects.
    let launch_solve_config = args.localization_solve.clone().into_config();
    let reported_position_fix_policy =
        dsp_geometry_config::reported_position_fix::ReportedPositionFixPolicy::from_solve_config(
            &launch_solve_config,
        );
    let site_geometry = match launch_solve_config.site_geometry_at_launch {
        Some(push) => dsp_geometry_config::SiteGeometryState::from_push(push)
            .map_err(|error| format!("MINIMAPPR_SITE_GEOMETRY_JSON: {error}"))?,
        None => dsp_geometry_config::SiteGeometryState::default(),
    }
    .with_reported_position_fix_policy(reported_position_fix_policy);
    let dsp_state: SharedDspState = Arc::new(RwLock::new(DspWorkerState {
        node_audio_overrides,
        site_geometry,
        ..DspWorkerState::default()
    }));
    let env_cache = EnvironmentCache::new();

    let dsp_event_publisher = DspEventPublisher::new(
        dsp_state.clone(),
        DSP_EVENT_CHANNEL_CAPACITY,
        DSP_EVENT_REPLAY_CAPACITY,
        DSP_RESULTS_RECENT_CAPACITY,
    )
    .with_replay_max_bytes(args.dsp_event_replay_max_bytes);
    let mut dsp_worker_handle = None;
    let mut classification_worker_handle = None;

    // Spawn DSP worker if journal mode has a manifest store and derived cache.
    if let (Some(manifest_store), Some(derived_cache)) =
        (backend.manifest_store(), backend.derived_cache())
    {
        let localization_window_seconds = args.localization_window_seconds.max(512.0 / 16_000.0);
        let birdnet_hybrid_render_enabled = args.hybrid_render_enabled;
        let classification_window_seconds = if birdnet_hybrid_render_enabled {
            if args.classification_window_seconds <= 0.0 {
                DEFAULT_BIRDNET_CLASSIFICATION_WINDOW_SECONDS
            } else {
                args.classification_window_seconds
                    .max(MIN_BIRDNET_CLASSIFICATION_WINDOW_SECONDS)
            }
            .max(localization_window_seconds)
        } else if args.classification_window_seconds <= 0.0 {
            localization_window_seconds
        } else {
            args.classification_window_seconds
                .max(localization_window_seconds)
        };
        let localization_solve_config = args.localization_solve.clone().into_config();
        // The buffer must hold the largest geometry-derived event span the
        // safety bound allows (`localization_event_timing`), or a km-spread
        // event's far end is cut; that bound also caps the memory this costs.
        let event_span_buffer_seconds =
            minimappr_core::localization_event_timing::required_sensor_buffer_seconds(
                &minimappr_core::localization_event_timing::EventTimingConfig {
                    node_local_window_seconds: localization_window_seconds,
                    coverage_wait_enabled: args
                        .localization_coverage_wait_all_streaming_nodes_enabled,
                    explicit_coverage_total_cap_seconds: args
                        .localization_coverage_total_cap_seconds,
                    coverage_delivery_margin_seconds: localization_solve_config
                        .localization_coverage_delivery_margin_seconds,
                    clock_margin_sigma: localization_solve_config
                        .localization_event_span_clock_margin_sigma,
                    max_cross_node_lag_seconds: localization_solve_config
                        .localization_event_span_max_cross_node_lag_seconds,
                    max_buffer_seconds: args.max_sensor_buffer_seconds,
                },
            );
        let max_sensor_buffer_seconds = args
            .max_sensor_buffer_seconds
            .max(classification_window_seconds)
            .max(localization_window_seconds)
            .max(event_span_buffer_seconds);
        let classifier_render_min_interval_seconds =
            if args.classifier_render_min_interval_seconds >= 0.0 {
                args.classifier_render_min_interval_seconds
            } else if birdnet_hybrid_render_enabled {
                (classification_window_seconds - DEFAULT_CLASSIFIER_RENDER_OVERLAP_SECONDS).max(0.0)
            } else {
                0.0
            };
        let trigger_cooldown_seconds = if args.trigger_cooldown_seconds >= 0.0 {
            args.trigger_cooldown_seconds
        } else {
            DspWorkerConfig::default().trigger_cooldown_seconds
        };
        let worker = DspWorker::new(
            manifest_store,
            derived_cache,
            DspWorkerConfig {
                default_audio_config: NodeAudioConfig {
                    stages: default_preprocess_stages,
                    ..NodeAudioConfig::default()
                },
                window_seconds: localization_window_seconds,
                classification_window_seconds,
                classifier_render_min_interval_seconds,
                max_buffer_seconds: max_sensor_buffer_seconds,
                pending_manifest_batch_size: args.dsp_pending_batch_size,
                max_queued_compute_payloads: args.dsp_max_queued_compute_payloads,
                skip_stale_manifests_for_live_buffer: args.dsp_skip_stale_manifests,
                consumed_manifest_retention_max_files: args
                    .dsp_consumed_manifest_retention_max_files,
                consumed_manifest_prune_interval: args.dsp_consumed_manifest_prune_interval,
                consumed_manifest_prune_max_age_seconds: args
                    .dsp_consumed_manifest_prune_max_age_seconds,
                stream_inactivity_evict_seconds: args.dsp_stream_inactivity_evict_seconds,
                localization_band_policy: minimappr_core::localization_band_policy::LocalizationBandPolicy {
                    band_min_hz: args.localization_band_min_hz,
                    intra_array_band_max_hz: args.localization_band_max_hz,
                    cross_node_band_max_hz: args.localization_cross_node_band_max_hz,
                    cross_node_window_taper_fraction: args
                        .localization_cross_node_window_taper_fraction,
                    intra_array_window_taper_fraction: args
                        .localization_intra_array_window_taper_fraction,
                    intra_array_phat_beta: args.localization_intra_array_phat_beta,
                    cross_node_phat_beta: args.localization_cross_node_phat_beta,
                    phase_slope_max_tau_s: localization_solve_config
                        .localization_phase_slope_max_tau_seconds,
                },
                gcc_phat_interp_factor: args.gcc_phat_interp_factor,
                localization_srp_grid_resolution_m: args.localization_srp_grid_resolution_m,
                localization_search_padding_m: args.localization_search_padding_m,
                localization_far_field_default_range_m: args.localization_far_field_default_range_m,
                localization_amplitude_range_prior_enabled: args
                    .localization_amplitude_range_prior_enabled,
                localization_amplitude_reference_level_db: args
                    .localization_amplitude_reference_level_db,
                localization_amplitude_prior_min_range_m: args
                    .localization_amplitude_prior_min_range_m,
                localization_amplitude_prior_max_range_m: args
                    .localization_amplitude_prior_max_range_m,
                localization_amplitude_prior_std_factor: args
                    .localization_amplitude_prior_std_factor,
                localization_far_field_max_range_m: args.localization_far_field_max_range_m,
                compact_array_guard:
                    minimappr_core::tdoa_solver::far_field_model_selection::CompactArrayGuardSettings {
                        curvature_evidence_timing_floor_seconds: args
                            .localization_curvature_evidence_timing_floor_seconds,
                        minimum_near_field_range_apertures: args
                            .localization_compact_array_minimum_near_field_range_apertures,
                    },
                band_split_highpass_hz: args.birdnet_pre_blend_highpass_hz,
                band_split_max_clamp_hz: args.birdnet_spatial_blend_max_hz,
                classifier_render_high_band_reference_mic_enabled: args
                    .classifier_render_high_band_reference_mic_enabled,
                default_temperature_c: args.default_temperature_c,
                default_humidity_fraction: args.default_humidity_fraction,
                classifier_render_f32le_enabled: args.classifier_render_f32le_enabled,
                raw_audio_frame_pcm24le_enabled: args.raw_audio_frame_pcm24le_enabled,
                sound_speed_mps: minimappr_core::sound_speed::no_environment_sound_speed_mps(
                    args.shared_sound_speed_enabled,
                    f64::from(args.default_temperature_c),
                    f64::from(args.default_humidity_fraction),
                ) as f32,
                classifier_command_json: args.classifier_command_json.clone(),
                localization_cadence_ms: args.dsp_localization_cadence_ms,
                localization_rms_gate: args.dsp_localization_rms_gate,
                min_coverage_ratio: args.dsp_min_coverage_ratio,
                trigger_cooldown_seconds,
                localization_coverage_wait_all_streaming_nodes_enabled: args
                    .localization_coverage_wait_all_streaming_nodes_enabled,
                localization_coverage_stall_budget_seconds: args
                    .localization_coverage_stall_budget_seconds,
                localization_coverage_total_cap_seconds: args
                    .localization_coverage_total_cap_seconds,
                classification_audio_source: args.classification_audio_source.clone(),
                min_localization_confidence: args.min_localization_confidence as f32,
                query_persisted_raw_manifests: false,
                localization_solve: localization_solve_config,
                detector_families: detector_families_config,
                onset_clustering: onset_clustering_config,
                ..DspWorkerConfig::default()
            },
            dsp_state.clone(),
        );
        let worker = worker.with_raw_manifest_receiver(raw_manifest_rx);
        let worker = worker.with_env_cache(env_cache.clone());
        let worker = worker.with_dsp_event_publisher(dsp_event_publisher.clone());
        let worker = worker.with_shutdown_signal(dsp_shutdown_requested.clone());
        let worker = worker.with_diagnostics(diagnostics.clone());
        let (worker, classification_worker) = worker.with_classification_worker(64);
        if let Some(cw) = classification_worker {
            classification_worker_handle = Some(tokio::spawn(cw.run_loop()));
            info!("ClassificationWorker spawned");
        }
        dsp_worker_handle = Some(tokio::spawn(worker.run_loop()));
        info!("DSP worker spawned");
        // Eagerly init the rayon pool so first-frame latency is not inflated.
        let _ = runtime::dsp_pool();
    }

    let state = AppState {
        accepting_ingest: accepting_ingest.clone(),
        derived_cache: backend.derived_cache(),
        backend,
        max_body_bytes: args.max_body_bytes,
        dsp_state,
        env_cache,
        raw_manifest_queue_backpressure,
        dsp_event_publisher,
        dsp_sse_client_permits: Arc::new(Semaphore::new(args.max_dsp_sse_clients.max(1))),
        dsp_sse_client_limit: args.max_dsp_sse_clients.max(1),
        diagnostics,
        process_start,
    };

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    info!(
        %addr,
        storage_dir = %storage_dir.display(),
        storage_mode = if args.memory_only_live_path {
            "memory_only_live_path"
        } else {
            "journal"
        },
        max_body_bytes = args.max_body_bytes,
        total_journal_budget_bytes = args.total_journal_budget_bytes,
        admission_reserve_bytes = args.admission_reserve_bytes,
        derived_cache_budget_bytes = args.derived_cache_budget_bytes,
        "starting ingest sidecar"
    );

    let listener = tokio::net::TcpListener::bind(addr).await?;
    let server_result = axum::serve(listener, app(state).into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(shutdown_signal(accepting_ingest.clone()))
        .await;
    // The backend retains the manifest sender for its lifetime, so waiting
    // for the channel to close would deadlock shutdown. Axum has now drained
    // all accepted HTTP requests; the worker can safely process its remaining
    // queued manifests and exit when it observes an empty queue.
    dsp_shutdown_requested.store(true, Ordering::Release);
    if let Some(handle) = dsp_worker_handle {
        if let Err(error) = handle.await {
            warn!(error = %error, "DSP worker task join failed during shutdown");
        }
    }
    if let Some(handle) = classification_worker_handle {
        if let Err(error) = handle.await {
            warn!(error = %error, "Classification worker task join failed during shutdown");
        }
    }
    server_result?;
    Ok(())
}

fn app(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route(BINARY_ENDPOINT, post(ingest_binary))
        .route(STORE_FORWARD_ENDPOINT, post(ingest_store_forward))
        .route(ENV_ENDPOINT, post(ingest_env))
        .route("/api/v1/journal/pins", post(create_pin_lease))
        .route(
            "/api/v1/journal/pins/:lease_id",
            axum::routing::delete(release_pin_lease),
        )
        .route(
            "/api/v1/capture/range-lease",
            post(create_capture_range_lease),
        )
        .route(
            "/api/v1/capture/range-lease/:lease_id",
            axum::routing::delete(release_pin_lease),
        )
        .route("/api/v1/dsp/status", get(dsp_status))
        .route("/api/v1/diagnostics/summary", get(diagnostics_summary))
        .route("/api/v1/dsp/results", get(dsp_results))
        .route("/api/v1/dsp/stream", get(dsp_stream))
        .route("/api/v1/dsp/config", post(post_dsp_config))
        .route(
            dsp_geometry_config_api::SITE_GEOMETRY_ENDPOINT,
            get(dsp_geometry_config_api::get_dsp_geometry)
                .post(dsp_geometry_config_api::post_dsp_geometry),
        )
        // Capture pipeline (MVDR, ambisonics, IAMF, object extraction): file-path IPC,
        // so loopback peers only (capture_route_guard).
        .merge(capture_routes())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

fn capture_routes() -> Router<AppState> {
    Router::new()
        .route("/api/v1/capture/render/mvdr", post(render_mvdr_endpoint))
        .route("/api/v1/capture/render/mvdr-file", post(render_mvdr_file_endpoint))
        .route("/api/v1/capture/render/ambisonics", post(render_ambisonics_endpoint))
        .route("/api/v1/capture/encode/iamf", post(encode_iamf))
        .route(object_render_endpoint::OBJECT_EXTRACTION_ENDPOINT, post(object_render_endpoint::object_extraction_endpoint))
        .route_layer(axum::middleware::from_fn(capture_route_guard::loopback_peers_only))
}

async fn shutdown_signal(accepting_ingest: Arc<AtomicBool>) {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).expect("failed to register SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = sigterm.recv() => {},
        }
    }
    // Windows has no SIGTERM: a parent's terminate() is a hard kill, so only
    // Ctrl+C reaches the graceful drain.
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
    accepting_ingest.store(false, Ordering::Release);
    info!("shutdown signal received; rejecting new ingest and draining in-flight work");
}

async fn healthz(State(state): State<AppState>) -> Response {
    match state.backend.health().await {
        Ok(health) => (
            StatusCode::OK,
            Json(serde_json::json!({"status": "ok", "backend": health})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"status": "degraded", "detail": error.to_string()})),
        )
            .into_response(),
    }
}

async fn ingest_binary(State(state): State<AppState>, headers: HeaderMap, body: Body) -> Response {
    enqueue_request(state, BINARY_ENDPOINT, headers, body).await
}

async fn ingest_store_forward(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    enqueue_request(state, STORE_FORWARD_ENDPOINT, headers, body).await
}

async fn ingest_env(
    State(state): State<AppState>,
    Json(payload): Json<EnvIngestPayload>,
) -> Response {
    if !state.accepting_ingest.load(Ordering::Acquire) {
        return overload_response("ingest sidecar is draining for shutdown".to_string());
    }
    use actors::environment::EnvSample;

    if payload.samples.len() > 64 {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(ErrorResponse {
                accepted: false,
                queued: false,
                detail: "env batch exceeds 64 samples".to_string(),
            }),
        )
            .into_response();
    }

    let mut accepted = 0usize;
    let mut sse_samples: Vec<serde_json::Value> = Vec::new();
    for dto in &payload.samples {
        let sample = EnvSample {
            t_ns: dto.t_ns,
            temp_c: dto.temp_c,
            rh_pct: dto.rh_pct,
        };
        state.env_cache.update(&dto.node_id, sample).await;
        sse_samples.push(serde_json::json!({
            "node_id": dto.node_id,
            "sample": {
                "timestamp_ns": dto.t_ns,
                "temperature_c": dto.temp_c,
                "humidity_fraction": dto.rh_pct / 100.0,
                "source": "rust_sidecar_env",
            }
        }));
        accepted += 1;
    }

    if !sse_samples.is_empty() {
        let created_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        let env_manifest = manifests::DspManifest {
            manifest_id: format!("manifest-{}", Uuid::new_v4()),
            manifest_type: "env_sample_append".to_string(),
            created_ns,
            source_handles: vec![],
            derived_handle: None,
            localization: None,
            classifier_render: None,
            birdnet: None,
            coverage_stats: None,
            promotion_ready: false,
            env_samples: Some(serde_json::json!({ "samples": sse_samples })),
            node_context: None,
            cluster_id: None,
            cluster_sensor_positions: None,
            raw_payload: None,
            raw_render_bytes: None,
            raw_audio_frame: None,
            raw_audio_bytes: None,
        };
        let _ = state.dsp_event_publisher.publish(env_manifest).await;
    }

    (StatusCode::ACCEPTED, Json(EnvIngestResponse { accepted })).into_response()
}

async fn enqueue_request(
    state: AppState,
    endpoint: &'static str,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if !state.accepting_ingest.load(Ordering::Acquire) {
        return overload_response("ingest sidecar is draining for shutdown".to_string());
    }
    match state
        .backend
        .enqueue(state.max_body_bytes, endpoint, headers, body)
        .await
    {
        Ok(ingest_backend::EnqueueOutcome::Queued(journal_id)) => (
            StatusCode::ACCEPTED,
            Json(EnqueueResponse {
                accepted: true,
                queued: true,
                journal_id,
                detail: None,
            }),
        )
            .into_response(),
        Ok(ingest_backend::EnqueueOutcome::Discarded) => (
            StatusCode::ACCEPTED,
            Json(EnqueueResponse {
                accepted: true,
                queued: false,
                journal_id: String::new(),
                detail: Some("incorrect geo"),
            }),
        )
            .into_response(),
        Err(err) => {
            if err.downcast_ref::<BodyTooLargeError>().is_some() {
                return (
                    StatusCode::PAYLOAD_TOO_LARGE,
                    Json(ErrorResponse {
                        accepted: false,
                        queued: false,
                        detail: err.to_string(),
                    }),
                )
                    .into_response();
            }
            if err.downcast_ref::<ClientDisconnectError>().is_some() {
                // Client closed the connection before the body was fully received;
                // the payload was not committed. This is expected
                // when firmware uses a short HTTP timeout, so don't log a warning.
                return (
                    StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST),
                    Json(ErrorResponse {
                        accepted: false,
                        queued: false,
                        detail: err.to_string(),
                    }),
                )
                    .into_response();
            }
            if err.downcast_ref::<InvalidIngestEnvelopeError>().is_some() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        accepted: false,
                        queued: false,
                        detail: err.to_string(),
                    }),
                )
                    .into_response();
            }
            if err.downcast_ref::<JournalCapacityExceededError>().is_some() {
                state.diagnostics.record_overload_rejection();
                return overload_response(err.to_string());
            }
            if err.downcast_ref::<RawManifestChannelFullError>().is_some() {
                state.diagnostics.record_overload_rejection();
                return overload_response(err.to_string());
            }
            if err
                .downcast_ref::<RawManifestQueueBytesExceededError>()
                .is_some()
            {
                state.diagnostics.record_overload_rejection();
                return overload_response(err.to_string());
            }
            warn!(endpoint, error = %err, "failed to enqueue ingest request");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    accepted: false,
                    queued: false,
                    detail: "failed to durably enqueue ingest payload".to_string(),
                }),
            )
                .into_response()
        }
    }
}

fn overload_response(detail: String) -> Response {
    let mut response = (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorResponse {
            accepted: false,
            queued: false,
            detail,
        }),
    )
        .into_response();
    response.headers_mut().insert(
        header::RETRY_AFTER,
        HeaderValue::from_static(OVERLOAD_RETRY_AFTER_SECONDS),
    );
    response
}

async fn create_pin_lease(
    State(state): State<AppState>,
    Json(request): Json<PinLeaseRequest>,
) -> Response {
    match state.backend.create_pin_lease(request).await {
        Ok(response) => (StatusCode::CREATED, Json(response)).into_response(),
        Err(error) => (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                accepted: false,
                queued: false,
                detail: error.to_string(),
            }),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct CaptureRangeLeaseRequest {
    owner: String,
    stream_key: String,
    start_ns: u64,
    requested_end_ns: u64,
}

async fn create_capture_range_lease(
    State(state): State<AppState>,
    Json(request): Json<CaptureRangeLeaseRequest>,
) -> Response {
    if request.requested_end_ns <= request.start_ns {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                accepted: false,
                queued: false,
                detail: "requested_end_ns must be greater than start_ns".to_string(),
            }),
        )
            .into_response();
    }
    let ttl_seconds = ((request.requested_end_ns - request.start_ns) / 1_000_000_000).max(1);
    let pin_request = PinLeaseRequest {
        owner: request.owner,
        pin_kind: PinKind::Hard,
        target_kind: PinTargetKind::RawJournal,
        lease_id: None,
        ttl_seconds,
        handle: JournalPayloadHandle {
            journal_epoch: 0,
            segment_id: format!(
                "capture-range-{}-{}-{}",
                request.stream_key, request.start_ns, request.requested_end_ns
            ),
            stream_key: request.stream_key,
            payload_offset_bytes: 0,
            payload_length_bytes: 0,
            toa_ns: Some(request.start_ns),
            tor_ns: None,
            received_ns: None,
            sample_index_start: None,
            sample_count: None,
            integrity_hash: String::new(),
            segment_path: PathBuf::new(),
        },
        promotion_id: None,
    };
    create_pin_lease(State(state), Json(pin_request)).await
}

async fn release_pin_lease(
    State(state): State<AppState>,
    axum::extract::Path(lease_id): axum::extract::Path<String>,
) -> Response {
    match state.backend.release_pin_lease(&lease_id).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(error) => (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                accepted: false,
                queued: false,
                detail: error.to_string(),
            }),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct DspResultsQuery {
    limit: Option<usize>,
}

#[derive(Serialize)]
struct DspStatusResponse {
    worker_running: bool,
    last_heartbeat_ns: Option<u128>,
    last_processed_ns: Option<u128>,
    pending_manifest_count: usize,
    raw_manifest_queue_depth: usize,
    raw_manifest_queue_bytes: usize,
    raw_manifest_queue_byte_limit: usize,
    dsp_sse_active_clients: usize,
    dsp_sse_client_limit: usize,
    total_localization_attempts: u64,
    total_classification_attempts: u64,
    total_tdoa_results: u64,
    total_localization_results: u64,
    total_classifier_renders: u64,
    total_failures: u64,
    total_stale_manifest_skips: u64,
    total_classification_drops: u64,
    // Mirrors of Python silent-drop counters. Names are kept stable so an
    // alerting rule (e.g. `total_window_underrun_drops` climbing while no
    // classifier renders emit) works against either backend.
    total_buffer_reanchors: u64,
    total_timeline_step_reanchors: u64,
    total_timeline_drift_slews: u64,
    total_timeline_rate_fits: u64,
    total_window_underrun_drops: u64,
    total_stale_streams_evicted: u64,
    // Same names as the Python FusionMetrics coverage-wait counters.
    localization_coverage_wait_stop_reasons: HashMap<String, u64>,
    localization_coverage_wait_max_ms: f64,
    /// Per-reason trigger/solve/classification funnel (plan 5B); reason
    /// strings shared with Python (`detection_funnel_reason_vocabulary.json`).
    detection_funnel: dsp_detection_funnel_counters::DspDetectionFunnelSnapshot,
    /// Inverted-mic check (same field names as Python `FusionMetrics`).
    sensor_polarity: dsp_sensor_polarity_monitor::SensorPolaritySnapshot,
    dsp_worker_running: bool,
}

async fn dsp_status(State(state): State<AppState>) -> Response {
    let st = state.dsp_state.read().await;
    Json(DspStatusResponse {
        worker_running: st.worker_running,
        last_heartbeat_ns: st.last_heartbeat_ns,
        last_processed_ns: st.last_processed_ns,
        pending_manifest_count: st.pending_count,
        raw_manifest_queue_depth: state.raw_manifest_queue_backpressure.queued_messages(),
        raw_manifest_queue_bytes: state.raw_manifest_queue_backpressure.queued_bytes(),
        raw_manifest_queue_byte_limit: state.raw_manifest_queue_backpressure.byte_limit(),
        dsp_sse_active_clients: state
            .dsp_sse_client_limit
            .saturating_sub(state.dsp_sse_client_permits.available_permits()),
        dsp_sse_client_limit: state.dsp_sse_client_limit,
        total_localization_attempts: st.total_localization_attempts,
        total_classification_attempts: st.total_classification_attempts,
        total_tdoa_results: st.total_tdoa_results,
        total_localization_results: st.total_localization_results,
        total_classifier_renders: st.total_classifier_renders,
        total_failures: st.total_failures,
        total_stale_manifest_skips: st.total_stale_manifest_skips,
        total_classification_drops: st.total_classification_drops,
        total_buffer_reanchors: st.total_buffer_reanchors,
        total_timeline_step_reanchors: st.total_timeline_step_reanchors,
        total_timeline_drift_slews: st.total_timeline_drift_slews,
        total_timeline_rate_fits: st.total_timeline_rate_fits,
        total_window_underrun_drops: st.total_window_underrun_drops,
        total_stale_streams_evicted: st.total_stale_streams_evicted,
        localization_coverage_wait_stop_reasons: st.localization_coverage_wait_stop_reasons.clone(),
        localization_coverage_wait_max_ms: st.localization_coverage_wait_max_ms,
        detection_funnel: state.diagnostics.detection_funnel().snapshot(),
        sensor_polarity: state.diagnostics.sensor_polarity().snapshot(),
        dsp_worker_running: st.worker_running,
    })
    .into_response()
}

/// Simple, side-by-side-comparable summary for benchmarking this backend
/// against the Python ingest path's `GET /api/v1/diagnostics/summary`. Field
/// names are kept identical across both so a diff/dashboard can compare them
/// directly. Pull-based aggregation only — reads existing shared state, does
/// not touch the ingest/DSP hot path.
#[derive(Debug, Serialize)]
struct DiagnosticsSummaryResponse {
    backend: &'static str,
    uptime_seconds: f64,
    frames_received: u64,
    frames_processed: u64,
    frames_dropped_total: u64,
    overload_rejections: u64,
    packet_loss_total: u64,
    queue_depth: usize,
    queue_capacity: usize,
    queue_wait_avg_ms: f64,
    queue_wait_max_ms: u64,
    processing_avg_ms: f64,
    processing_max_ms: u64,
    frames_per_s: f64,
    packet_loss_per_s: f64,
}

async fn diagnostics_summary(State(state): State<AppState>) -> Response {
    let st = state.dsp_state.read().await;
    let diag = state.diagnostics.snapshot();
    let sequence_gaps = match state.backend.health().await {
        Ok(health) => health.sequence_gaps.total_gap_count,
        Err(_) => 0,
    };
    let uptime_seconds = state.process_start.elapsed().as_secs_f64();
    let rate = |count: u64| -> f64 {
        if uptime_seconds > 0.0 {
            count as f64 / uptime_seconds
        } else {
            0.0
        }
    };
    let frames_dropped_total = st.total_failures
        + st.total_classification_drops
        + st.total_window_underrun_drops
        + st.total_stale_manifest_skips;
    Json(DiagnosticsSummaryResponse {
        backend: "rust",
        uptime_seconds,
        frames_received: diag.frames_received,
        frames_processed: diag.frames_processed,
        frames_dropped_total,
        overload_rejections: diag.overload_rejections,
        packet_loss_total: sequence_gaps,
        queue_depth: state.raw_manifest_queue_backpressure.queued_messages(),
        queue_capacity: state.raw_manifest_queue_backpressure.byte_limit(),
        queue_wait_avg_ms: diag.queue_wait_avg_ms,
        queue_wait_max_ms: diag.queue_wait_max_ms,
        processing_avg_ms: diag.processing_avg_ms,
        processing_max_ms: diag.processing_max_ms,
        frames_per_s: rate(diag.frames_received),
        packet_loss_per_s: rate(sequence_gaps),
    })
    .into_response()
}

/// Request body for POST /api/v1/dsp/config — sets per-node audio overrides.
#[derive(Debug, Deserialize)]
struct DspNodeConfigRequest {
    node_id: String,
    /// Kept raw so a request that only clears is distinguishable from an empty chain.
    #[serde(flatten)]
    config_fields: serde_json::Map<String, serde_json::Value>,
}

/// Validate the new `stages` chain — reject obviously-malformed entries before
/// they can poison the per-stream filter cache. The validation must accept
/// every shape the matching Python `NodeAudioOverride.stages` accepts.
fn validate_preprocess_stages(stages: &[PreprocessStage]) -> Result<(), String> {
    for (idx, stage) in stages.iter().enumerate() {
        match stage {
            PreprocessStage::Gain { db } => {
                if !(-60.0..=60.0).contains(db) {
                    return Err(format!("stages[{idx}].db must be in [-60, 60] (got {db})"));
                }
            }
            PreprocessStage::ChannelGain { db_by_channel } => {
                if db_by_channel.is_empty()
                    || db_by_channel.iter().any(|db| !(-60.0..=60.0).contains(db))
                {
                    return Err(format!(
                        "stages[{idx}].db_by_channel must contain finite values in [-60, 60]"
                    ));
                }
            }
            PreprocessStage::Highpass { cutoff_hz, order }
            | PreprocessStage::Lowpass { cutoff_hz, order } => {
                if !cutoff_hz.is_finite() || *cutoff_hz <= 0.0 {
                    return Err(format!(
                        "stages[{idx}].cutoff_hz must be > 0 (got {cutoff_hz})"
                    ));
                }
                if *order < 2 || *order > 8 {
                    return Err(format!(
                        "stages[{idx}].order must be in [2, 8] (got {order})"
                    ));
                }
            }
            PreprocessStage::Bandpass {
                low_hz,
                high_hz,
                order,
            } => {
                if !low_hz.is_finite() || *low_hz <= 0.0 {
                    return Err(format!("stages[{idx}].low_hz must be > 0 (got {low_hz})"));
                }
                if !high_hz.is_finite() || *high_hz <= *low_hz {
                    return Err(format!(
                        "stages[{idx}].high_hz must be > low_hz (got high={high_hz} low={low_hz})"
                    ));
                }
                if *order < 2 || *order > 8 {
                    return Err(format!(
                        "stages[{idx}].order must be in [2, 8] (got {order})"
                    ));
                }
            }
            PreprocessStage::DcBlock | PreprocessStage::Passthrough => {}
        }
    }
    Ok(())
}

/// POST /api/v1/dsp/config — store or clear per-node gain/highpass overrides applied
/// to audio during ingest (takes effect on the next frame for that node).
async fn post_dsp_config(
    State(state): State<AppState>,
    Json(body): Json<DspNodeConfigRequest>,
) -> Response {
    if body.node_id.is_empty() {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({"error": "node_id must not be empty"})),
        )
            .into_response();
    }
    let requested_override = match requested_node_audio_override(body.config_fields) {
        Ok(requested_override) => requested_override,
        Err(error) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(serde_json::json!({"error": error.to_string()})),
            )
                .into_response();
        }
    };
    if let Some(config) = &requested_override {
        if let Some(db) = config.gain_db {
            if !(-60.0..=60.0).contains(&db) {
                return (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(serde_json::json!({"error": "gain_db must be in [-60, 60]"})),
                )
                    .into_response();
            }
        }
        if let Some(hz) = config.hp_hz {
            if hz < 0.0 {
                return (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(serde_json::json!({"error": "hp_hz must be >= 0"})),
                )
                    .into_response();
            }
        }
        if let Err(error) = validate_preprocess_stages(&config.stages) {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(serde_json::json!({"error": error})),
            )
                .into_response();
        }
    }
    {
        let mut st = state.dsp_state.write().await;
        store_node_audio_override(
            &mut st.node_audio_overrides,
            &body.node_id,
            requested_override,
        );
    }
    Json(serde_json::json!({
        "node_id": body.node_id,
        "applied": true,
    }))
    .into_response()
}

async fn dsp_results(
    State(state): State<AppState>,
    Query(params): Query<DspResultsQuery>,
) -> Response {
    let limit = params.limit.unwrap_or(50).min(200);
    let results: Vec<_> = {
        let st = state.dsp_state.read().await;
        st.recent_results
            .iter()
            .rev()
            .take(limit)
            .cloned()
            .collect()
    };
    Json(results).into_response()
}

/// SSE endpoint that streams DSP result manifests
/// (localization_result, classifier_render, env_sample_append)
/// to Python consumers in real-time, bypassing the filesystem entirely.
async fn dsp_stream(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let sse_client_permit = match state.dsp_sse_client_permits.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => return overload_response("too many DSP SSE clients".to_string()),
    };
    let last_event_id = headers
        .get("last-event-id")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    let rx = state.dsp_event_publisher.subscribe();
    let replay_window = state
        .dsp_event_publisher
        .replay_after(last_event_id, DSP_EVENT_REPLAY_CAPACITY)
        .await;
    let replayed_through_event_id = replay_window
        .events
        .last()
        .map(|event| event.event_id)
        .or(last_event_id)
        .unwrap_or(0);
    let mut replay_events: Vec<Result<axum::response::sse::Event, std::convert::Infallible>> =
        Vec::new();
    if replay_window.gap_detected {
        let data = serde_json::json!({
            "requested_after": last_event_id,
            "oldest_available": replay_window.oldest_available_event_id,
        });
        replay_events.push(Ok(axum::response::sse::Event::default()
            .event("replay_gap")
            .data(data.to_string())));
    }
    replay_events.extend(
        replay_window
            .events
            .into_iter()
            .filter_map(replayable_dsp_event_to_sse)
            .map(Ok),
    );
    let replay_stream = tokio_stream::iter(replay_events);
    let live_stream = futures::stream::unfold(
        LiveDspEventStreamState {
            rx,
            last_delivered_event_id: replayed_through_event_id,
            close_after_yield: false,
            _client_permit: sse_client_permit,
        },
        |mut stream_state| async move {
            if stream_state.close_after_yield {
                return None;
            }
            loop {
                match stream_state.rx.recv().await {
                    Ok(event) if event.event_id <= stream_state.last_delivered_event_id => continue,
                    Ok(event) => {
                        stream_state.last_delivered_event_id = event.event_id;
                        if let Some(sse_event) = replayable_dsp_event_to_sse(event) {
                            return Some((Ok(sse_event), stream_state));
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped_messages)) => {
                        stream_state.close_after_yield = true;
                        let gap_event = replay_gap_sse_event(
                            Some(stream_state.last_delivered_event_id),
                            Some(skipped_messages),
                        );
                        return Some((Ok(gap_event), stream_state));
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                }
            }
        },
    );
    let stream = replay_stream.chain(live_stream);
    Sse::new(stream)
        .keep_alive(
            axum::response::sse::KeepAlive::new().interval(std::time::Duration::from_secs(15)),
        )
        .into_response()
}

struct LiveDspEventStreamState {
    rx: tokio::sync::broadcast::Receiver<ReplayableDspEvent>,
    last_delivered_event_id: u64,
    close_after_yield: bool,
    _client_permit: OwnedSemaphorePermit,
}

fn replayable_dsp_event_to_sse(event: ReplayableDspEvent) -> Option<axum::response::sse::Event> {
    let json = serde_json::to_string(&event.manifest).ok()?;
    Some(
        axum::response::sse::Event::default()
            .id(event.event_id.to_string())
            .data(json),
    )
}

fn replay_gap_sse_event(
    requested_after: Option<u64>,
    skipped_messages: Option<u64>,
) -> axum::response::sse::Event {
    let data = serde_json::json!({
        "requested_after": requested_after,
        "skipped_messages": skipped_messages,
    });
    axum::response::sse::Event::default()
        .event("replay_gap")
        .data(data.to_string())
}

// ── MVDR beamform endpoint ────────────────────────────────────────────────────

#[derive(Deserialize)]
struct MvdrRequest {
    /// M channels (4 for the default tetra), equal length (float32, ±1.0).
    channels: Vec<Vec<f32>>,
    sample_rate_hz: u32,
    trajectory: Vec<MvdrWaypointDto>,
    fade_samples: Option<usize>,
    // Optional overrides; defaults documented on `MvdrRenderOptions`.
    mic_positions_m: Option<Vec<[f32; 3]>>,
    diagonal_loading_trace_relative: Option<f64>,
    covariance_window_s: Option<f64>,
}

#[derive(Deserialize)]
struct MvdrWaypointDto {
    sample_offset: usize,
    position_m: [f32; 3],
}

#[derive(Serialize)]
struct MvdrResponse {
    samples: Vec<f32>,
    sample_rate_hz: u32,
    diagnostics: MvdrRenderDiagnostics,
}

#[derive(Deserialize)]
struct MvdrFileRequest {
    input_wav_path: PathBuf,
    output_wav_path: PathBuf,
    trajectory: Vec<MvdrWaypointDto>,
    fade_samples: Option<usize>,
    // Optional overrides; defaults documented on `MvdrRenderOptions`.
    mic_positions_m: Option<Vec<[f32; 3]>>,
    diagonal_loading_trace_relative: Option<f64>,
    covariance_window_s: Option<f64>,
}

#[derive(Serialize)]
struct MvdrFileResponse {
    output_wav_path: PathBuf,
    sample_rate_hz: u32,
    samples_per_channel: usize,
    diagnostics: MvdrRenderDiagnostics,
}

#[derive(Deserialize)]
struct AmbisonicsRenderPathRequest {
    input_wav_path: PathBuf,
    output_wav_path: PathBuf,
    mic_positions_m: Vec<[f64; 3]>,
    profile: Option<String>,
    block_size: Option<usize>,
    hop_size: Option<usize>,
}

#[derive(Serialize)]
struct AmbisonicsRenderPathResponse {
    output_wav_path: PathBuf,
    sample_rate_hz: u32,
    channels: usize,
    samples_per_channel: usize,
    profile: String,
}

async fn render_mvdr_endpoint(Json(request): Json<MvdrRequest>) -> Response {
    blocking_endpoint::respond_from_blocking("MVDR render", move || render_mvdr_blocking(request))
        .await
}

fn render_mvdr_blocking(request: MvdrRequest) -> Response {
    let waypoints = request
        .trajectory
        .into_iter()
        .map(|wp| TrajectoryWaypoint {
            sample_offset: wp.sample_offset,
            position_m: wp.position_m,
        })
        .collect();

    let output = match render_mvdr(MvdrRenderRequest {
        channels: request.channels,
        sample_rate_hz: request.sample_rate_hz,
        trajectory: waypoints,
        fade_samples: request.fade_samples,
        options: MvdrRenderOptions {
            mic_positions_m: request.mic_positions_m,
            diagonal_loading_trace_relative: request.diagonal_loading_trace_relative,
            covariance_window_s: request.covariance_window_s,
        },
    }) {
        Ok(output) => output,
        Err(error) => return (StatusCode::BAD_REQUEST, error.to_string()).into_response(),
    };

    Json(MvdrResponse {
        samples: output.samples,
        sample_rate_hz: output.sample_rate_hz,
        diagnostics: output.diagnostics,
    })
    .into_response()
}

async fn render_mvdr_file_endpoint(Json(request): Json<MvdrFileRequest>) -> Response {
    blocking_endpoint::respond_from_blocking("MVDR file render", move || {
        render_mvdr_file_blocking(request)
    })
    .await
}

fn render_mvdr_file_blocking(request: MvdrFileRequest) -> Response {
    let (channels, sample_rate_hz) = match read_wav_any_channels_f32(&request.input_wav_path) {
        Ok(value) => value,
        Err(error) => return (StatusCode::BAD_REQUEST, error).into_response(),
    };
    let waypoints = request
        .trajectory
        .into_iter()
        .map(|wp| TrajectoryWaypoint {
            sample_offset: wp.sample_offset,
            position_m: wp.position_m,
        })
        .collect();
    // Channel count is validated against the (request or default) geometry.
    let output = match render_mvdr(MvdrRenderRequest {
        channels,
        sample_rate_hz,
        trajectory: waypoints,
        fade_samples: request.fade_samples,
        options: MvdrRenderOptions {
            mic_positions_m: request.mic_positions_m,
            diagonal_loading_trace_relative: request.diagonal_loading_trace_relative,
            covariance_window_s: request.covariance_window_s,
        },
    }) {
        Ok(output) => output,
        Err(error) => return (StatusCode::BAD_REQUEST, error.to_string()).into_response(),
    };
    if let Err(error) = write_wav_mono_f32(
        &request.output_wav_path,
        &output.samples,
        output.sample_rate_hz,
    ) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to write MVDR WAV: {error}"),
        )
            .into_response();
    }
    Json(MvdrFileResponse {
        output_wav_path: request.output_wav_path,
        sample_rate_hz: output.sample_rate_hz,
        samples_per_channel: output.samples.len(),
        diagnostics: output.diagnostics,
    })
    .into_response()
}

async fn render_ambisonics_endpoint(Json(request): Json<AmbisonicsRenderPathRequest>) -> Response {
    blocking_endpoint::respond_from_blocking("ambisonics render", move || {
        render_ambisonics_blocking(request)
    })
    .await
}

fn render_ambisonics_blocking(request: AmbisonicsRenderPathRequest) -> Response {
    let profile = request.profile.unwrap_or_else(|| "linear_v1".to_string());
    let profile_config = match AmbisonicsProfile::from_name(&profile) {
        Ok(profile_config) => profile_config,
        Err(error) => return (StatusCode::BAD_REQUEST, error).into_response(),
    };
    let (channels, sample_rate_hz) = match read_wav_any_channels_f32(&request.input_wav_path) {
        Ok(value) => value,
        Err(error) => return (StatusCode::BAD_REQUEST, error).into_response(),
    };
    let block_size = request
        .block_size
        .unwrap_or(4096)
        .max(2)
        .next_power_of_two();
    let hop_size = request.hop_size.unwrap_or(block_size / 2).max(1);
    let output = encode_ambisonics(
        AmbisonicsRenderRequest {
            channels,
            mic_positions_m: request.mic_positions_m,
            sample_rate_hz,
            block_size,
            hop_size,
        },
        &profile_config,
    );
    if let Err(error) =
        write_wav_channels_f32(&request.output_wav_path, &output.bformat, sample_rate_hz)
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to write ambisonics WAV: {error}"),
        )
            .into_response();
    }
    Json(AmbisonicsRenderPathResponse {
        output_wav_path: request.output_wav_path,
        sample_rate_hz,
        channels: output.bformat.len(),
        samples_per_channel: output.bformat.first().map(Vec::len).unwrap_or(0),
        profile,
    })
    .into_response()
}

// ── IAMF encode endpoint ──────────────────────────────────────────────────────

#[derive(Deserialize)]
struct IamfEncodeRequest {
    sample_rate_hz: u32,
    samples_per_frame: u32,
    bed_loudness: LoudnessInfoDto,
    object_loudness: Vec<LoudnessInfoDto>,
    bed_wav_path: PathBuf,
    object_wav_path: Option<PathBuf>,
    positions_json_path: PathBuf,
    output_iamf_path: PathBuf,
    bitrate_per_channel_bps: Option<u32>,
}

#[derive(Debug, Deserialize, Default)]
struct IamfPositionsPayload {
    #[serde(default)]
    positions_per_unit: Vec<HashMap<String, IamfPositionJson>>,
}

#[derive(Debug, Deserialize)]
struct IamfPositionJson {
    azimuth_deg: f32,
    elevation_deg: f32,
    distance_norm: f32,
    #[serde(default)]
    end_azimuth_deg: Option<f32>,
    #[serde(default)]
    end_elevation_deg: Option<f32>,
    #[serde(default)]
    end_distance_norm: Option<f32>,
}

#[derive(Deserialize, Serialize, Clone)]
struct LoudnessInfoDto {
    integrated_loudness_lufs: f32,
    true_peak_dbfs: f32,
}

async fn encode_iamf(Json(request): Json<IamfEncodeRequest>) -> Response {
    if let Err(error) = validate_iamf_encode_request(&request).await {
        return (StatusCode::BAD_REQUEST, error).into_response();
    }
    blocking_endpoint::respond_from_blocking("IAMF encode", move || {
        match encode_iamf_with_rust_writer(&request) {
            Ok(bytes) => (
                StatusCode::OK,
                [(axum::http::header::CONTENT_TYPE, "application/octet-stream")],
                bytes,
            )
                .into_response(),
            Err(error) => (StatusCode::BAD_GATEWAY, error).into_response(),
        }
    })
    .await
}

/// Synchronous (WAV reads, frame split, OBU writes, file I/O): run it on
/// the blocking pool.
fn encode_iamf_with_rust_writer(request: &IamfEncodeRequest) -> Result<Vec<u8>, String> {
    let _bitrate_per_channel_bps = request.bitrate_per_channel_bps.unwrap_or(128_000);
    let bed = read_wav_channels_f32(&request.bed_wav_path, 4)?;
    let object_track = match &request.object_wav_path {
        Some(path) => Some(read_wav_mono_f32(path)?),
        None => None,
    };

    let positions_payload = std::fs::read_to_string(&request.positions_json_path)
        .map_err(|error| {
            format!(
                "failed to read positions_json_path {}: {error}",
                request.positions_json_path.display()
            )
        })?;
    let positions_payload: IamfPositionsPayload = serde_json::from_str(&positions_payload)
        .map_err(|error| format!("failed to parse IAMF positions JSON: {error}"))?;

    let object_loudness: Vec<LoudnessInfo> = request
        .object_loudness
        .iter()
        .map(|loudness| LoudnessInfo {
            integrated_loudness_lufs: loudness.integrated_loudness_lufs,
            true_peak_dbfs: loudness.true_peak_dbfs,
        })
        .collect();
    let object_position_defaults = first_object_position_defaults(&positions_payload);

    let scene = IamfScene {
        sample_rate_hz: request.sample_rate_hz,
        samples_per_frame: request.samples_per_frame,
        n_bed_channels: 4,
        bed_loudness: LoudnessInfo {
            integrated_loudness_lufs: request.bed_loudness.integrated_loudness_lufs,
            true_peak_dbfs: request.bed_loudness.true_peak_dbfs,
        },
        object_loudness,
        object_position_defaults,
    };

    let writer = IamfWriter::new(scene, object_track.as_ref().map_or(0, |_| 1));
    let bed_frames = split_bed_into_frames(&bed, request.samples_per_frame as usize);
    let object_frames = object_track
        .as_ref()
        .map(|samples| {
            // One object today; its own seed keeps a future second object's
            // dither uncorrelated with this one.
            split_object_into_frames_with_dither_seed(
                samples,
                request.samples_per_frame as usize,
                object_dither_seed(0),
            )
        })
        .unwrap_or_default();
    let frame_count = bed_frames[0].len();
    let positions_per_unit = convert_positions_per_unit(&positions_payload, frame_count);

    let mut bitstream = writer.write_descriptor_obus();
    for frame_index in 0..frame_count {
        let positions = positions_per_unit
            .get(frame_index)
            .cloned()
            .unwrap_or_default();
        let bed_unit = [
            bed_frames[0][frame_index].clone(),
            bed_frames[1][frame_index].clone(),
            bed_frames[2][frame_index].clone(),
            bed_frames[3][frame_index].clone(),
        ];
        let object_unit = object_frames
            .get(frame_index)
            .map(|frame| vec![frame.clone()])
            .unwrap_or_default();
        bitstream.extend(writer.write_temporal_unit(&bed_unit, &object_unit, &positions));
    }

    std::fs::write(&request.output_iamf_path, &bitstream)
        .map_err(|error| {
            format!(
                "failed to write IAMF output {}: {error}",
                request.output_iamf_path.display()
            )
        })?;
    Ok(bitstream)
}

fn first_object_position_defaults(payload: &IamfPositionsPayload) -> Vec<ObjectPosition> {
    let mut defaults = Vec::new();
    for object_id in 0..1u32 {
        let default_position = payload
            .positions_per_unit
            .iter()
            .find_map(|unit| unit.get(&object_id.to_string()))
            .map(|position| ObjectPosition {
                azimuth_deg: position.azimuth_deg,
                elevation_deg: position.elevation_deg,
                distance_norm: position.distance_norm,
                end_azimuth_deg: None,
                end_elevation_deg: None,
                end_distance_norm: None,
            })
            .unwrap_or(ObjectPosition {
                azimuth_deg: 0.0,
                elevation_deg: 0.0,
                distance_norm: 0.0,
                end_azimuth_deg: None,
                end_elevation_deg: None,
                end_distance_norm: None,
            });
        defaults.push(default_position);
    }
    defaults
}

fn convert_positions_per_unit(
    payload: &IamfPositionsPayload,
    frame_count: usize,
) -> Vec<ObjectPositions> {
    let mut positions_per_unit = Vec::with_capacity(frame_count);
    for unit in payload.positions_per_unit.iter().take(frame_count) {
        let mut positions = ObjectPositions::new();
        for (object_id, position) in unit {
            if let Ok(parsed_id) = object_id.parse::<u32>() {
                positions.insert(
                    parsed_id,
                    ObjectPosition {
                        azimuth_deg: position.azimuth_deg,
                        elevation_deg: position.elevation_deg,
                        distance_norm: position.distance_norm,
                        end_azimuth_deg: position.end_azimuth_deg,
                        end_elevation_deg: position.end_elevation_deg,
                        end_distance_norm: position.end_distance_norm,
                    },
                );
            }
        }
        positions_per_unit.push(positions);
    }
    while positions_per_unit.len() < frame_count {
        positions_per_unit.push(ObjectPositions::new());
    }
    positions_per_unit
}

fn read_wav_channels_f32(path: &Path, expected_channels: usize) -> Result<[Vec<f32>; 4], String> {
    let reader = hound::WavReader::open(path)
        .map_err(|error| format!("failed to open WAV {}: {error}", path.display()))?;
    let spec = reader.spec();
    if spec.channels as usize != expected_channels {
        return Err(format!(
            "{} has {} channels, expected {}",
            path.display(),
            spec.channels,
            expected_channels,
        ));
    }
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(format!(
            "{} must be 16-bit PCM for IAMF export (got {:?}/{} bits)",
            path.display(),
            spec.sample_format,
            spec.bits_per_sample,
        ));
    }

    let mut channels: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    for (sample_index, sample) in reader.into_samples::<i16>().enumerate() {
        let value = sample.map_err(|error| format!("failed reading {}: {error}", path.display()))?
            as f32
            / 32767.0;
        channels[sample_index % expected_channels].push(value);
    }
    Ok(channels)
}

fn read_wav_any_channels_f32(path: &Path) -> Result<(Vec<Vec<f32>>, u32), String> {
    let reader = hound::WavReader::open(path)
        .map_err(|error| format!("failed to open WAV {}: {error}", path.display()))?;
    let spec = reader.spec();
    let channel_count = spec.channels as usize;
    if channel_count == 0 {
        return Err(format!("{} has no channels", path.display()));
    }
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(format!(
            "{} must be 16-bit PCM (got {:?}/{} bits)",
            path.display(),
            spec.sample_format,
            spec.bits_per_sample,
        ));
    }

    let mut channels = vec![Vec::new(); channel_count];
    for (sample_index, sample) in reader.into_samples::<i16>().enumerate() {
        let value = sample.map_err(|error| format!("failed reading {}: {error}", path.display()))?
            as f32
            / 32767.0;
        channels[sample_index % channel_count].push(value);
    }
    Ok((channels, spec.sample_rate))
}

fn write_wav_channels_f32(
    path: &Path,
    channels: &[Vec<f32>],
    sample_rate_hz: u32,
) -> Result<(), String> {
    if channels.is_empty() {
        return Err("cannot write empty channel set".to_string());
    }
    let sample_count = channels[0].len();
    for channel in channels {
        if channel.len() != sample_count {
            return Err("all channels must have the same sample count".to_string());
        }
    }
    let spec = hound::WavSpec {
        channels: channels.len() as u16,
        sample_rate: sample_rate_hz,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("failed creating {}: {error}", parent.display()))?;
    }
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|error| format!("failed creating {}: {error}", path.display()))?;
    for sample_index in 0..sample_count {
        for channel in channels {
            let sample = (channel[sample_index].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            writer
                .write_sample(sample)
                .map_err(|error| format!("failed writing {}: {error}", path.display()))?;
        }
    }
    writer
        .finalize()
        .map_err(|error| format!("failed finalizing {}: {error}", path.display()))
}

fn write_wav_mono_f32(path: &Path, samples: &[f32], sample_rate_hz: u32) -> Result<(), String> {
    write_wav_channels_f32(path, &[samples.to_vec()], sample_rate_hz)
}

fn read_wav_mono_f32(path: &Path) -> Result<Vec<f32>, String> {
    let reader = hound::WavReader::open(path)
        .map_err(|error| format!("failed to open WAV {}: {error}", path.display()))?;
    let spec = reader.spec();
    if spec.channels != 1 {
        return Err(format!(
            "{} has {} channels, expected mono",
            path.display(),
            spec.channels,
        ));
    }
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err(format!(
            "{} must be 16-bit PCM for IAMF export (got {:?}/{} bits)",
            path.display(),
            spec.sample_format,
            spec.bits_per_sample,
        ));
    }

    let mut samples = Vec::new();
    for sample in reader.into_samples::<i16>() {
        samples.push(
            sample.map_err(|error| format!("failed reading {}: {error}", path.display()))? as f32
                / 32767.0,
        );
    }
    Ok(samples)
}

async fn validate_iamf_encode_request(request: &IamfEncodeRequest) -> Result<(), String> {
    if request.sample_rate_hz != 48_000 {
        return Err("IAMF YouTube export expects 48 kHz audio".to_string());
    }
    if request.samples_per_frame == 0 {
        return Err("samples_per_frame must be non-zero".to_string());
    }
    if !request.bed_loudness.integrated_loudness_lufs.is_finite()
        || !request.bed_loudness.true_peak_dbfs.is_finite()
    {
        return Err("bed_loudness must contain finite values".to_string());
    }
    if request.object_loudness.len() > 1 {
        return Err("IAMF base export supports at most one object audio element".to_string());
    }
    if request.object_loudness.iter().any(|loudness| {
        !loudness.integrated_loudness_lufs.is_finite() || !loudness.true_peak_dbfs.is_finite()
    }) {
        return Err("object_loudness must contain finite values".to_string());
    }
    ensure_file_exists(&request.bed_wav_path, "bed_wav_path").await?;
    ensure_file_exists(&request.positions_json_path, "positions_json_path").await?;
    if let Some(path) = &request.object_wav_path {
        ensure_file_exists(path, "object_wav_path").await?;
        if request.object_loudness.len() != 1 {
            return Err(
                "object_loudness must contain exactly one entry when object_wav_path is set"
                    .to_string(),
            );
        }
    } else if !request.object_loudness.is_empty() {
        return Err("object_loudness must be empty when object_wav_path is absent".to_string());
    }
    Ok(())
}

async fn ensure_file_exists(path: &Path, field_name: &str) -> Result<(), String> {
    match tokio::fs::metadata(path).await {
        Ok(metadata) if metadata.is_file() => Ok(()),
        Ok(_) => Err(format!(
            "{field_name} is not a regular file: {}",
            path.display()
        )),
        Err(error) => Err(format!(
            "{field_name} does not exist or is unreadable: {} ({error})",
            path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iamf_test_request(tmp: &tempfile::TempDir, with_object: bool) -> IamfEncodeRequest {
        let bed = tmp.path().join("bed.wav");
        let positions = tmp.path().join("positions.json");
        let output = tmp.path().join("audio.iamf");
        std::fs::write(&bed, b"wav").unwrap();
        std::fs::write(&positions, b"{\"positions_per_unit\":[]}").unwrap();
        let object = if with_object {
            let path = tmp.path().join("object.wav");
            std::fs::write(&path, b"wav").unwrap();
            Some(path)
        } else {
            None
        };
        IamfEncodeRequest {
            sample_rate_hz: 48_000,
            samples_per_frame: 512,
            bed_loudness: LoudnessInfoDto {
                integrated_loudness_lufs: -20.0,
                true_peak_dbfs: -3.0,
            },
            object_loudness: if with_object {
                vec![LoudnessInfoDto {
                    integrated_loudness_lufs: -18.0,
                    true_peak_dbfs: -4.0,
                }]
            } else {
                vec![]
            },
            bed_wav_path: bed,
            object_wav_path: object,
            positions_json_path: positions,
            output_iamf_path: output,
            bitrate_per_channel_bps: Some(128_000),
        }
    }

    fn write_test_wav(path: &Path, channels: u16, sample_rate: u32, frames: &[i16]) {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for sample in frames {
            writer.write_sample(*sample).unwrap();
        }
        writer.finalize().unwrap();
    }

    #[tokio::test]
    async fn iamf_path_request_rejects_more_than_one_object() {
        let tmp = tempfile::tempdir().unwrap();
        let mut request = iamf_test_request(&tmp, true);
        request.object_loudness.push(LoudnessInfoDto {
            integrated_loudness_lufs: -18.0,
            true_peak_dbfs: -4.0,
        });

        let error = validate_iamf_encode_request(&request).await.unwrap_err();

        assert!(error.contains("at most one object"));
    }

    #[tokio::test]
    async fn iamf_encode_uses_positions_json_with_rust_writer() {
        let tmp = tempfile::tempdir().unwrap();
        let bed = tmp.path().join("bed.wav");
        let object = tmp.path().join("object.wav");
        let positions = tmp.path().join("positions.json");
        let output = tmp.path().join("audio.iamf");

        let mut bed_frames = Vec::new();
        for _ in 0..512 {
            bed_frames.extend_from_slice(&[0i16, 1024, 2048, 3072]);
        }
        write_test_wav(&bed, 4, 48_000, &bed_frames);
        write_test_wav(&object, 1, 48_000, &[0i16; 512]);

        std::fs::write(
            &positions,
            b"{\"sample_rate_hz\":48000,\"samples_per_frame\":512,\"positions_per_unit\":[{\"0\":{\"azimuth_deg\":45.0,\"elevation_deg\":10.0,\"distance_norm\":0.5,\"end_azimuth_deg\":60.0,\"end_elevation_deg\":12.0,\"end_distance_norm\":0.6}}]}",
        )
        .unwrap();

        let request = IamfEncodeRequest {
            sample_rate_hz: 48_000,
            samples_per_frame: 512,
            bed_loudness: LoudnessInfoDto {
                integrated_loudness_lufs: -20.0,
                true_peak_dbfs: -3.0,
            },
            object_loudness: vec![LoudnessInfoDto {
                integrated_loudness_lufs: -18.0,
                true_peak_dbfs: -4.0,
            }],
            bed_wav_path: bed,
            object_wav_path: Some(object),
            positions_json_path: positions,
            output_iamf_path: output.clone(),
            bitrate_per_channel_bps: Some(128_000),
        };

        let bytes = encode_iamf_with_rust_writer(&request).unwrap();

        assert!(!bytes.is_empty());
        assert_eq!(bytes, std::fs::read(output).unwrap());
    }
}
