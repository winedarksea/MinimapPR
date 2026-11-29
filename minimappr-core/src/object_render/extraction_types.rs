//! Request / report types of the Rust LCMV extractor (wire-compatible JSON).
//!
//! Split of work with the Python client
//! (`minimappr/object_render/rust_sidecar_extractor_client.py`): the client
//! owns `SourceTrajectory` handling (ns -> sample span rounding and per-frame
//! position interpolation, both cheap), so the Rust side receives
//! sample spans and per-frame centroid-relative positions directly and
//! everything from the STFT onwards is ported.

use serde::{Deserialize, Serialize};

use super::lcmv_weights::DroppedNull;
use super::noise_covariance::CovarianceTier;
use super::postfilter::PostfilterDisabledReason;

/// `ObjectExtractionConfig` (operator knobs) + `LcmvExtractorTuning` (developer constants).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectExtractionParameters {
    pub stft_size: usize,
    pub stft_hop: usize,
    /// Already resolved: the leak-robust value when `leak_robust_enabled`.
    pub diagonal_loading_trace_relative: f64,
    pub leak_robust_enabled: bool,
    pub max_nulls: usize,
    pub postfilter_floor_db: f64,
    pub activity_fade_ms: f64,
    pub frames_per_block: usize,
    pub min_target_silent_frames: usize,
    pub target_activity_guard_ms: f64,
    pub min_null_angular_separation_deg: f64,
    pub explicit_null_min_frequency_hz: f64,
    pub postfilter_power_smoothing_ms: f64,
    pub speed_of_sound_mps: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractionSource {
    pub source_id: String,
    /// Half-open activity spans in samples relative to the capture start.
    pub sample_spans: Vec<[i64; 2]>,
    /// Centroid-relative node-local position at every STFT frame centre.
    pub positions_per_frame: Vec<[f64; 3]>,
}

#[derive(Debug, Clone)]
pub struct ObjectExtractionRequest {
    pub sample_rate_hz: u32,
    pub microphone_positions_node_local_m: Vec<[f64; 3]>,
    /// One slice per capsule, equal lengths.
    pub microphone_signals: Vec<Vec<f32>>,
    pub sources: Vec<ExtractionSource>,
    pub parameters: ObjectExtractionParameters,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StemExtractionReport {
    pub source_id: String,
    pub covariance_tier: CovarianceTier,
    pub target_silent_frame_count: usize,
    pub target_active_frame_count: usize,
    pub diagonal_loading_trace_relative: f64,
    pub zero_energy_bin_count: usize,
    /// Source indices nulled in at least one frame, in rank order.
    pub nulled_source_indices: Vec<usize>,
    pub dropped_nulls: Vec<DroppedNull>,
    pub postfilter_disabled_reason: Option<PostfilterDisabledReason>,
    pub postfilter_floor_gain: f64,
    pub postfilter_floor_limited_cell_count: usize,
    pub postfilter_evaluated_cell_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectExtractionReport {
    pub sample_rate_hz: u32,
    pub stft_size: usize,
    pub stft_hop: usize,
    pub frame_count: usize,
    pub bin_count: usize,
    pub stems: Vec<StemExtractionReport>,
}

#[derive(Debug, Clone)]
pub struct ObjectExtractionOutput {
    /// One delivered mono stem per source, request order.
    pub stems: Vec<Vec<f32>>,
    /// Microphone-domain residual, one slice per capsule.
    pub residual_microphone_signals: Vec<Vec<f32>>,
    pub report: ObjectExtractionReport,
}
