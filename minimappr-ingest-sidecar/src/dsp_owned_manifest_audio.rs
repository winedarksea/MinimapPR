//! Per-segment ingest products handed between manifest decode, buffer
//! append and dispatch (`dsp_manifest_buffering.rs`).

use super::*;

pub(super) struct OwnedManifestAudio {
    pub(super) manifest: DspManifest,
    pub(super) stream_key: String,
    pub(super) buffer_key: String,
    pub(super) decoded: DecodedAudioPayload,
    /// What was already done to `decoded` (capture bundles record it).
    pub(super) applied_preprocess_stages: Vec<PreprocessStage>,
    pub(super) flipped_channel_mask: u64,
    pub(super) source_ids: Vec<String>,
    pub(super) sr: u32,
    pub(super) now_ns: u128,
    pub(super) buffer_channel_count: usize,
    pub(super) buffer_channel_indices: Vec<usize>,
    /// Sensor id behind every buffer channel (the registry's current order).
    pub(super) buffer_sensor_ids: Arc<Vec<String>>,
    pub(super) classification_window_sec: f64,
    pub(super) sensor_layout: Arc<SolveSensorLayout>,
    /// Set when the node's own array failed the geometry gate.
    pub(super) large_array_omni_fallback_reason: Option<&'static str>,
    pub(super) effective_sound_speed_mps: f32,
    pub(super) buffer_start_time_ns: i128,
    pub(super) buffer_end_time_ns: i128,
    pub(super) start_sample_index: Option<i64>,
    pub(super) end_sample_index: Option<i64>,
    pub(super) node_timestamp_is_available: bool,
    pub(super) buffer_uses_receipt_time: bool,
    /// Node timestamp vs server time beyond `max_trusted_node_clock_skew_seconds`.
    pub(super) node_clock_skew_exceeds_trust: bool,
}

pub(super) struct BufferedManifestAudio {
    pub(super) audio_end_ns: u128,
    pub(super) end_ns: i128,
    pub(super) localization_center_time_ns: i128,
    pub(super) channel_states: Vec<LocalizationChannelState>,
}
