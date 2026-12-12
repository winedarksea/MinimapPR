//! Readiness query/answer and clip fetch tunables.

use crate::mesh::MeshMilliseconds;

use super::ClipReadinessMeasurementConfig;

/// Readiness query/answer and clip fetch.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipFetchConfig {
    /// Most clips fetched per call, classifying node included.
    pub readiness_clip_cap: usize,
    pub readiness_answer_timeout_ms: MeshMilliseconds,
    /// A candidate nearer than this (horizontal) to a node already chosen
    /// ranks after every candidate that is not, and after one with no known
    /// position: its arrival times nearly repeat that node's, so it adds
    /// level but almost no geometry. 2 m is a small fraction of field source
    /// ranges (10–100 m) yet wider than a group of phones held side by side.
    pub redundant_node_spacing_m: f64,
    /// Geometry picks clips: each pick is the phone farthest from the
    /// phones already chosen. Measured contrast breaks the tie only among
    /// phones whose spacing is within this fraction of the best spacing, so
    /// a level never drops a phone that is clearly better placed (a faint
    /// phone 60 m out beats loud phones 6 m out). Within the band, pick
    /// timing sharpening with SNR decides: on `readiness_cap` (8-phone
    /// 10 m ring, 19 seeds) mean error was 0.118 m at 0.05, 0.093 m at
    /// 0.15 and 0.082 m at 0.30 (0.088 m for the old contrast-plus-capped-
    /// spread-bonus rank).
    pub readiness_spacing_tie_tolerance_fraction: f64,
    /// How each node measures its own readiness window.
    pub readiness_measurement: ClipReadinessMeasurementConfig,
    /// The shared clip spans [call onset − pre, call onset + post] (plus the
    /// island delay margin each side), so the call's leading edge, its
    /// cleanest direct path, is inside. A call with no onset is centred on
    /// its window with the same (pre + post) length. The node's 0.5 s window
    /// pre-roll and its rolling buffer already hold this span.
    pub clip_pre_onset_s: f64,
    pub clip_post_onset_s: f64,
    /// Margin added on top of the island aperture's largest delay.
    pub inter_node_delay_margin_s: f64,
    pub clip_abandon_after_ms: MeshMilliseconds,
    /// Plan: three nodes with clips for a 2D fix.
    pub minimum_clips_for_fix: usize,
    /// `clip_codec::DecimationFilterId` wire byte (1 = bird band).
    pub decimation_filter_id: u8,
    /// Per-island token bucket: burst size and refill (clips per second).
    pub island_clip_budget_burst: f64,
    pub island_clip_budget_refill_per_s: f64,
    /// Band asked about in readiness queries when a detection has none.
    pub default_query_band_hz: [f32; 2],
    /// RMS linear acceleration in a clip's sensor slice above which the
    /// phone counts as walking at call time.
    pub walking_linear_acceleration_threshold_m_per_s2: f32,
    /// A call with its clips in is held for the next round while any clip's
    /// clock σ predicted at the call exceeds this multiple of one round's
    /// pick σ (`ClockGraphConfig::pick_offset_sigma_s`, 15 µs): beyond it the
    /// clock model, not the call's own arrival picks, dominates the TDOA
    /// error. That happens after a merge or rejoin, when a model rests on
    /// one round with no rate (±100 ppm prior, ms after a minute). A steady
    /// model a full 90 s heartbeat from its last round sits at 2.0× (filter
    /// covariance with the default `ClockFilterConfig`), so it is never held.
    pub clock_hold_sigma_pick_multiple: f64,
    /// Longest a held call waits after it was received. The post-detection
    /// round is due 0.5 s after the detection and an 8-phone round lands
    /// about 3–3.5 s after the call is received (measured, closeout F2-H1);
    /// 6 s leaves a lost-report margin without stalling a call whose round
    /// never comes.
    pub clock_hold_maximum_wait_ms: MeshMilliseconds,
}

impl Default for ClipFetchConfig {
    fn default() -> Self {
        Self {
            readiness_clip_cap: 6,
            readiness_answer_timeout_ms: 1_500,
            redundant_node_spacing_m: 2.0,
            readiness_spacing_tie_tolerance_fraction: 0.30,
            readiness_measurement: ClipReadinessMeasurementConfig::default(),
            clip_pre_onset_s: 0.25,
            clip_post_onset_s: 1.25,
            inter_node_delay_margin_s: 0.1,
            clip_abandon_after_ms: 4_000,
            minimum_clips_for_fix: 3,
            decimation_filter_id: 1,
            island_clip_budget_burst: 36.0,
            island_clip_budget_refill_per_s: 4.0,
            default_query_band_hz: [1_500.0, 10_000.0],
            walking_linear_acceleration_threshold_m_per_s2: 0.8,
            clock_hold_sigma_pick_multiple: 3.0,
            clock_hold_maximum_wait_ms: 6_000,
        }
    }
}
