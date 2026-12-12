//! Readiness query/answer and clip fetch tunables.

use crate::mesh::MeshMilliseconds;

use super::ClipReadinessMeasurementConfig;

/// Readiness query/answer and clip fetch.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipFetchConfig {
    /// Most clips fetched per call, classifying node included.
    pub readiness_clip_cap: usize,
    pub readiness_answer_timeout_ms: MeshMilliseconds,
    /// Ranking bonus per metre of separation from already chosen nodes.
    pub spread_bonus_db_per_m: f64,
    /// Above the contrast saturation, a well-spread phone (up to this cap)
    /// outranks a louder phone sitting next to one already chosen.
    pub spread_bonus_cap_db: f64,
    /// In-band contrast above which more contrast no longer ranks higher.
    /// GCC-PHAT picks are already sharp at ~10 dB; past that a phone's
    /// position adds more to the fix than its extra loudness.
    pub readiness_contrast_saturation_db: f64,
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
            spread_bonus_db_per_m: 0.25,
            spread_bonus_cap_db: 8.0,
            readiness_contrast_saturation_db: 10.0,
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
