//! Field classification tunables shared by the Field Mode web app (PWA) and
//! the phone FFI. Defaults are the values the web app ships with.

/// BirdNET V3 input rate (Hz).
pub const BIRDNET_INPUT_SAMPLE_RATE_HZ: u32 = 32_000;
/// Wire id of BirdNET+ V3 in `DetectionEvent::classifier_model_id`.
pub const BIRDNET_V3_CLASSIFIER_MODEL_ID: u16 = 3;

/// Trigger → classification window scheduling (all on the device clock).
#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationWindowConfig {
    /// Audio kept before the Stage-1 trigger so the call's start is inside.
    pub pre_roll_seconds: f64,
    /// BirdNET V3 window. 3 s scores best for short calls (a measured
    /// window-dilution table: 0.92 at 3 s vs 0.83 at 6 s).
    pub window_seconds: f64,
    /// While a trigger stays open, a new window starts this long after the last.
    /// Half the window: continuous song is scored twice per note, so a call
    /// cut by one window's edge sits whole inside the next.
    pub hop_seconds: f64,
    /// A trigger counts as covered by a window when at least this much audio
    /// follows it inside the window; otherwise it queues its own window.
    /// A repeating call (every 1–2 s) must never push a pending window later.
    pub minimum_post_trigger_coverage_seconds: f64,
    /// Bound on window starts waiting for audio. Starts come from audio, so
    /// the queue only grows if the caller stops taking windows; past this
    /// the newest trigger is dropped (the earlier calls keep their windows).
    pub maximum_pending_window_starts: usize,
    /// Stage-1 onsets a window reports with its detection (strongest flux
    /// first, then in time order). The host matches a call across phones on
    /// any of them, so a song's notes all count; past this the faintest are
    /// dropped to keep a `DetectionEvent` small on the wire.
    pub maximum_reported_onsets_per_window: usize,
}

impl Default for ClassificationWindowConfig {
    fn default() -> Self {
        Self {
            pre_roll_seconds: 0.5,
            window_seconds: 3.0,
            hop_seconds: 1.5,
            minimum_post_trigger_coverage_seconds: 1.0,
            maximum_pending_window_starts: 4,
            maximum_reported_onsets_per_window: 8,
        }
    }
}

/// Kaiser-windowed sinc resampler kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowedSincResamplerConfig {
    /// Taps on each side of the interpolation point.
    pub half_width_taps: usize,
    /// Precomputed fractional phases (timing error <= 1 / (2 * phases) sample).
    pub phase_count: usize,
    /// Cutoff as a fraction of the output Nyquist (transition band headroom).
    pub cutoff_fraction_of_nyquist: f64,
    /// Kaiser window shape (~80 dB sidelobes at 8).
    pub kaiser_beta: f64,
}

impl Default for WindowedSincResamplerConfig {
    fn default() -> Self {
        Self { half_width_taps: 16, phase_count: 256, cutoff_fraction_of_nyquist: 0.92, kaiser_beta: 8.0 }
    }
}

/// What a phone reports per classified window.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationReportConfig {
    /// Species kept per detection (highest scores first); the rest are
    /// dropped before the detection reaches the wire.
    pub reported_species_count: usize,
    pub classifier_model_id: u16,
}

impl Default for ClassificationReportConfig {
    fn default() -> Self {
        Self { reported_species_count: 5, classifier_model_id: BIRDNET_V3_CLASSIFIER_MODEL_ID }
    }
}

/// The coarse region a host shares so every phone evaluates the BirdNET
/// geomodel for one place and week (one "unusual here" list per session).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionRegionConfig {
    /// Grid the shared latitude and longitude snap to. Half a step (<= 5.6 km)
    /// matches the 5 km recompute gate the per-phone check used: the geomodel
    /// varies over tens of km, and a birder's exact spot is not shared.
    pub rounding_degrees: f64,
    /// A fix must leave its cell by this much before the region moves: an
    /// approximate fix wanders ~2 km and would otherwise republish the
    /// session settings every time it crosses a cell edge.
    pub change_hysteresis_degrees: f64,
}

impl Default for SessionRegionConfig {
    fn default() -> Self {
        Self { rounding_degrees: 0.1, change_hysteresis_degrees: 0.02 }
    }
}
