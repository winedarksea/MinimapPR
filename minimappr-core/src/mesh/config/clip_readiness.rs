//! How a node measures a readiness window from its own audio
//! (`clip_readiness_measurement`).

/// In-band contrast and handling-noise detection over a readiness window.
/// Handling noise is judged from the audio's shape only; no threshold here
/// ever excludes a window for being quiet (faint long-range calls must
/// still reach the solve).
#[derive(Debug, Clone, PartialEq)]
pub struct ClipReadinessMeasurementConfig {
    /// Energy frame length. 10 ms resolves the shortest bird notes
    /// (10–20 ms) while giving ~100+ frames per clip window for percentiles.
    pub frame_duration_s: f64,
    /// Fewest frames a window needs before percentiles mean anything; a
    /// shorter window (or one shorter than the signal duration plus one
    /// floor frame) answers "not measured".
    pub minimum_frames_for_measurement: usize,
    /// Butterworth order of every band filter. Order 4 gives ~24 dB/octave,
    /// enough to keep a loud out-of-band sound from setting the in-band level.
    pub band_filter_order: u8,
    /// Noise-floor frame percentile. A call fills a minority of a clip
    /// window, so the 20th percentile frame sits between notes even in dense
    /// song, and is steadier than the single quietest frame.
    pub noise_floor_frame_percentile: f64,
    /// The signal level is the mean (in dB) of the loudest frames that add
    /// up to this duration. Set by duration, not percentile, so a note this
    /// long counts in a window of any length; a single 10 ms click is a
    /// third of the mean at the default, not all of it.
    pub signal_loudest_duration_s: f64,
    /// Lower edge of the rumble band. Below ~20 Hz phone mics roll off and
    /// carry only DC drift.
    pub rumble_band_low_hz: f64,
    /// Upper edge of the rumble band. Handling (grip shifts, taps, pocket
    /// rub) couples mechanically and is strongest below ~150 Hz, where
    /// birds put almost nothing.
    pub rumble_band_high_hz: f64,
    /// Upper edge of the above-band test band, as a fraction of Nyquist, so
    /// the anti-alias roll-off at the top does not mask a transient.
    pub above_band_high_fraction_of_nyquist: f64,
    /// Narrowest sub-band (Hz) used as broadband evidence; a gap thinner
    /// than this between bands holds too little energy to judge.
    pub minimum_evidence_band_width_hz: f64,
    /// Broadband transient: rise over each band's window median (dB) that
    /// the rumble band, every out-of-call-band evidence band and the
    /// requested band itself must all show in the same frame. A bird call
    /// rises in its own band only; a gust, engine or boom rises in the
    /// rumble band only. Handling must reach the requested band to matter.
    pub broadband_transient_rise_over_median_db: f64,
    /// The rumble rise must also be sudden: over the quietest rumble frame
    /// in this look-back. A grip knock rises within one frame; a passing
    /// engine or a gust swells over hundreds of ms and never qualifies.
    pub handling_rumble_onset_lookback_s: f64,
    /// Rumble level (dBFS) a burst frame must reach. Self-noise flicker on a
    /// silent mic rises over its own tiny median without being handling;
    /// this bounds the flag to real mechanical events, not the call's level.
    pub handling_minimum_rumble_level_dbfs: f64,
}

impl Default for ClipReadinessMeasurementConfig {
    fn default() -> Self {
        Self {
            frame_duration_s: 0.010,
            minimum_frames_for_measurement: 10,
            band_filter_order: 4,
            noise_floor_frame_percentile: 0.20,
            signal_loudest_duration_s: 0.030,
            rumble_band_low_hz: 20.0,
            rumble_band_high_hz: 150.0,
            above_band_high_fraction_of_nyquist: 0.9,
            minimum_evidence_band_width_hz: 200.0,
            broadband_transient_rise_over_median_db: 15.0,
            handling_rumble_onset_lookback_s: 0.030,
            handling_minimum_rumble_level_dbfs: -60.0,
        }
    }
}
